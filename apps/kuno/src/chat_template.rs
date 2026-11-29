//! A model's own chat template (GGUF `tokenizer.chat_template`, the Jinja its authors ship),
//! rendered as Hugging Face's `apply_chat_template` renders it: trim_blocks and lstrip_blocks,
//! Python string methods, `raise_exception`, `strftime_now`, `bos_token` / `eos_token`.
//! Models without one get Kuno's own template for their family (none needed yet).
use serde_json::Value;

type Result<T> = std::result::Result<T, &'static str>;

pub struct ChatTemplate {
    env: minijinja::Environment<'static>,
    bos: String,
    eos: String,
}

/// The date as `strftime` would format it (the formats chat templates use: %d %b %B %Y %m %y).
fn strftime_now(format: &str) -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() / 86400) as i64;
    // Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let month = MONTHS[(m - 1) as usize];
    let mut out = String::new();
    let mut it = format.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('m') => out.push_str(&format!("{m:02}")),
            Some('Y') => out.push_str(&y.to_string()),
            Some('y') => out.push_str(&format!("{:02}", y % 100)),
            Some('b') => out.push_str(&month[..3]),
            Some('B') => out.push_str(month),
            Some('%') => out.push('%'),
            Some(o) => {
                out.push('%');
                out.push(o);
            }
            None => out.push('%'),
        }
    }
    out
}

impl ChatTemplate {
    /// The model's template, if its file has one.
    pub fn from_gguf(file: &kuno_text::GgufFile) -> Result<Option<Self>> {
        let meta = file.metadata();
        let Some(kuno_text::MetadataValue::String(src)) = meta.get("tokenizer.chat_template") else { return Ok(None) };
        let token = |key: &str| -> String {
            let Some(id) = meta.get(key).and_then(kuno_text::MetadataValue::as_u64).map(|v| v as usize) else { return String::new() };
            match meta.get("tokenizer.ggml.tokens") {
                Some(kuno_text::MetadataValue::Array(a)) => a.get(id).and_then(|v| match v {
                    kuno_text::MetadataValue::String(s) => Some(s.clone()),
                    _ => None,
                }),
                _ => None,
            }
            .unwrap_or_default()
        };
        Self::new(src, &token("tokenizer.ggml.bos_token_id"), &token("tokenizer.ggml.eos_token_id")).map(Some)
    }

    pub fn new(src: &str, bos: &str, eos: &str) -> Result<Self> {
        let mut env = minijinja::Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> std::result::Result<String, minijinja::Error> {
            Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |format: String| strftime_now(&format));
        env.add_template_owned("chat", src.to_string()).map_err(|_| "chat_template_invalid")?;
        Ok(Self { env, bos: bos.to_string(), eos: eos.to_string() })
    }

    /// The prompt for `messages` (role, content), with the assistant's turn opened when
    /// `generation`; else the last message (the assistant's) is continued: the prompt ends
    /// right after its text, as transformers' `continue_final_message` and llama.cpp do.
    /// `date_string` is today's (llama.cpp's; templates otherwise fall back to fixed dates).
    pub fn render(&self, messages: &[Value], generation: bool) -> Result<String> {
        let t = self.env.get_template("chat").map_err(|_| "chat_template_invalid")?;
        let out = t
            .render(minijinja::context! {
                messages => minijinja::Value::from_serialize(messages),
                add_generation_prompt => generation,
                bos_token => self.bos.as_str(),
                eos_token => self.eos.as_str(),
                date_string => strftime_now("%d %b %Y"),
            })
            .map_err(|_| "chat_template_render_failed")?;
        if generation {
            return Ok(out);
        }
        let last = messages.last().and_then(|m| m.get("content")).and_then(Value::as_str).unwrap_or("");
        if last.is_empty() {
            return Ok(out);
        }
        let end = out.rfind(last).map(|i| i + last.len()).ok_or("chat_template_continuation_unsupported")?;
        Ok(out[..end].to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_like_transformers() {
        let t = ChatTemplate::new("{{ bos_token }}{% for m in messages %}\n<{{ m['role'] }}>{{ m['content'].strip() }}\n{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}", "<s>", "</s>").unwrap();
        let out = t.render(&[json!({"role": "user", "content": " hi "})], true).unwrap();
        assert_eq!(out, "<s><user>hi\n<assistant>");
        let bad = ChatTemplate::new("{{ raise_exception('no') }}", "", "").unwrap();
        assert!(bad.render(&[], false).is_err());
    }

    #[test]
    fn dates_format_as_strftime() {
        let d = strftime_now("%d %b %Y");
        assert_eq!(d.len(), 11);
        assert!(d.chars().nth(2) == Some(' '));
    }
}
