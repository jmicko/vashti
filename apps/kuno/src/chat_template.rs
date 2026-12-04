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
    /// Whether the template renders tool definitions (it reads `tools`).
    tools: bool,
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

/// Python's `json.dumps(v, ensure_ascii=False, indent=indent)` (transformers' `tojson`):
/// ", " and ": " separators without an indent, "," and ": " with one; keys in their order.
fn py_json(
    v: &minijinja::Value,
    indent: Option<usize>,
    depth: usize,
    out: &mut String,
) -> std::result::Result<(), minijinja::Error> {
    use minijinja::value::ValueKind;
    let newline = |out: &mut String, d: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * d));
        }
    };
    let item_sep = if indent.is_some() { "," } else { ", " };
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            // (minijinja prints numbers as Python does: 2, 2.0, 1e-07.)
            let text = v.to_string();
            out.push_str(match text.as_str() {
                "inf" => "Infinity",
                "-inf" => "-Infinity",
                "nan" | "-nan" => "NaN",
                t => t,
            });
        }
        ValueKind::String => {
            out.push('"');
            for c in v.as_str().unwrap_or("").chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\u{8}' => out.push_str("\\b"),
                    '\u{c}' => out.push_str("\\f"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<minijinja::Value> = v.try_iter()?.collect();
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                newline(out, depth + 1);
                py_json(x, indent, depth + 1, out)?;
            }
            newline(out, depth);
            out.push(']');
        }
        ValueKind::Map => {
            let keys: Vec<minijinja::Value> = v.try_iter()?.collect();
            if keys.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                newline(out, depth + 1);
                py_json(&minijinja::Value::from(k.to_string()), None, 0, out)?;
                out.push_str(": ");
                py_json(&v.get_item(k)?, indent, depth + 1, out)?;
            }
            newline(out, depth);
            out.push('}');
        }
        _ => {
            return Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                "value not serializable",
            ));
        }
    }
    Ok(())
}

/// Kuno's tool template for Mistral's instruct format (Mistral Nemo's control tokens), for
/// models whose vocabulary has those tokens: after Mistral Nemo Instruct 2407's template,
/// with call ids and JSON results prepared by the caller (`id`, `tool_call_id`,
/// `content_json`), and how to call spelled out with the question (fine-tunes forget it).
pub const MISTRAL_TOOLS: &str = concat!(
    "{{- bos_token }}",
    "{%- set ns = namespace(system=none, last=-1) %}",
    "{%- set loop_messages = messages %}",
    "{%- if messages and messages[0].role == 'system' %}{% set ns.system = messages[0].content %}{% set loop_messages = messages[1:] %}{% endif %}",
    "{%- for m in loop_messages %}{% if m.role == 'user' %}{% set ns.last = loop.index0 %}{% endif %}{% endfor %}",
    "{%- for m in loop_messages %}",
    "{%- if m.role == 'user' %}",
    "{%- if tools and loop.index0 == ns.last %}[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]{% endif %}",
    "{%- if loop.index0 == ns.last and ns.system %}[INST]{{ ns.system }}\n\n{% else %}[INST]{% endif %}",
    "{%- if tools and loop.index0 == ns.last and loop.last %}Use the available functions only when the question asks for what they provide. Then reply only with [TOOL_CALLS] and the calls as JSON: [{\"name\": function name, \"arguments\": {argument names and values}}]. For any other question, do not call a function: ignore them and answer the question as you normally would.\n\n{% endif %}",
    "{{- m.content }}[/INST]",
    "{%- elif m.tool_calls %}[TOOL_CALLS][",
    "{%- for c in m.tool_calls %}{\"name\": {{ c.function.name | tojson }}, \"arguments\": {{ c.function.arguments | tojson }}, \"id\": \"{{ c.id }}\"}{% if not loop.last %}, {% endif %}{% endfor %}]{{ eos_token }}",
    "{%- elif m.role == 'assistant' %}{{ m.content }}{{ eos_token }}",
    "{%- elif m.role == 'tool' %}[TOOL_RESULTS]{\"content\": {{ m.content_json }}, \"call_id\": \"{{ m.tool_call_id }}\"}[/TOOL_RESULTS]",
    "{%- endif %}",
    "{%- endfor %}",
);

/// Kuno's tool template for Llama 3's format (Meta's tool prompt: JSON calls, results as
/// ipython): the functions with the latest user message only (none after a tool result, so
/// the model answers from it). A question no function serves draws a call of an invented
/// function, which the gateway answers by asking again without tools.
pub const LLAMA3_TOOLS: &str = concat!(
    "{{- bos_token }}",
    "{%- set ns = namespace(system='', last=-1) %}",
    "{%- set loop_messages = messages %}",
    "{%- if messages and messages[0].role == 'system' %}{% set ns.system = messages[0].content | trim %}{% set loop_messages = messages[1:] %}{% endif %}",
    "{%- for m in loop_messages %}{% if m.role == 'user' %}{% set ns.last = loop.index0 %}{% endif %}{% endfor %}",
    "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: {{ date_string }}\n\n",
    "{%- if tools %}When you receive a tool call response, use the output to format an answer to the original user question.\n\n{% endif %}",
    "{{- ns.system }}<|eot_id|>",
    "{%- for m in loop_messages %}",
    "{%- if m.role == 'user' %}<|start_header_id|>user<|end_header_id|>\n\n",
    "{% if tools and loop.index0 == ns.last and loop.last %}",
    "Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\n",
    "Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}. Do not use variables.\n\n",
    "{% for t in tools %}{{ t | tojson }}\n{% endfor %}\n",
    "Only call a function when the question needs it; otherwise answer the question yourself.\n\n",
    "Question: {% endif %}",
    "{{ m.content | trim }}<|eot_id|>",
    "{%- elif m.tool_calls %}<|start_header_id|>assistant<|end_header_id|>\n\n",
    "{%- for c in m.tool_calls %}{\"name\": {{ c.function.name | tojson }}, \"parameters\": {{ c.function.arguments | tojson }}}{% if not loop.last %}; {% endif %}{% endfor %}<|eot_id|>",
    "{%- elif m.role == 'assistant' %}<|start_header_id|>assistant<|end_header_id|>\n\n{{ m.content | trim }}<|eot_id|>",
    "{%- elif m.role == 'tool' %}<|start_header_id|>ipython<|end_header_id|>\n\n{{ m.content }}<|eot_id|>",
    "{%- endif %}",
    "{%- endfor %}",
    "{%- if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}",
);

/// Corrections of known template faults (Kuno's: their authors will not fix them).
fn corrected(src: &str) -> String {
    // Llama 3.1: a tool result that is a string passes "is iterable" (as Jinja's strings do)
    // and is written as a quoted JSON string; models read the result itself far better.
    src.replace("message.content is mapping or message.content is iterable", "message.content is mapping or (message.content is iterable and message.content is not string)")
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
        Self::new(&corrected(src), &token("tokenizer.ggml.bos_token_id"), &token("tokenizer.ggml.eos_token_id")).map(Some)
    }

    /// Kuno's tool template for the model's family, when its vocabulary says it was trained
    /// for tools: Llama 3's (better answers than Meta's own template gives) or Mistral's
    /// control tokens (for fine-tunes whose templates dropped tools).
    pub fn family_tools(file: &kuno_text::GgufFile) -> Result<Option<Self>> {
        let meta = file.metadata();
        let Some(kuno_text::MetadataValue::Array(tokens)) = meta.get("tokenizer.ggml.tokens") else { return Ok(None) };
        let has = |t: &str| tokens.iter().any(|v| matches!(v, kuno_text::MetadataValue::String(s) if s == t));
        let src = if has("<|start_header_id|>") && has("<|eot_id|>") && has("<|python_tag|>") {
            LLAMA3_TOOLS
        } else if has("[AVAILABLE_TOOLS]") && has("[TOOL_CALLS]") && has("[TOOL_RESULTS]") {
            MISTRAL_TOOLS
        } else {
            return Ok(None);
        };
        let token = |key: &str| -> String {
            let Some(id) = meta.get(key).and_then(kuno_text::MetadataValue::as_u64).map(|v| v as usize) else { return String::new() };
            match tokens.get(id) {
                Some(kuno_text::MetadataValue::String(s)) => s.clone(),
                _ => String::new(),
            }
        };
        Self::new(src, &token("tokenizer.ggml.bos_token_id"), &token("tokenizer.ggml.eos_token_id")).map(Some)
    }

    pub fn new(src: &str, bos: &str, eos: &str) -> Result<Self> {
        let mut env = minijinja::Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |msg: String| -> std::result::Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        env.add_function("strftime_now", |format: String| strftime_now(&format));
        env.add_filter(
            "tojson",
            |v: minijinja::Value,
             kwargs: minijinja::value::Kwargs|
             -> std::result::Result<minijinja::Value, minijinja::Error> {
                let indent: Option<usize> = kwargs.get("indent")?;
                let _: Option<bool> = kwargs.get("ensure_ascii")?;
                let _: Option<bool> = kwargs.get("sort_keys")?;
                kwargs.assert_all_used()?;
                let mut out = String::new();
                py_json(&v, indent, 0, &mut out)?;
                Ok(minijinja::Value::from_safe_string(out))
            },
        );
        env.add_template_owned("chat", src.to_string()).map_err(|e| {
            if std::env::var_os("KUNO_TEMPLATE_DEBUG").is_some() {
                eprintln!("template: {e:#}");
            }
            "chat_template_invalid"
        })?;
        let tools = src.contains("tools");
        Ok(Self {
            env,
            bos: bos.to_string(),
            eos: eos.to_string(),
            tools,
        })
    }

    /// Whether the model's template takes tool definitions.
    pub fn supports_tools(&self) -> bool {
        self.tools
    }

    /// The prompt for `messages` (role, content), with the assistant's turn opened when
    /// `generation`; else the last message (the assistant's) is continued: the prompt ends
    /// right after its text, as transformers' `continue_final_message` and llama.cpp do.
    /// `date_string` is today's (llama.cpp's; templates otherwise fall back to fixed dates).
    pub fn render(&self, messages: &[Value], generation: bool) -> Result<String> {
        self.render_tools(messages, &[], generation)
    }

    /// A test's rendering with the template's own extra variables (`reasoning_effort`, ...).
    #[cfg(test)]
    pub fn render_vars(&self, messages: &[Value], tools: &[Value], generation: bool, vars: Value) -> Result<String> {
        let t = self.env.get_template("chat").map_err(|_| "chat_template_invalid")?;
        let tools = if tools.is_empty() { minijinja::Value::from(()) } else { minijinja::Value::from_serialize(tools) };
        let base = minijinja::context! {
            messages => minijinja::Value::from_serialize(messages),
            tools => tools,
            add_generation_prompt => generation,
            bos_token => self.bos.as_str(),
            eos_token => self.eos.as_str(),
        };
        t.render(minijinja::context! { ..base, ..minijinja::Value::from_serialize(vars) }).map_err(|e| {
            eprintln!("template: {e:#}");
            "chat_template_render_failed"
        })
    }

    /// `render` with tool definitions (`tools`, as transformers passes them: none when empty).
    pub fn render_tools(
        &self,
        messages: &[Value],
        tools: &[Value],
        generation: bool,
    ) -> Result<String> {
        let t = self
            .env
            .get_template("chat")
            .map_err(|_| "chat_template_invalid")?;
        let tools = if tools.is_empty() {
            minijinja::Value::from(())
        } else {
            minijinja::Value::from_serialize(tools)
        };
        let out = t
            .render(minijinja::context! {
                messages => minijinja::Value::from_serialize(messages),
                tools => tools,
                add_generation_prompt => generation,
                bos_token => self.bos.as_str(),
                eos_token => self.eos.as_str(),
                date_string => strftime_now("%d %b %Y"),
            })
            .map_err(|e| {
                if std::env::var_os("KUNO_TEMPLATE_DEBUG").is_some() {
                    eprintln!("template: {e:#}");
                }
                "chat_template_render_failed"
            })?;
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
    fn tojson_writes_as_python() {
        let t = ChatTemplate::new("{{ x | tojson }}|{{ x | tojson(indent=2) }}", "", "").unwrap();
        let msgs = [json!({"role": "user"})];
        let out = t.env.get_template("chat").unwrap().render(minijinja::context! { x => minijinja::Value::from_serialize(json!({"b": [1, 2.0], "a": "é\"<"})) }).unwrap();
        let _ = msgs;
        assert_eq!(
            out,
            "{\"b\": [1, 2.0], \"a\": \"é\\\"<\"}|{\n  \"b\": [\n    1,\n    2.0\n  ],\n  \"a\": \"é\\\"<\"\n}"
        );
    }

    #[test]
    fn dates_format_as_strftime() {
        let d = strftime_now("%d %b %Y");
        assert_eq!(d.len(), 11);
        assert!(d.chars().nth(2) == Some(' '));
    }
}
