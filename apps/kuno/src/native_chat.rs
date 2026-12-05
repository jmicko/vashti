//! Text-only rendering/parsing of the actual DASLab Qwen4exp embedded template, and of GLM
//! 5's (`render_glm`, `Format::Glm`). Tool execution belongs to the caller. All
//! generated/request buffers are transient.
use serde_json::{Value, json};
use zeroize::{Zeroize, Zeroizing};
type Result<T> = std::result::Result<T, &'static str>;
const LIMIT: usize = super::native_protocol::MAX_PROMPT_BYTES;
const OUTPUT_LIMIT: usize = 8 * 1024 * 1024;
const TOOL_GUIDE: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
// Exact text in tokenizer.chat_template of the enrolled, original model shards.
const TOOL_SUFFIX: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
/// The model's chat format: its template and its tool-call markup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Qwen3.8 Flash Next (the DASLab template).
    Qwen,
    /// Qwen4 (its own encoder, `encoding_qwen4.py`: effort turns, tight think blocks, tool turns).
    Qwen4,
    Glm,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thinking {
    Off,
    Low,
    Medium,
    High,
    /// "xhigh" (Qwen4 tells it from "high"; the others read it as High).
    XHigh,
}
impl Thinking {
    pub fn parse(v: Option<&Value>) -> Result<Self> {
        match v.filter(|v| !v.is_null()) {
            None | Some(Value::Bool(false)) => Ok(Self::Off),
            Some(Value::Bool(true)) => Ok(Self::High),
            Some(Value::String(v)) => match v.as_str() {
                "low" => Ok(Self::Low),
                "medium" => Ok(Self::Medium),
                "high" => Ok(Self::High),
                "xhigh" => Ok(Self::XHigh),
                _ => Err("native_thinking_invalid"),
            },
            _ => Err("native_thinking_invalid"),
        }
    }
    pub fn enabled(self) -> bool {
        self != Self::Off
    }
    fn instruction(self) -> &'static str {
        match self {
            Self::High | Self::XHigh => {
                "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
            }
            Self::Low => {
                "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
            }
            _ => "",
        }
    }
}
fn push(out: &mut String, s: &str) -> Result<()> {
    if out.len().checked_add(s.len()).is_none_or(|n| n > LIMIT) {
        return Err("native_prompt_too_large");
    }
    out.push_str(s);
    Ok(())
}
fn name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}
fn tool_function(v: &Value) -> Result<&Value> {
    let f = v.get("function").unwrap_or(v);
    if v.get("type").is_some_and(|v| v != "function")
        || !f.is_object()
        || !f.get("name").and_then(Value::as_str).is_some_and(name)
    {
        return Err("native_tool_invalid");
    }
    Ok(f)
}
pub fn tools(v: Option<&Value>) -> Result<Vec<Value>> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let a = v.as_array().ok_or("native_tools_invalid")?;
    if a.len() > 128 {
        return Err("native_tools_invalid");
    }
    for (i, t) in a.iter().enumerate() {
        let f = tool_function(t)?;
        if f.get("parameters").is_some_and(|p| !p.is_object())
            || a[..i]
                .iter()
                .any(|x| tool_function(x).is_ok_and(|x| x["name"] == f["name"]))
        {
            return Err("native_tool_invalid");
        }
    }
    Ok(a.clone())
}
fn text(v: &Value) -> Result<&str> {
    match v.get("content") {
        None | Some(Value::Null) => Ok(""),
        Some(Value::String(s)) => Ok(s.trim()),
        _ => Err("native_messages_invalid"),
    }
}
#[cfg(test)]
pub fn render(
    messages: &[Value],
    tools: &[Value],
    thinking: Thinking,
) -> Result<Zeroizing<Vec<u8>>> {
    render_open(messages, tools, thinking, None)
}

/// A continuation: the last message is the assistant's reply so far, to be continued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Continue {
    /// The reply stops inside its reasoning (it has reasoning and no content yet).
    pub in_thinking: bool,
}

/// Whether `messages` ask to continue their last message (an assistant's, without tool
/// calls), and where it stops.
pub fn continuation(messages: &[Value], thinking: Thinking) -> Result<Option<Continue>> {
    let Some(last) = messages.last() else {
        return Ok(None);
    };
    if last.get("role").and_then(Value::as_str) != Some("assistant") {
        return Ok(None);
    }
    if last.get("tool_calls").is_some_and(|v| !v.is_null()) {
        return Err("native_continuation_unsupported");
    }
    let content = match last.get("content") {
        None | Some(Value::Null) => "",
        Some(Value::String(s)) => s.as_str(),
        _ => return Err("native_messages_invalid"),
    };
    let reasoning = match last
        .get("thinking")
        .or_else(|| last.get("reasoning_content"))
    {
        None | Some(Value::Null) => "",
        Some(Value::String(s)) => s.as_str(),
        _ => return Err("native_messages_invalid"),
    };
    Ok(Some(Continue {
        in_thinking: thinking.enabled() && content.is_empty() && !reasoning.is_empty(),
    }))
}

/// The last message's reasoning and content as given (not trimmed: the reply continues
/// exactly where it stops).
fn open_parts(m: &Value) -> Result<(&str, &str)> {
    let s = |k: &str| match m.get(k) {
        None | Some(Value::Null) => Ok(""),
        Some(Value::String(s)) => Ok(s.as_str()),
        _ => Err("native_messages_invalid"),
    };
    let reasoning = match s("thinking")? {
        "" => s("reasoning_content")?,
        r => r,
    };
    Ok((reasoning, s("content")?))
}

/// The checks every Qwen rendering makes: known fields; pictures on user messages only;
/// reasoning and calls on assistant messages only; text content.
fn check_messages(messages: &[Value]) -> Result<()> {
    for m in messages {
        let object = m.as_object().ok_or("native_messages_invalid")?;
        if object.keys().any(|k| {
            ![
                "role",
                "content",
                "thinking",
                "reasoning_content",
                "tool_calls",
                "tool_name",
                "tool_call_id",
                "images",
            ]
            .contains(&k.as_str())
        }) {
            return Err("native_message_feature_unsupported");
        }
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or("native_messages_invalid")?;
        // Pictures: on user messages only (each shown to the model before the text).
        if role != "user"
            && m.get("images")
                .is_some_and(|v| !v.is_null() && !v.as_array().is_some_and(Vec::is_empty))
        {
            return Err("native_images_unsupported");
        }
        if role != "assistant"
            && ["thinking", "reasoning_content", "tool_calls"]
                .iter()
                .any(|k| m.get(k).is_some_and(|v| !v.is_null()))
        {
            return Err("native_message_feature_unsupported");
        }
        text(m)?;
    }
    Ok(())
}

/// As `render`; with `open`, the last message (an assistant's) is left open to continue.
pub fn render_open(
    messages: &[Value],
    tools: &[Value],
    thinking: Thinking,
    open: Option<Continue>,
) -> Result<Zeroizing<Vec<u8>>> {
    check_messages(messages)?;
    let (messages, tail) = match open {
        Some(_) => messages
            .split_last()
            .map(|(last, rest)| (rest, Some(last)))
            .ok_or("native_messages_invalid")?,
        None => (messages, None),
    };
    let mut out = Zeroizing::new(String::with_capacity(LIMIT));
    let mut system = Zeroizing::new(String::with_capacity(LIMIT));
    let mut n = 0;
    for m in messages {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or("native_messages_invalid")?;
        if !["system", "developer"].contains(&role) {
            break;
        }
        let s = text(m)?;
        if !s.is_empty() {
            if !system.is_empty() {
                push(&mut system, "\n")?;
            }
            push(&mut system, s)?;
        }
        n += 1;
    }
    if !system.is_empty() || !tools.is_empty() || !thinking.instruction().is_empty() {
        push(&mut out, "<|im_start|>system\n")?;
        if !thinking.instruction().is_empty() {
            push(&mut out, thinking.instruction())?;
            if !system.is_empty() || !tools.is_empty() {
                push(&mut out, "\n\n")?;
            }
        }
        if !tools.is_empty() {
            push(&mut out, TOOL_GUIDE)?;
            for t in tools {
                push(&mut out, "\n")?;
                let s =
                    Zeroizing::new(serde_json::to_string(t).map_err(|_| "native_tool_invalid")?);
                push(&mut out, &s)?;
            }
            push(&mut out, TOOL_SUFFIX)?;
            if !system.is_empty() {
                push(&mut out, "\n\n")?;
            }
        }
        push(&mut out, &system)?;
        push(&mut out, "<|im_end|>\n")?;
    }
    for (i, m) in messages.iter().enumerate().skip(n) {
        let obj = m.as_object().ok_or("native_messages_invalid")?;
        if obj.keys().any(|k| {
            ![
                "role",
                "content",
                "thinking",
                "reasoning_content",
                "tool_calls",
                "tool_name",
                "tool_call_id",
                "images",
            ]
            .contains(&k.as_str())
        }) {
            return Err("native_message_feature_unsupported");
        }
        let role = m["role"].as_str().ok_or("native_messages_invalid")?;
        let content = text(m)?;
        let pictures = m.get("images").and_then(Value::as_array).map_or(0, Vec::len);
        match role {
            "user" => {
                push(&mut out, "<|im_start|>user\n")?;
                // (One image token each: the worker widens it to the picture's rows.)
                for _ in 0..pictures {
                    push(&mut out, "<|vision_start|><|image_pad|><|vision_end|>")?;
                }
                push(&mut out, content)?;
                push(&mut out, "<|im_end|>\n")?;
            }
            "assistant" => {
                push(&mut out, "<|im_start|>assistant\n<think>\n")?;
                let reasoning = m.get("thinking").or_else(|| m.get("reasoning_content"));
                if let Some(r) = reasoning.filter(|r| !r.is_null()) {
                    push(
                        &mut out,
                        r.as_str().ok_or("native_messages_invalid")?.trim(),
                    )?;
                }
                push(&mut out, "\n</think>\n\n")?;
                push(&mut out, content)?;
                if let Some(calls) = m.get("tool_calls").filter(|v| !v.is_null()) {
                    let calls = calls.as_array().ok_or("native_tool_invalid")?;
                    if calls.len() > 128 {
                        return Err("native_tool_invalid");
                    }
                    for (j, c) in calls.iter().enumerate() {
                        let f = tool_function(c)?;
                        if j == 0 && !content.is_empty() {
                            push(&mut out, "\n\n")?;
                        } else if j > 0 {
                            push(&mut out, "\n")?;
                        }
                        push(&mut out, "<tool_call>\n<function=")?;
                        push(&mut out, f["name"].as_str().unwrap())?;
                        push(&mut out, ">\n")?;
                        if let Some(args) = f.get("arguments").filter(|v| !v.is_null()) {
                            let args = args.as_object().ok_or("native_tool_arguments_invalid")?;
                            for (key, v) in args {
                                if !name(key) {
                                    return Err("native_tool_arguments_invalid");
                                }
                                push(&mut out, "<parameter=")?;
                                push(&mut out, key)?;
                                push(&mut out, ">\n")?;
                                if let Some(s) = v.as_str() {
                                    push(&mut out, s)?;
                                } else {
                                    let s = Zeroizing::new(
                                        serde_json::to_string(v)
                                            .map_err(|_| "native_tool_invalid")?,
                                    );
                                    push(&mut out, &s)?;
                                }
                                push(&mut out, "\n</parameter>\n")?;
                            }
                        }
                        push(&mut out, "</function>\n</tool_call>")?;
                    }
                }
                push(&mut out, "<|im_end|>\n")?;
            }
            "tool" => {
                if i == 0 || messages[i - 1]["role"] != "tool" {
                    push(&mut out, "<|im_start|>user")?;
                }
                push(&mut out, "\n<tool_response>\n")?;
                push(&mut out, content)?;
                push(&mut out, "\n</tool_response>")?;
                if i + 1 == messages.len() || messages[i + 1]["role"] != "tool" {
                    push(&mut out, "<|im_end|>\n")?;
                }
            }
            _ => return Err("native_message_role_unsupported"),
        }
    }
    push(&mut out, "<|im_start|>assistant\n<think>\n")?;
    match (tail, open) {
        (Some(m), Some(c)) => {
            let (reasoning, content) = open_parts(m)?;
            push(&mut out, reasoning)?;
            if !c.in_thinking {
                push(&mut out, "\n</think>\n\n")?;
                push(&mut out, content)?;
            }
        }
        _ => {
            if !thinking.enabled() {
                push(&mut out, "\n</think>\n\n")?;
            }
        }
    }
    Ok(Zeroizing::new(out.as_bytes().to_vec()))
}
/// A message's content as given (Qwen4's encoder does not trim user, system or tool text).
fn raw_text(v: &Value) -> Result<&str> {
    match v.get("content") {
        None | Some(Value::Null) => Ok(""),
        Some(Value::String(s)) => Ok(s.as_str()),
        _ => Err("native_messages_invalid"),
    }
}

/// Each run of tool results in the order of the calls before it, matched by
/// `tool_call_id` to the calls' `id`s (a run with any unmatched result stays as it is),
/// as Qwen4's encoder orders them.
fn qwen4_tool_order(messages: &[Value]) -> Vec<&Value> {
    let mut out: Vec<&Value> = Vec::with_capacity(messages.len());
    let mut ids: Vec<String> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let m = &messages[i];
        match m["role"].as_str() {
            Some("assistant") => {
                ids = m["tool_calls"]
                    .as_array()
                    .map(|calls| calls.iter().map(|c| c.get("id").map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string)).unwrap_or_default()).collect())
                    .unwrap_or_default();
                out.push(m);
                i += 1;
            }
            Some("tool") => {
                let mut run = Vec::new();
                while i < messages.len() && messages[i]["role"] == "tool" {
                    let id = messages[i].get("tool_call_id").map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string));
                    // (The first call with the id: duplicates keep their first position.)
                    let at = id.and_then(|id| ids.iter().position(|x| !x.is_empty() && *x == id));
                    run.push((at, run.len(), &messages[i]));
                    i += 1;
                }
                if run.iter().all(|r| r.0.is_some()) {
                    run.sort_by_key(|r| (r.0, r.1));
                }
                out.extend(run.into_iter().map(|r| r.2));
            }
            _ => {
                out.push(m);
                i += 1;
            }
        }
    }
    out
}

/// Qwen4's prompt (`encoding_qwen4.py`, the model's own encoder): a leading system turn
/// setting the reasoning effort (with the tools), every message in its own turn, tight
/// think blocks, tool results as `tool` turns; the reply opens with `<think>` (adaptive:
/// the model may close it at once), pre-closed with thinking off. With `open`, the last
/// message (an assistant's) is left open to continue.
pub fn render_qwen4_open(
    messages: &[Value],
    tools: &[Value],
    thinking: Thinking,
    open: Option<Continue>,
) -> Result<Zeroizing<Vec<u8>>> {
    check_messages(messages)?;
    let (messages, tail) = match open {
        Some(_) => messages
            .split_last()
            .map(|(last, rest)| (rest, Some(last)))
            .ok_or("native_messages_invalid")?,
        None => (messages, None),
    };
    let mut out = Zeroizing::new(String::with_capacity(LIMIT));
    push(&mut out, "<|im_start|>system\nReasoning effort is set to ")?;
    push(
        &mut out,
        match thinking {
            Thinking::Off => "off",
            Thinking::Low => "low",
            // (Qwen4 has no medium.)
            Thinking::Medium | Thinking::High => "high",
            Thinking::XHigh => "xhigh",
        },
    )?;
    push(&mut out, ".")?;
    if !tools.is_empty() {
        push(&mut out, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")?;
        for t in tools {
            let f = tool_function(t)?;
            if t.get("type").is_some() && t.get("function").is_some() {
                py_json(&mut out, t, None)?;
            } else {
                py_json(&mut out, &json!({"type": "function", "function": f}), None)?;
            }
            push(&mut out, "\n")?;
        }
        push(&mut out, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>")?;
    }
    push(&mut out, "<|im_end|>\n")?;
    for m in qwen4_tool_order(messages) {
        let role = m["role"].as_str().ok_or("native_messages_invalid")?;
        let pictures = m.get("images").and_then(Value::as_array).map_or(0, Vec::len);
        match role {
            "system" | "developer" => {
                push(&mut out, "<|im_start|>system\n")?;
                push(&mut out, raw_text(m)?)?;
                push(&mut out, "<|im_end|>\n")?;
            }
            "user" => {
                push(&mut out, "<|im_start|>user\n")?;
                // (One image token each: the worker widens it to the picture's rows.)
                for _ in 0..pictures {
                    push(&mut out, "<|vision_start|><|image_pad|><|vision_end|>")?;
                }
                push(&mut out, raw_text(m)?)?;
                push(&mut out, "<|im_end|>\n")?;
            }
            "assistant" => {
                push(&mut out, "<|im_start|>assistant\n<think>")?;
                let reasoning = m.get("thinking").filter(|r| !r.is_null() && *r != "").or_else(|| m.get("reasoning_content"));
                if let Some(r) = reasoning.filter(|r| !r.is_null()) {
                    push(&mut out, r.as_str().ok_or("native_messages_invalid")?.trim())?;
                }
                push(&mut out, "</think>")?;
                push(&mut out, raw_text(m)?.trim())?;
                if let Some(calls) = m.get("tool_calls").filter(|v| !v.is_null()) {
                    let calls = calls.as_array().ok_or("native_tool_invalid")?;
                    if calls.len() > 128 {
                        return Err("native_tool_invalid");
                    }
                    for c in calls {
                        let f = tool_function(c)?;
                        push(&mut out, "<tool_call>\n<function=")?;
                        push(&mut out, f["name"].as_str().unwrap())?;
                        push(&mut out, ">\n")?;
                        // (OpenAI's form: the arguments as a JSON string.)
                        let mut parsed = Value::Null;
                        let args = match f.get("arguments").filter(|v| !v.is_null()) {
                            Some(Value::String(s)) if s.trim().is_empty() => None,
                            Some(Value::String(s)) => {
                                parsed = serde_json::from_str(s).map_err(|_| "native_tool_arguments_invalid")?;
                                Some(&parsed)
                            }
                            other => other,
                        };
                        if let Some(args) = args {
                            let args = args.as_object().ok_or("native_tool_arguments_invalid")?;
                            for (key, v) in args {
                                if !name(key) {
                                    return Err("native_tool_arguments_invalid");
                                }
                                push(&mut out, "<parameter=")?;
                                push(&mut out, key)?;
                                push(&mut out, ">\n")?;
                                match v.as_str() {
                                    Some(s) => push(&mut out, s)?,
                                    None => py_json(&mut out, v, None)?,
                                }
                                push(&mut out, "\n</parameter>\n")?;
                            }
                        }
                        super::native_text::scrub_json(&mut parsed);
                        push(&mut out, "</function>\n</tool_call>")?;
                    }
                }
                push(&mut out, "<|im_end|>\n")?;
            }
            "tool" => {
                push(&mut out, "<|im_start|>tool\n")?;
                push(&mut out, raw_text(m)?)?;
                push(&mut out, "\n<|im_end|>\n")?;
            }
            _ => return Err("native_message_role_unsupported"),
        }
    }
    push(&mut out, "<|im_start|>assistant\n<think>")?;
    match (tail, open) {
        (Some(m), Some(c)) => {
            let (reasoning, content) = open_parts(m)?;
            push(&mut out, reasoning)?;
            if !c.in_thinking {
                push(&mut out, "</think>")?;
                push(&mut out, content)?;
            }
        }
        _ => {
            if !thinking.enabled() {
                push(&mut out, "</think>")?;
            }
        }
    }
    Ok(Zeroizing::new(out.as_bytes().to_vec()))
}
pub struct Delta {
    pub thinking: Zeroizing<String>,
    pub content: Zeroizing<String>,
    pub calls: Vec<Value>,
}
impl Delta {
    /// Whether it carries nothing (no text, reasoning or calls).
    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.thinking.is_empty() && self.calls.is_empty()
    }
    fn empty() -> Self {
        Self {
            thinking: Zeroizing::new(String::new()),
            content: Zeroizing::new(String::new()),
            calls: Vec::new(),
        }
    }
}
pub struct Output {
    format: Format,
    pending: Zeroizing<String>,
    thinking: bool,
    tool_block: bool,
    tools: Vec<Value>,
    literal: bool,
    count: usize,
    call_index: usize,
    /// Literal output read as JSON tool calls when it starts as one (None: not yet known).
    json_calls: bool,
    json_mode: Option<bool>,
}
impl Output {
    /// Whether the reply called a tool (a call was given out).
    pub fn called(&self) -> bool {
        self.call_index > 0
    }
}
impl Drop for Output {
    fn drop(&mut self) {
        for t in &mut self.tools {
            super::native_text::scrub_json(t);
        }
    }
}
impl Output {
    #[cfg(test)]
    pub fn new(thinking: bool, tools: Vec<Value>, literal: bool) -> Self {
        Self::with_format(Format::Qwen, thinking, tools, literal)
    }
    pub fn with_format(format: Format, thinking: bool, tools: Vec<Value>, literal: bool) -> Self {
        Self {
            format,
            pending: Zeroizing::new(String::with_capacity(OUTPUT_LIMIT)),
            thinking,
            tool_block: false,
            tools,
            literal,
            count: 0,
            call_index: 0,
            json_calls: false,
            json_mode: None,
        }
    }
    /// Reads a reply that starts as a JSON tool call (`{`, `[`, `<|python_tag|>`,
    /// `[TOOL_CALLS]`: Llama 3's and Mistral's forms) as calls: held to its end, then parsed
    /// (text when it does not parse as calls of the defined tools).
    pub fn read_json_calls(&mut self) {
        self.json_calls = !self.tools.is_empty();
    }
    pub fn definitions(&self) -> &[Value] {
        &self.tools
    }
    pub fn feed(&mut self, s: &str, end: bool) -> Result<Delta> {
        self.count = self
            .count
            .checked_add(s.len())
            .ok_or("native_response_too_large")?;
        if self.count > OUTPUT_LIMIT {
            return Err("native_response_too_large");
        }
        self.pending.push_str(s);
        let mut d = Delta::empty();
        if self.literal && self.json_calls && self.json_mode != Some(false) {
            const MARKERS: [&str; 4] = ["{", "[", "<|python_tag|>", "[TOOL_CALLS]"];
            if self.json_mode.is_none() {
                let t = self.pending.trim_start();
                if t.is_empty() && !end {
                    return Ok(d);
                }
                if MARKERS.iter().any(|m| t.starts_with(m)) {
                    self.json_mode = Some(true);
                } else if !end && MARKERS.iter().any(|m| m.starts_with(t)) {
                    return Ok(d);
                } else {
                    self.json_mode = Some(false);
                }
            }
            if self.json_mode == Some(true) {
                if !end {
                    return Ok(d);
                }
                match parse_json_calls(&self.pending, &self.tools) {
                    Ok(calls) => {
                        for mut c in calls {
                            c["function"]["index"] = self.call_index.into();
                            self.call_index += 1;
                            d.calls.push(c);
                        }
                    }
                    Err(_) => d.content.push_str(&self.pending),
                }
                self.pending.zeroize();
                return Ok(d);
            }
        }
        loop {
            if self.literal {
                d.content.push_str(&self.pending);
                self.pending.zeroize();
                break;
            }
            if self.tool_block {
                let Some(at) = self.pending.find("</tool_call>") else {
                    if end {
                        return Err("native_tool_call_incomplete");
                    }
                    break;
                };
                if d.calls.len() >= 128 {
                    return Err("native_tool_call_invalid");
                }
                let mut call = match self.format {
                    Format::Qwen | Format::Qwen4 => parse_call(&self.pending[..at], &self.tools)?,
                    Format::Glm => parse_glm_call(&self.pending[..at], &self.tools)?,
                };
                call["function"]["index"] = self.call_index.into();
                self.call_index += 1;
                if self.call_index > 128 {
                    return Err("native_tool_call_invalid");
                }
                d.calls.push(call);
                self.consume(at + "</tool_call>".len());
                self.tool_block = false;
                continue;
            }
            let markers: &[&str] = if self.thinking {
                &["</think>"]
            } else if self.tools.is_empty() {
                &[]
            } else {
                &["<tool_call>"]
            };
            let found = markers
                .iter()
                .filter_map(|m| self.pending.find(m).map(|n| (n, *m)))
                .min_by_key(|x| x.0);
            if let Some((at, marker)) = found {
                if self.thinking {
                    d.thinking.push_str(&self.pending[..at]);
                } else {
                    d.content.push_str(&self.pending[..at]);
                }
                self.consume(at + marker.len());
                match marker {
                    "</think>" => self.thinking = false,
                    "<think>" => self.thinking = true,
                    _ => self.tool_block = true,
                };
                continue;
            }
            let hold = if end {
                0
            } else {
                (1..=self.pending.len().min(12))
                    .filter(|&n| {
                        self.pending.is_char_boundary(self.pending.len() - n)
                            && markers
                                .iter()
                                .any(|m| m.starts_with(&self.pending[self.pending.len() - n..]))
                    })
                    .max()
                    .unwrap_or(0)
            };
            let n = self.pending.len() - hold;
            if self.thinking {
                d.thinking.push_str(&self.pending[..n]);
            } else {
                d.content.push_str(&self.pending[..n]);
            }
            self.consume(n);
            break;
        }
        Ok(d)
    }
    fn consume(&mut self, n: usize) {
        // In-place copy avoids freeing an abandoned unguarded private prefix.
        let remaining = self.pending.len() - n;
        unsafe {
            let v = self.pending.as_mut_vec();
            v.copy_within(n.., 0);
            v[remaining..].zeroize();
            v.truncate(remaining);
        }
    }
}
/// Whether a reply's start may be a JSON tool call: None while it cannot tell yet.
pub fn may_be_call(text: &str, end: bool) -> Option<bool> {
    const MARKERS: [&str; 4] = ["{", "[", "<|python_tag|>", "[TOOL_CALLS]"];
    let t = text.trim_start();
    if t.is_empty() {
        return if end { Some(false) } else { None };
    }
    if MARKERS.iter().any(|m| t.starts_with(m)) {
        Some(true)
    } else if !end && MARKERS.iter().any(|m| m.starts_with(t)) {
        None
    } else {
        Some(false)
    }
}

/// Whether a reply is a call of a function none of `tools` defines (a model that had no use
/// for the functions inventing one).
pub fn invented_call(text: &str, tools: &[Value]) -> bool {
    matches!(parse_json_calls(text, tools), Err("native_tool_call_unknown"))
}

/// JSON tool calls (Llama 3's `{"name": f, "parameters": {...}}`, `;`-separated or not;
/// Mistral's `[TOOL_CALLS][{"name": f, "arguments": {...}}, ...]`), of the defined tools only.
fn parse_json_calls(text: &str, tools: &[Value]) -> Result<Vec<Value>> {
    let mut s = text.trim();
    for m in ["<|python_tag|>", "[TOOL_CALLS]"] {
        s = s.strip_prefix(m).unwrap_or(s).trim_start();
    }
    let mut calls = Vec::new();
    let mut add = |v: &Value| -> Result<()> {
        let o = v.as_object().ok_or("native_tool_call_invalid")?;
        let function = o
            .get("name")
            .and_then(Value::as_str)
            .ok_or("native_tool_call_invalid")?;
        if !name(function)
            || !tools
                .iter()
                .filter_map(|t| tool_function(t).ok())
                .any(|f| f["name"] == function)
        {
            return Err("native_tool_call_unknown");
        }
        let args = match o.get("parameters").or_else(|| o.get("arguments")) {
            None | Some(Value::Null) => json!({}),
            Some(Value::String(a)) => serde_json::from_str::<Value>(a)
                .ok()
                .filter(Value::is_object)
                .ok_or("native_tool_call_invalid")?,
            Some(a @ Value::Object(_)) => a.clone(),
            _ => return Err("native_tool_call_invalid"),
        };
        if calls.len() >= 128 {
            return Err("native_tool_call_invalid");
        }
        calls.push(json!({"function":{"name":function,"arguments":args}}));
        Ok(())
    };
    while !s.is_empty() {
        let mut it = serde_json::Deserializer::from_str(s).into_iter::<Value>();
        let v = it
            .next()
            .ok_or("native_tool_call_invalid")?
            .map_err(|_| "native_tool_call_invalid")?;
        match &v {
            Value::Array(a) => a.iter().try_for_each(&mut add)?,
            _ => add(&v)?,
        }
        s = s[it.byte_offset()..]
            .trim_start_matches(|c: char| c.is_whitespace() || c == ';' || c == ',');
    }
    if calls.is_empty() {
        return Err("native_tool_call_invalid");
    }
    Ok(calls)
}

fn parse_call(block: &str, tools: &[Value]) -> Result<Value> {
    let mut s = block.trim();
    s = s
        .strip_prefix("<function=")
        .ok_or("native_tool_call_invalid")?;
    let (function, rest) = s.split_once('>').ok_or("native_tool_call_invalid")?;
    let definition = tools
        .iter()
        .filter_map(|t| tool_function(t).ok())
        .find(|f| f["name"] == function)
        .ok_or("native_tool_call_unknown")?;
    if !name(function) {
        return Err("native_tool_call_invalid");
    }
    let mut args = serde_json::Map::new();
    s = rest.trim();
    while let Some(rest) = s.strip_prefix("<parameter=") {
        let (key, rest) = rest.split_once('>').ok_or("native_tool_call_invalid")?;
        if !name(key) || args.contains_key(key) {
            return Err("native_tool_call_invalid");
        }
        let (value, rest) = rest
            .split_once("</parameter>")
            .ok_or("native_tool_call_invalid")?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let schema = &definition["parameters"]["properties"][key];
        let parsed = if schema["type"] == "string" {
            Value::String(value.to_owned())
        } else {
            serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_owned()))
        };
        args.insert(key.to_owned(), parsed);
        s = rest.trim();
    }
    if s != "</function>" {
        return Err("native_tool_call_invalid");
    }
    Ok(json!({"function":{"name":function,"arguments":args}}))
}

/// A GLM call: `name<arg_key>k</arg_key><arg_value>v</arg_value>...` (string values as they
/// are, others as JSON when they parse).
fn parse_glm_call(block: &str, tools: &[Value]) -> Result<Value> {
    let block = block.trim();
    let (function, mut s) = match block.find("<arg_key>") {
        Some(at) => (block[..at].trim(), &block[at..]),
        None => (block, ""),
    };
    if !name(function) {
        return Err("native_tool_call_invalid");
    }
    let definition = tools
        .iter()
        .filter_map(|t| tool_function(t).ok())
        .find(|f| f["name"] == function)
        .ok_or("native_tool_call_unknown")?;
    let mut args = serde_json::Map::new();
    s = s.trim();
    while let Some(rest) = s.strip_prefix("<arg_key>") {
        let (key, rest) = rest
            .split_once("</arg_key>")
            .ok_or("native_tool_call_invalid")?;
        let key = key.trim();
        let rest = rest
            .trim_start()
            .strip_prefix("<arg_value>")
            .ok_or("native_tool_call_invalid")?;
        let (value, rest) = rest
            .split_once("</arg_value>")
            .ok_or("native_tool_call_invalid")?;
        if !name(key) || args.contains_key(key) {
            return Err("native_tool_call_invalid");
        }
        let schema = &definition["parameters"]["properties"][key];
        let parsed = if schema["type"] == "string" {
            Value::String(value.to_owned())
        } else {
            serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_owned()))
        };
        args.insert(key.to_owned(), parsed);
        s = rest.trim();
    }
    if !s.is_empty() {
        return Err("native_tool_call_invalid");
    }
    Ok(json!({"function":{"name":function,"arguments":args}}))
}

/// JSON as Python's `json.dumps` writes it (the template's `tojson`): `, ` and `: `
/// separators, non-ASCII as it is; `first` (if present) before the other keys.
fn py_json(out: &mut String, v: &Value, first: Option<&str>) -> Result<()> {
    match v {
        Value::Object(map) => {
            push(out, "{")?;
            let mut keys: Vec<&String> = map.keys().collect();
            if let Some(f) = first
                && let Some(i) = keys.iter().position(|k| k.as_str() == f)
            {
                let k = keys.remove(i);
                keys.insert(0, k);
            }
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    push(out, ", ")?;
                }
                let key =
                    Zeroizing::new(serde_json::to_string(k).map_err(|_| "native_tool_invalid")?);
                push(out, &key)?;
                push(out, ": ")?;
                py_json(out, &map[k], None)?;
            }
            push(out, "}")
        }
        Value::Array(items) => {
            push(out, "[")?;
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    push(out, ", ")?;
                }
                py_json(out, x, None)?;
            }
            push(out, "]")
        }
        other => {
            let s =
                Zeroizing::new(serde_json::to_string(other).map_err(|_| "native_tool_invalid")?);
            push(out, &s)
        }
    }
}

const GLM_TOOL_GUIDE: &str = "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const GLM_TOOL_SUFFIX: &str = "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>";

/// GLM 5's embedded template (transformers' rendering): `[gMASK]<sop>`, the reasoning
/// effort, the tools, then each message (`<|system|>`, `<|user|>`, `<|assistant|>` with its
/// reasoning in `<think>`, a run of tool results after one `<|observation|>`), and
/// `<|assistant|><think>` (closed at once when thinking is off).
#[cfg(test)]
pub fn render_glm(
    messages: &[Value],
    tools: &[Value],
    thinking: Thinking,
) -> Result<Zeroizing<Vec<u8>>> {
    render_glm_open(messages, tools, thinking, None)
}

/// As `render_glm`; with `open`, the last message (an assistant's) is left open.
pub fn render_glm_open(
    messages: &[Value],
    tools: &[Value],
    thinking: Thinking,
    open: Option<Continue>,
) -> Result<Zeroizing<Vec<u8>>> {
    let (messages, tail) = match open {
        Some(_) => messages
            .split_last()
            .map(|(last, rest)| (rest, Some(last)))
            .ok_or("native_messages_invalid")?,
        None => (messages, None),
    };
    // (A continued reply carries no pictures.)
    if tail.and_then(|m| m.get("images")).is_some_and(|v| !v.is_null() && !v.as_array().is_some_and(Vec::is_empty)) {
        return Err("native_images_unsupported");
    }
    let mut out = Zeroizing::new(String::with_capacity(LIMIT));
    push(&mut out, "[gMASK]<sop><|system|>Reasoning Effort: ")?;
    push(
        &mut out,
        match thinking {
            Thinking::Low => "Low",
            Thinking::Medium => "High",
            Thinking::High | Thinking::XHigh | Thinking::Off => "Max",
        },
    )?;
    if !tools.is_empty() {
        push(&mut out, GLM_TOOL_GUIDE)?;
        for t in tools {
            py_json(&mut out, tool_function(t)?, Some("name"))?;
            push(&mut out, "\n")?;
        }
        push(&mut out, GLM_TOOL_SUFFIX)?;
    }
    for (i, m) in messages.iter().enumerate() {
        let object = m.as_object().ok_or("native_messages_invalid")?;
        if object.keys().any(|k| {
            ![
                "role",
                "content",
                "thinking",
                "reasoning_content",
                "tool_calls",
                "tool_name",
                "tool_call_id",
                "images",
            ]
            .contains(&k.as_str())
        }) {
            return Err("native_message_feature_unsupported");
        }
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or("native_messages_invalid")?;
        // Pictures on user messages only (as the model's template places them).
        let pictures = match m.get("images") {
            None | Some(Value::Null) => 0,
            Some(Value::Array(a)) if role == "user" || a.is_empty() => a.len(),
            _ => return Err("native_images_unsupported"),
        };
        if role != "assistant"
            && ["thinking", "reasoning_content", "tool_calls"]
                .iter()
                .any(|k| m.get(k).is_some_and(|v| !v.is_null()))
        {
            return Err("native_message_feature_unsupported");
        }
        let content = match m.get("content") {
            None | Some(Value::Null) => "",
            Some(Value::String(s)) => s.as_str(),
            _ => return Err("native_messages_invalid"),
        };
        match role {
            "system" | "developer" => {
                push(&mut out, "<|system|>")?;
                push(&mut out, content)?;
            }
            "user" => {
                push(&mut out, "<|user|>")?;
                // (One image token each: the worker widens it to the picture's rows.)
                for _ in 0..pictures {
                    push(&mut out, "<|begin_of_image|><|image|><|end_of_image|>")?;
                }
                push(&mut out, content)?;
            }
            "assistant" => {
                push(&mut out, "<|assistant|>")?;
                let reasoning = m
                    .get("thinking")
                    .or_else(|| m.get("reasoning_content"))
                    .filter(|r| !r.is_null());
                let (reasoning, content) = match reasoning {
                    Some(r) => (Some(r.as_str().ok_or("native_messages_invalid")?), content),
                    None => match content.split_once("</think>") {
                        Some((before, after)) => (
                            Some(before.rsplit("<think>").next().unwrap_or(before)),
                            after.rsplit("</think>").next().unwrap_or(after),
                        ),
                        None => (None, content),
                    },
                };
                push(&mut out, "<think>")?;
                push(&mut out, reasoning.unwrap_or(""))?;
                push(&mut out, "</think>")?;
                push(&mut out, content.trim())?;
                if let Some(calls) = m.get("tool_calls").filter(|v| !v.is_null()) {
                    let calls = calls.as_array().ok_or("native_tool_invalid")?;
                    if calls.len() > 128 {
                        return Err("native_tool_invalid");
                    }
                    for c in calls {
                        let f = tool_function(c)?;
                        push(&mut out, "<tool_call>")?;
                        push(&mut out, f["name"].as_str().unwrap_or(""))?;
                        if let Some(args) = f.get("arguments").filter(|v| !v.is_null()) {
                            let args = args.as_object().ok_or("native_tool_arguments_invalid")?;
                            for (key, v) in args {
                                if !name(key) {
                                    return Err("native_tool_arguments_invalid");
                                }
                                push(&mut out, "<arg_key>")?;
                                push(&mut out, key)?;
                                push(&mut out, "</arg_key><arg_value>")?;
                                match v.as_str() {
                                    Some(s) => push(&mut out, s)?,
                                    None => py_json(&mut out, v, None)?,
                                }
                                push(&mut out, "</arg_value>")?;
                            }
                        }
                        push(&mut out, "</tool_call>")?;
                    }
                }
            }
            "tool" => {
                if i == 0 || messages[i - 1]["role"] != "tool" {
                    push(&mut out, "<|observation|>")?;
                }
                push(&mut out, "<tool_response>")?;
                push(&mut out, content)?;
                push(&mut out, "</tool_response>")?;
            }
            _ => return Err("native_message_role_unsupported"),
        }
    }
    push(&mut out, "<|assistant|><think>")?;
    match (tail, open) {
        (Some(m), Some(c)) => {
            let (reasoning, content) = open_parts(m)?;
            push(&mut out, reasoning)?;
            if !c.in_thinking {
                push(&mut out, "</think>")?;
                push(&mut out, content)?;
            }
        }
        _ => {
            if !thinking.enabled() {
                push(&mut out, "</think>")?;
            }
        }
    }
    Ok(Zeroizing::new(out.as_bytes().to_vec()))
}

impl Delta {
    pub fn annotate(&mut self, value: &mut Value, chat: bool) {
        let target = if chat { &mut value["message"] } else { value };
        if !self.thinking.is_empty() {
            target["thinking"] = self.thinking.as_str().into();
        }
        if !self.calls.is_empty() {
            target["tool_calls"] = Value::Array(std::mem::take(&mut self.calls));
        }
    }
}
impl Drop for Delta {
    fn drop(&mut self) {
        for c in &mut self.calls {
            super::native_text::scrub_json(c);
        }
    }
}
pub struct Collected {
    pub content: Zeroizing<String>,
    thinking: Zeroizing<String>,
    calls: Vec<Value>,
}
impl Default for Collected {
    fn default() -> Self {
        Self {
            content: Zeroizing::new(String::with_capacity(OUTPUT_LIMIT)),
            thinking: Zeroizing::new(String::with_capacity(OUTPUT_LIMIT)),
            calls: Vec::new(),
        }
    }
}
impl Drop for Collected {
    fn drop(&mut self) {
        for c in &mut self.calls {
            super::native_text::scrub_json(c);
        }
    }
}
impl Collected {
    pub fn push(&mut self, mut delta: Delta) {
        self.content.push_str(&delta.content);
        self.thinking.push_str(&delta.thinking);
        self.calls.append(&mut delta.calls);
    }
    pub fn annotate(&mut self, value: &mut Value, chat: bool) {
        let target = if chat { &mut value["message"] } else { value };
        if !self.thinking.is_empty() {
            target["thinking"] = self.thinking.as_str().into();
        }
        if !self.calls.is_empty() {
            target["tool_calls"] = Value::Array(std::mem::take(&mut self.calls));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ts() -> Vec<Value> {
        vec![
            json!({"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}),
        ]
    }
    #[test]
    fn fragmented_thinking_and_xml_tools_never_leak_markup_to_content() {
        let mut p = Output::new(true, ts(), false);
        let mut thinking = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        let s = "Plan carefully.</think>\n\n<tool_call>\n<function=weather>\n<parameter=city>\nBoston\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        for c in s.chars() {
            let mut d = p.feed(&c.to_string(), false).unwrap();
            thinking.push_str(&d.thinking);
            content.push_str(&d.content);
            calls.append(&mut d.calls);
        }
        let d = p.feed("", true).unwrap();
        content.push_str(&d.content);
        assert_eq!(thinking, "Plan carefully.");
        assert_eq!(content, "\n\n");
        assert_eq!(
            calls[0]["function"]["arguments"],
            json!({"city":"Boston","days":3})
        );
    }
    #[test]
    fn renderer_round_trips_reasoning_calls_and_multiple_tool_results() {
        let messages = vec![
            json!({"role":"user","content":"weather?"}),
            json!({"role":"assistant","content":"","thinking":"Need weather","tool_calls":[{"function":{"name":"weather","arguments":{"city":"Boston","days":3}}}]}),
            json!({"role":"tool","content":"sunny","tool_name":"weather"}),
            json!({"role":"tool","content":"warm","tool_name":"weather"}),
        ];
        let r = render(&messages, &ts(), Thinking::Low).unwrap();
        let s = std::str::from_utf8(&r).unwrap();
        assert!(s.contains("Need weather\n</think>"));
        assert!(s.contains("<parameter=days>\n3\n</parameter>"));
        assert!(s.contains("<tool_response>\nsunny\n</tool_response>\n<tool_response>\nwarm"));
        assert!(s.ends_with("assistant\n<think>\n"));
    }
    #[test]
    fn invalid_calls_fail_closed_and_literal_raw_is_untouched() {
        let mut p = Output::new(false, ts(), false);
        assert!(p.feed("<tool_call>oops", true).is_err());
        let mut p = Output::new(false, Vec::new(), true);
        assert_eq!(
            *p.feed("<think>literal 🦦", true).unwrap().content,
            "<think>literal 🦦"
        );
    }
    #[test]
    fn collected_and_streamed_calls_have_the_same_ollama_shape() {
        let mut output = Output::new(true, ts(), false);
        let mut collected = Collected::default();
        let mut delta=output.feed("plan</think><tool_call><function=weather><parameter=city>Boston</parameter><parameter=days>3</parameter></function></tool_call>",true).unwrap();
        let mut stream = json!({"message":{"role":"assistant","content":""}});
        delta.annotate(&mut stream, true);
        assert_eq!(stream["message"]["thinking"], "plan");
        assert_eq!(
            stream["message"]["tool_calls"][0]["function"]["arguments"]["days"],
            3
        );
        // Replay a separate parser to compare whole-response aggregation.
        let mut second = Output::new(true, ts(), false);
        collected.push(second.feed("plan</think><tool_call><function=weather><parameter=city>Boston</parameter><parameter=days>3</parameter></function></tool_call>",true).unwrap());
        let mut whole = json!({"message":{"role":"assistant","content":""}});
        collected.annotate(&mut whole, true);
        assert_eq!(whole, stream);
    }
    /// The expected texts are the model's embedded template rendered by jinja2 as
    /// transformers renders it (trim_blocks, lstrip_blocks). Tool definitions' keys are in
    /// sorted order (serde_json's), `name` first.
    #[test]
    fn glm_rendering_matches_the_embedded_template() {
        let cases: [(&str, Value, Value, Thinking); 6] = [
            (
                "[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>Be brief.<|user|>Hi 🦦<|assistant|><think>",
                serde_json::from_str("[{\"role\": \"system\", \"content\": \"Be brief.\"}, {\"role\": \"user\", \"content\": \"Hi 🦦\"}]").unwrap(),
                serde_json::from_str("[]").unwrap(),
                Thinking::High,
            ),
            (
                "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>One?<|assistant|><think>count</think>Two.<|user|>  Three?  <|assistant|><think>",
                serde_json::from_str("[{\"role\": \"user\", \"content\": \"One?\"}, {\"role\": \"assistant\", \"content\": \"Two.\", \"thinking\": \"count\"}, {\"role\": \"user\", \"content\": \"  Three?  \"}]").unwrap(),
                serde_json::from_str("[]").unwrap(),
                Thinking::High,
            ),
            (
                "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>One?<|assistant|><think></think>Two.<|user|>Next<|assistant|><think>",
                serde_json::from_str("[{\"role\": \"user\", \"content\": \"One?\"}, {\"role\": \"assistant\", \"content\": \"\\n Two. \\n\"}, {\"role\": \"user\", \"content\": \"Next\"}]").unwrap(),
                serde_json::from_str("[]").unwrap(),
                Thinking::High,
            ),
            (
                "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Q<|assistant|><think>",
                serde_json::from_str("[{\"role\": \"user\", \"content\": \"Q\"}]").unwrap(),
                serde_json::from_str("[]").unwrap(),
                Thinking::Low,
            ),
            (
                "[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"name\": \"weather\", \"description\": \"Get weather\", \"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, \"type\": \"object\"}}\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call><|user|>Weather?<|assistant|><think>Need weather</think><tool_call>weather<arg_key>city</arg_key><arg_value>Boston</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call><|observation|><tool_response>sunny</tool_response><tool_response>warm</tool_response><|assistant|><think>",
                serde_json::from_str("[{\"role\": \"user\", \"content\": \"Weather?\"}, {\"role\": \"assistant\", \"content\": \"\", \"tool_calls\": [{\"function\": {\"name\": \"weather\", \"arguments\": {\"city\": \"Boston\", \"days\": 3}}}], \"thinking\": \"Need weather\"}, {\"role\": \"tool\", \"content\": \"sunny\"}, {\"role\": \"tool\", \"content\": \"warm\"}]").unwrap(),
                serde_json::from_str("[{\"type\": \"function\", \"function\": {\"name\": \"weather\", \"description\": \"Get weather\", \"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, \"type\": \"object\"}}}]").unwrap(),
                Thinking::High,
            ),
            (
                "[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"name\": \"weather\", \"parameters\": {\"type\": \"object\"}}\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call><|user|>Both?<|assistant|><think></think>Checking.<tool_call>weather<arg_key>city</arg_key><arg_value>A</arg_value></tool_call><tool_call>weather<arg_key>city</arg_key><arg_value>B</arg_value></tool_call><|observation|><tool_response>x</tool_response><|user|>ok<|assistant|><think>",
                serde_json::from_str("[{\"role\": \"user\", \"content\": \"Both?\"}, {\"role\": \"assistant\", \"content\": \"Checking.\", \"tool_calls\": [{\"function\": {\"name\": \"weather\", \"arguments\": {\"city\": \"A\"}}}, {\"function\": {\"name\": \"weather\", \"arguments\": {\"city\": \"B\"}}}]}, {\"role\": \"tool\", \"content\": \"x\"}, {\"role\": \"user\", \"content\": \"ok\"}]").unwrap(),
                serde_json::from_str("[{\"type\": \"function\", \"function\": {\"name\": \"weather\", \"parameters\": {\"type\": \"object\"}}}]").unwrap(),
                Thinking::High,
            ),
        ];
        for (want, messages, tools, thinking) in cases {
            let tools = tools.as_array().unwrap().clone();
            let got = render_glm(messages.as_array().unwrap(), &tools, thinking).unwrap();
            assert_eq!(std::str::from_utf8(&got).unwrap(), want);
        }
        // Thinking off closes the block at once.
        let off = render_glm(&[json!({"role":"user","content":"Q"})], &[], Thinking::Off).unwrap();
        assert!(off.ends_with(b"<|assistant|><think></think>"));
    }
    #[test]
    fn glm_calls_parse_into_ollama_shape() {
        let mut p = Output::with_format(Format::Glm, true, ts(), false);
        let d = p
            .feed(
                "Need it.</think><tool_call>weather<arg_key>city</arg_key><arg_value>Boston</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>",
                true,
            )
            .unwrap();
        assert_eq!(*d.thinking, "Need it.");
        assert_eq!(d.calls[0]["function"]["name"], "weather");
        assert_eq!(
            d.calls[0]["function"]["arguments"],
            json!({"city":"Boston","days":3})
        );
        let mut p = Output::with_format(Format::Glm, false, ts(), false);
        assert!(p.feed("<tool_call>nope</tool_call>", true).is_err());
    }
    #[test]
    fn continuations_leave_the_reply_open_exactly_as_given() {
        let user = json!({"role":"user","content":"Tell me a story."});
        let reply = json!({"role":"assistant","content":"Once upon a ","thinking":"A short tale."});
        let messages = [user.clone(), reply];
        let open = continuation(&messages, Thinking::High).unwrap().unwrap();
        assert!(!open.in_thinking);
        let glm = render_glm_open(&messages, &[], Thinking::High, Some(open)).unwrap();
        assert!(
            glm.ends_with(
                "<|user|>Tell me a story.<|assistant|><think>A short tale.</think>Once upon a "
                    .as_bytes()
            )
        );
        let qwen = render_open(&messages, &[], Thinking::High, Some(open)).unwrap();
        assert!(qwen.ends_with(
            "<|im_start|>assistant\n<think>\nA short tale.\n</think>\n\nOnce upon a ".as_bytes()
        ));
        // Stopped inside the reasoning: it stays open there.
        let partial = [
            user.clone(),
            json!({"role":"assistant","content":"","thinking":"First, the"}),
        ];
        let open = continuation(&partial, Thinking::High).unwrap().unwrap();
        assert!(open.in_thinking);
        let glm = render_glm_open(&partial, &[], Thinking::High, Some(open)).unwrap();
        assert!(glm.ends_with("<|assistant|><think>First, the".as_bytes()));
        // Not a continuation, and one that cannot be continued.
        assert!(
            continuation(std::slice::from_ref(&user), Thinking::Off)
                .unwrap()
                .is_none()
        );
        let call = [
            user,
            json!({"role":"assistant","content":"","tool_calls":[{"function":{"name":"weather","arguments":{}}}]}),
        ];
        assert!(continuation(&call, Thinking::Off).is_err());
    }
    #[test]
    fn json_tool_calls_read_as_calls() {
        let tools = vec![
            json!({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}),
        ];
        // Llama 3's form, streamed in pieces.
        let mut o = Output::with_format(Format::Qwen, false, tools.clone(), true);
        o.read_json_calls();
        let mut calls = Vec::new();
        let mut text = String::new();
        for (piece, end) in [
            ("{\"name\": \"get_", false),
            ("weather\", \"parameters\": {\"city\": \"Paris\"}}", false),
            ("", true),
        ] {
            let d = o.feed(piece, end).unwrap();
            calls.extend(d.calls.iter().cloned());
            text.push_str(&d.content);
        }
        assert!(text.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"]["city"], "Paris");
        // Mistral's, two calls.
        let mut o = Output::with_format(Format::Qwen, false, tools.clone(), true);
        o.read_json_calls();
        let d = o.feed("[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}, {\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Oslo\\\"}\"}]", true).unwrap();
        assert_eq!(d.calls.len(), 2);
        assert_eq!(d.calls[1]["function"]["arguments"]["city"], "Oslo");
        assert_eq!(d.calls[1]["function"]["index"], 1);
        // Plain text streams as it comes; an unknown function stays text.
        let mut o = Output::with_format(Format::Qwen, false, tools.clone(), true);
        o.read_json_calls();
        assert_eq!(
            &*o.feed("It is sunny", false).unwrap().content,
            "It is sunny"
        );
        let mut o = Output::with_format(Format::Qwen, false, tools, true);
        o.read_json_calls();
        let d = o
            .feed("{\"name\": \"rm\", \"parameters\": {}}", true)
            .unwrap();
        assert!(d.calls.is_empty() && d.content.contains("rm"));
    }
}

#[cfg(test)]
mod qwen4_tests {
    use super::*;
    /// Qwen4's own template (QWEN4_TEMPLATE: a file holding the GGUF's tokenizer.chat_template)
    /// and Kuno's renderer write the same prompts.
    #[test]
    #[ignore]
    fn qwen4_prompts_match_its_template() {
        let src = std::fs::read_to_string(std::env::var("QWEN4_TEMPLATE").expect("QWEN4_TEMPLATE")).unwrap();
        // (transformers' training-mask tags render nothing.)
        let src = src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "");
        let t = crate::chat_template::ChatTemplate::new(&src, "", "<|im_end|>").unwrap();
        let weather = json!({"type": "function", "function": {"name": "weather", "description": "Get the weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}});
        let bare = json!({"name": "clock", "parameters": {"type": "object", "properties": {}}});
        // (Ours: Ollama's messages; the template's: transformers' form of the same.)
        let cases: Vec<(&str, Vec<Value>, Vec<Value>, Vec<Value>, Thinking, &str)> = vec![
            ("user", vec![json!({"role": "user", "content": "Hi there.\n"})], vec![], vec![json!({"role": "user", "content": "Hi there.\n"})], Thinking::High, "high"),
            ("off", vec![json!({"role": "system", "content": "Be brief."}), json!({"role": "user", "content": "Hi"})], vec![],
             vec![json!({"role": "system", "content": "Be brief."}), json!({"role": "user", "content": "Hi"})], Thinking::Off, "off"),
            ("history", vec![
                json!({"role": "user", "content": "A"}),
                json!({"role": "assistant", "content": "  B \n", "thinking": " think B "}),
                json!({"role": "system", "content": "mid system"}),
                json!({"role": "user", "content": "C"}),
            ], vec![], vec![
                json!({"role": "user", "content": "A"}),
                json!({"role": "assistant", "content": "  B \n", "reasoning_content": " think B "}),
                json!({"role": "system", "content": "mid system"}),
                json!({"role": "user", "content": "C"}),
            ], Thinking::Low, "low"),
            ("tools", vec![
                json!({"role": "user", "content": "Weather in Boston and the time?"}),
                json!({"role": "assistant", "content": "Checking.", "thinking": "Need tools.", "tool_calls": [
                    {"id": "a", "function": {"name": "weather", "arguments": {"city": "Boston", "days": 3}}},
                    {"id": "b", "function": {"name": "clock", "arguments": {}}}]}),
                json!({"role": "tool", "tool_call_id": "b", "content": "noon"}),
                json!({"role": "tool", "tool_call_id": "a", "content": "{\"sky\": \"clear\"}"}),
            ], vec![weather.clone(), bare.clone()], vec![
                json!({"role": "user", "content": "Weather in Boston and the time?"}),
                json!({"role": "assistant", "content": "Checking.", "reasoning_content": "Need tools.", "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "weather", "arguments": {"city": "Boston", "days": 3}}},
                    {"id": "b", "type": "function", "function": {"name": "clock", "arguments": {}}}]}),
                json!({"role": "tool", "tool_call_id": "b", "content": "noon"}),
                json!({"role": "tool", "tool_call_id": "a", "content": "{\"sky\": \"clear\"}"}),
            ], Thinking::XHigh, "xhigh"),
            ("picture", vec![json!({"role": "user", "content": "What is this?", "images": ["AAAA"]})], vec![],
             vec![json!({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]})], Thinking::Off, "off"),
        ];
        for (name, ours, tools, theirs, thinking, effort) in cases {
            let a = String::from_utf8(render_qwen4_open(&ours, &tools, thinking, None).unwrap().to_vec()).unwrap();
            let b = t.render_vars(&theirs, &tools, true, json!({"reasoning_effort": effort})).unwrap();
            assert_eq!(a, b, "{name}");
        }
        // A continued reply: the prompt stops where it does (inside the reasoning, or after it).
        let theirs = vec![json!({"role": "user", "content": "Hi"})];
        let base = t.render_vars(&theirs, &[], true, json!({"reasoning_effort": "high"})).unwrap();
        let ours = vec![json!({"role": "user", "content": "Hi"}), json!({"role": "assistant", "content": "", "thinking": "Let me"})];
        let a = String::from_utf8(render_qwen4_open(&ours, &[], Thinking::High, Some(Continue { in_thinking: true })).unwrap().to_vec()).unwrap();
        assert_eq!(a, format!("{base}Let me"));
        let ours = vec![json!({"role": "user", "content": "Hi"}), json!({"role": "assistant", "content": "Hel", "thinking": "Greet."})];
        let a = String::from_utf8(render_qwen4_open(&ours, &[], Thinking::High, Some(Continue { in_thinking: false })).unwrap().to_vec()).unwrap();
        assert_eq!(a, format!("{base}Greet.</think>Hel"));
    }
}
