//! Renders a GGUF's own chat template for a chat (args: model GGUF, messages JSON file) and
//! prints the prompt as JSON (to compare with llama.cpp's --jinja /apply-template).
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let file = kuno_text::GgufFile::open(&a[0], kuno_text::GgufLimits::default()).unwrap();
    let t = kuno::chat_template::ChatTemplate::from_gguf(&file).unwrap().expect("no chat template");
    let msgs: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let generation = msgs.last().is_none_or(|m| m["role"] != "assistant");
    println!("{}", serde_json::to_string(&t.render(&msgs, generation).unwrap()).unwrap());
}
