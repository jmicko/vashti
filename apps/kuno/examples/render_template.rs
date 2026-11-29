//! Renders an Ollama Go template for a chat (as Ollama prepares it: system messages joined into
//! .System, consecutive same-role messages merged) and prints the prompt and its token count.
//! Args: template file, model GGUF, messages JSON file.
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let t = kuno::gotmpl::Template::parse(&std::fs::read_to_string(&a[0]).unwrap()).unwrap();
    let msgs: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&a[2]).unwrap()).unwrap();
    let mut system = Vec::new();
    let mut merged: Vec<serde_json::Value> = Vec::new();
    for m in msgs {
        if m["role"] == "system" {
            system.push(m["content"].as_str().unwrap_or("").to_string());
        }
        if let Some(last) = merged.last_mut().filter(|l| l["Role"] == m["role"]) {
            let c = format!("{}\n\n{}", last["Content"].as_str().unwrap_or(""), m["content"].as_str().unwrap_or(""));
            last["Content"] = c.into();
        } else {
            merged.push(serde_json::json!({"Role": m["role"], "Content": m["content"]}));
        }
    }
    for m in merged.iter_mut() {
        m["Role"] = m["role"].clone().as_str().map(|s| s.into()).unwrap_or(m["Role"].clone());
    }
    let data = serde_json::json!({"System": system.join("\n\n"), "Messages": merged, "Tools": serde_json::Value::Null});
    let out = t.render(&data).unwrap();
    let g = kuno_llm::Gguf::open(&[&a[1]]).unwrap();
    let limits = kuno_text::TokenizerLimits { max_special_tokens: 4096, ..Default::default() };
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, limits).unwrap();
    let mut ids = tok.encode(&out, true).unwrap();
    if tok.adds_bos() && ids.first() != Some(&tok.bos_token_id()) {
        ids.insert(0, tok.bos_token_id());
    }
    println!("{}", serde_json::to_string(&out).unwrap());
    println!("tokens {}", ids.len());
}
