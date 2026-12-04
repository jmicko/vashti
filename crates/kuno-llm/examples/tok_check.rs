//! Prints the token ids of each stdin line (one JSON array per line), to compare with llama-tokenize.
use std::io::BufRead;
fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = kuno_llm::Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    for line in std::io::stdin().lock().lines() {
        let text = line.unwrap().replace("\\n", "\n");
        println!("{}", serde_json::to_string(&tok.encode(&text, false).expect("encode")).unwrap());
    }
}
