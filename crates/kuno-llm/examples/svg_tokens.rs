//! Unlimited-SVG's tokenizer from the imported GGUF: decodes a reference run's generated ids
//! (`generated.txt`, space-separated) and compares the text with the reference's `raw.txt`;
//! encodes " SVG:" (the prompt's text). Usage: svg_tokens <model.gguf> <reference out dir>...
fn main() {
    let mut args = std::env::args().skip(1);
    let g = kuno_llm::Gguf::open(&[args.next().unwrap()]).unwrap();
    let t = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).unwrap();
    println!("\" SVG:\" -> {:?}", t.encode(" SVG:", false).unwrap());
    for dir in args {
        let ids: Vec<u32> = std::fs::read_to_string(format!("{dir}/generated.txt")).unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
        let body: Vec<u32> = ids.iter().copied().filter(|&i| i != 1).collect();
        let text = t.decode(&body).unwrap();
        let want = std::fs::read_to_string(format!("{dir}/raw.txt")).unwrap();
        let same = text.trim() == want;
        println!("{dir}: {} tokens, decoded {} chars, reference {} chars, identical {same}", ids.len(), text.len(), want.len());
        if !same {
            let at = text.trim().bytes().zip(want.bytes()).position(|(a, b)| a != b).unwrap_or(0);
            println!("  first difference at byte {at}: {:?} vs {:?}", &text.trim()[at.saturating_sub(20)..(at + 40).min(text.trim().len())], &want[at.saturating_sub(20)..(at + 40).min(want.len())]);
        }
        let again = t.encode(&want, false).unwrap();
        println!("  re-encoded reference text: {} tokens, same ids {}", again.len(), again == body);
    }
}
