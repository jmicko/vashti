//! Prints a model's architecture metadata and the shapes and formats of one block's tensors.
fn main() {
    let files: Vec<std::path::PathBuf> = std::env::args().skip(1).filter(|a| !a.starts_with("blk")).map(Into::into).collect();
    let block = std::env::args().skip(1).find(|a| a.starts_with("blk")).unwrap_or("blk.3.".into());
    let g = kuno_llm::Gguf::open(&files).unwrap();
    let mut keys: Vec<_> = g.file.metadata().keys().filter(|k| !k.starts_with("tokenizer")).cloned().collect();
    keys.sort();
    for k in keys {
        let v = format!("{:?}", g.file.metadata()[&k]);
        println!("{k} = {}", if v.len() > 160 { format!("{}...", &v[..160]) } else { v });
    }
    let mut names: Vec<_> = g.file.tensors().keys().filter(|n| n.starts_with(&block) || !n.starts_with("blk")).cloned().collect();
    names.sort();
    for n in names {
        let i = &g.file.tensors()[&n];
        println!("{n} {:?} {:?}", i.dtype(), i.dimensions());
    }
}
