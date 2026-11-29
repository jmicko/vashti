//! Counts the GGUF formats of the expert tensors (per name kind).
fn main() {
    let files: Vec<std::path::PathBuf> = std::env::args().skip(1).map(Into::into).collect();
    let g = kuno_llm::Gguf::open(&files).unwrap();
    let mut c = std::collections::BTreeMap::new();
    for (name, info) in g.file.tensors() {
        if name.starts_with("blk.") && name.ends_with(".weight") && !name.contains("norm") {
            let part = name.split('.').nth(2).unwrap_or("").to_string();
            *c.entry((part, format!("{:?}", info.dtype()))).or_insert(0) += 1;
        }
    }
    println!("{c:?}");
}
