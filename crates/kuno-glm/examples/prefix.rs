//! `prefix <shard dir> <text a> <text b>`: whether b's tokens start with a's (and where they
//! part).
fn main() {
    let mut args = std::env::args().skip(1);
    let dir = std::path::PathBuf::from(args.next().unwrap());
    let a = std::fs::read_to_string(args.next().unwrap()).unwrap();
    let b = std::fs::read_to_string(args.next().unwrap()).unwrap();
    let mut shards: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    shards.sort();
    let model = kuno_glm::Model::open(&shards).unwrap();
    let t = model.tokenizer().unwrap();
    let (x, y) = (t.encode(&a, true).unwrap(), t.encode(&b, true).unwrap());
    let at = x.iter().zip(&y).position(|(p, q)| p != q);
    println!(
        "a {} tokens, b {}; b starts with a: {}; first difference {at:?}",
        x.len(),
        y.len(),
        y.starts_with(&x)
    );
    if let Some(i) = at {
        println!(
            "a[{i}..] {:?}  b[{i}..] {:?}",
            &x[i..(i + 4).min(x.len())],
            &y[i..(i + 4).min(y.len())]
        );
    }
}
