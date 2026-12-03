//! `kuno svg-import <dir> <out.gguf>`: Baidu's Unlimited-SVG (Hugging Face `baidu/Unlimited-SVG`:
//! `model-00001-of-000001.safetensors`, `tokenizer.json`) as one GGUF file for Kuno's language
//! engine. The weights are copied byte for byte (BF16 as published); only names change, the
//! language model's experts are stacked per layer as `blk.N.ffn_{gate,up,down}_exps`, and the
//! tokenizer (byte-level BPE plus its added tokens) goes into the metadata.
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;

use kuno_image::engine::safetensors::Safetensors;

const ARCH: &str = "deepseek-ocr";
const ALIGN: u64 = 32;
const LAYERS: usize = 12;
const EXPERTS: usize = 64;
const VOCAB: usize = 129280;

enum Value {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    Strs(Vec<String>),
    I32s(Vec<i32>),
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn value(out: &mut Vec<u8>, v: &Value) {
    let put = |out: &mut Vec<u8>, t: u32| out.extend_from_slice(&t.to_le_bytes());
    match v {
        Value::U32(x) => {
            put(out, 4);
            out.extend_from_slice(&x.to_le_bytes());
        }
        Value::F32(x) => {
            put(out, 6);
            out.extend_from_slice(&x.to_le_bytes());
        }
        Value::Bool(x) => {
            put(out, 7);
            out.push(*x as u8);
        }
        Value::Str(s) => {
            put(out, 8);
            string(out, s);
        }
        Value::Strs(list) => {
            put(out, 9);
            put(out, 8);
            out.extend_from_slice(&(list.len() as u64).to_le_bytes());
            for s in list {
                string(out, s);
            }
        }
        Value::I32s(list) => {
            put(out, 9);
            put(out, 5);
            out.extend_from_slice(&(list.len() as u64).to_le_bytes());
            for x in list {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

/// A tensor of the output: its GGUF type, dimensions (innermost first) and the source tensors
/// whose bytes follow one another.
struct Planned {
    name: String,
    kind: u32,
    dims: Vec<u64>,
    sources: Vec<String>,
    bytes: u64,
}

/// The output name of a source tensor (None: stacked with others or unused).
fn rename(name: &str) -> Option<String> {
    let n = name.strip_prefix("model.").unwrap_or(name);
    let mapped = if name == "lm_head.weight" {
        "output.weight".into()
    } else if n == "embed_tokens.weight" {
        "token_embd.weight".into()
    } else if n == "norm.weight" {
        "output_norm.weight".into()
    } else if let Some(rest) = n.strip_prefix("layers.") {
        let (l, rest) = rest.split_once('.')?;
        if rest.starts_with("mlp.experts.") {
            return None;
        }
        let rest = rest
            .replace("self_attn.", "attn.")
            .replace("mlp.shared_experts.", "shexp.")
            .replace("mlp.", "ffn.")
            .replace("input_layernorm", "attn_norm")
            .replace("post_attention_layernorm", "ffn_norm");
        format!("blk.{l}.{rest}")
    } else if let Some(rest) = n.strip_prefix("sam_model.") {
        format!("sam.{rest}")
    } else if let Some(rest) = n.strip_prefix("vision_model.transformer.layers.") {
        format!("clip.blk.{rest}")
    } else if let Some(rest) = n.strip_prefix("vision_model.") {
        format!("clip.{rest}")
    } else if let Some(rest) = n.strip_prefix("projector.layers.") {
        format!("proj.{rest}")
    } else {
        n.to_string()
    };
    Some(mapped)
}

fn kind_of(stored: &str) -> Result<(u32, u64), &'static str> {
    match stored {
        "BF16" => Ok((30, 2)),
        "F16" => Ok((1, 2)),
        "F32" => Ok((0, 4)),
        _ => Err("svg_import_tensor_type"),
    }
}

/// The tokenizer as GGUF metadata: byte-level BPE (`gpt2`), the vocabulary by id (ids no token
/// names become unused controls up to the embedding's rows), added tokens as controls
/// (special) or user-defined (literal text such as `<svg`), the merges.
fn tokenizer(dir: &Path) -> Result<Vec<(String, Value)>, &'static str> {
    let text = std::fs::read_to_string(dir.join("tokenizer.json")).map_err(|_| "svg_import_tokenizer_missing")?;
    let json: serde_json::Value = serde_json::from_str(&text).map_err(|_| "svg_import_tokenizer_invalid")?;
    let model = &json["model"];
    if model["type"] != "BPE" {
        return Err("svg_import_tokenizer_invalid");
    }
    let mut tokens = vec![String::new(); VOCAB];
    let mut types = vec![0i32; VOCAB];
    for (token, id) in model["vocab"].as_object().ok_or("svg_import_tokenizer_invalid")? {
        let id = id.as_u64().ok_or("svg_import_tokenizer_invalid")? as usize;
        *tokens.get_mut(id).ok_or("svg_import_tokenizer_invalid")? = token.clone();
        types[id] = 1;
    }
    for added in json["added_tokens"].as_array().ok_or("svg_import_tokenizer_invalid")? {
        let id = added["id"].as_u64().ok_or("svg_import_tokenizer_invalid")? as usize;
        let content = added["content"].as_str().ok_or("svg_import_tokenizer_invalid")?;
        *tokens.get_mut(id).ok_or("svg_import_tokenizer_invalid")? = content.to_string();
        types[id] = if added["special"] == true { 3 } else { 4 };
    }
    for (id, t) in tokens.iter_mut().enumerate() {
        if types[id] == 0 {
            *t = format!("<unused{id}>");
            types[id] = 5;
        }
    }
    let merges = model["merges"]
        .as_array()
        .ok_or("svg_import_tokenizer_invalid")?
        .iter()
        .map(|m| match m {
            serde_json::Value::String(s) => Ok(s.clone()),
            serde_json::Value::Array(pair) if pair.len() == 2 => Ok(format!(
                "{} {}",
                pair[0].as_str().ok_or("svg_import_tokenizer_invalid")?,
                pair[1].as_str().ok_or("svg_import_tokenizer_invalid")?
            )),
            _ => Err("svg_import_tokenizer_invalid"),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(vec![
        ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::Str("deepseek-v3".into())),
        ("tokenizer.ggml.tokens".into(), Value::Strs(tokens)),
        ("tokenizer.ggml.token_type".into(), Value::I32s(types)),
        ("tokenizer.ggml.merges".into(), Value::Strs(merges)),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.padding_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
        ("tokenizer.ggml.add_eos_token".into(), Value::Bool(false)),
    ])
}

pub fn run(dir: &Path, out: &Path) -> Result<(), &'static str> {
    let file = Safetensors::open(&dir.join("model-00001-of-000001.safetensors"))?;
    // The plan: every renamed tensor, then each layer's experts stacked.
    let mut plan: Vec<Planned> = Vec::new();
    let names: Vec<String> = file.names().map(str::to_string).collect();
    let mut seen = std::collections::BTreeSet::new();
    for source in &names {
        let Some(name) = rename(source) else { continue };
        let stored = file.kind(source).ok_or("svg_import_tensor_type")?;
        let (kind, size) = kind_of(stored)?;
        let shape = file.shape(source).ok_or("model_tensor_missing")?;
        let count: usize = shape.iter().product();
        if !seen.insert(name.clone()) {
            return Err("svg_import_duplicate_tensor");
        }
        plan.push(Planned { name, kind, dims: shape.iter().rev().map(|&d| d as u64).collect(), sources: vec![source.clone()], bytes: count as u64 * size });
    }
    for l in 1..LAYERS {
        for (part, short) in [("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")] {
            let sources: Vec<String> = (0..EXPERTS).map(|e| format!("model.layers.{l}.mlp.experts.{e}.{part}.weight")).collect();
            let shape = file.shape(&sources[0]).ok_or("model_tensor_missing")?.to_vec();
            for s in &sources {
                if file.shape(s) != Some(&shape[..]) || file.kind(s) != Some("BF16") {
                    return Err("svg_import_expert_mismatch");
                }
            }
            let count: usize = shape.iter().product();
            plan.push(Planned {
                name: format!("blk.{l}.ffn_{short}_exps.weight"),
                kind: 30,
                dims: vec![shape[1] as u64, shape[0] as u64, EXPERTS as u64],
                sources,
                bytes: (count * EXPERTS * 2) as u64,
            });
        }
    }
    let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).map_err(|_| "svg_import_config_missing")?)
        .map_err(|_| "svg_import_config_invalid")?;
    let lc = &config["language_config"];
    let u = |k: &str| lc[k].as_u64().map(|v| v as u32).ok_or("svg_import_config_invalid");
    if lc["use_mla"] != false || u("num_hidden_layers")? as usize != LAYERS || u("n_routed_experts")? as usize != EXPERTS || u("vocab_size")? as usize != VOCAB {
        return Err("svg_import_config_unsupported");
    }
    let a = |k: &str| format!("{ARCH}.{k}");
    let mut meta: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::Str(ARCH.into())),
        ("general.name".into(), Value::Str("Unlimited-SVG".into())),
        ("general.alignment".into(), Value::U32(ALIGN as u32)),
        (a("context_length"), Value::U32(u("max_position_embeddings")?)),
        (a("embedding_length"), Value::U32(u("hidden_size")?)),
        (a("block_count"), Value::U32(u("num_hidden_layers")?)),
        (a("feed_forward_length"), Value::U32(u("intermediate_size")?)),
        (a("expert_feed_forward_length"), Value::U32(u("moe_intermediate_size")?)),
        (a("expert_count"), Value::U32(u("n_routed_experts")?)),
        (a("expert_used_count"), Value::U32(u("num_experts_per_tok")?)),
        (a("expert_shared_count"), Value::U32(u("n_shared_experts")?)),
        (a("leading_dense_block_count"), Value::U32(u("first_k_dense_replace")?)),
        (a("attention.head_count"), Value::U32(u("num_attention_heads")?)),
        (a("attention.head_count_kv"), Value::U32(u("num_key_value_heads")?)),
        // configuration_deepseek_v2.py's defaults (config.json names neither).
        (a("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (a("rope.freq_base"), Value::F32(10000.0)),
        (a("image_token_id"), Value::U32(128815)),
    ];
    meta.extend(tokenizer(dir)?);
    // Header, metadata, tensor infos.
    let mut head = b"GGUF".to_vec();
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(plan.len() as u64).to_le_bytes());
    head.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in &meta {
        string(&mut head, k);
        value(&mut head, v);
    }
    let mut offset = 0u64;
    let mut offsets = BTreeMap::new();
    for p in &plan {
        string(&mut head, &p.name);
        head.extend_from_slice(&(p.dims.len() as u32).to_le_bytes());
        for d in &p.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&p.kind.to_le_bytes());
        head.extend_from_slice(&offset.to_le_bytes());
        offsets.insert(p.name.clone(), offset);
        offset = (offset + p.bytes).next_multiple_of(ALIGN);
    }
    let partial = out.with_extension("gguf.partial");
    let mut w = BufWriter::with_capacity(1 << 24, std::fs::File::create(&partial).map_err(|_| "svg_import_write_failed")?);
    let pad = |w: &mut BufWriter<std::fs::File>, n: u64| w.write_all(&vec![0u8; n as usize]).map_err(|_| "svg_import_write_failed");
    w.write_all(&head).map_err(|_| "svg_import_write_failed")?;
    pad(&mut w, (head.len() as u64).next_multiple_of(ALIGN) - head.len() as u64)?;
    let mut at = 0u64;
    for p in &plan {
        pad(&mut w, offsets[&p.name] - at)?;
        at = offsets[&p.name];
        let mut written = 0u64;
        for s in &p.sources {
            let (_, _, bytes) = file.raw(s)?;
            w.write_all(&bytes).map_err(|_| "svg_import_write_failed")?;
            written += bytes.len() as u64;
        }
        if written != p.bytes {
            return Err("svg_import_size_mismatch");
        }
        at += written;
    }
    pad(&mut w, at.next_multiple_of(ALIGN) - at)?;
    w.flush().map_err(|_| "svg_import_write_failed")?;
    drop(w);
    std::fs::rename(&partial, out).map_err(|_| "svg_import_write_failed")?;
    eprintln!("svg-import: {} tensors, {:.2} GB", plan.len(), at as f64 / 1e9);
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn names_are_short_and_mapped() {
        use super::rename;
        assert_eq!(rename("lm_head.weight").unwrap(), "output.weight");
        assert_eq!(rename("model.layers.3.self_attn.q_proj.weight").unwrap(), "blk.3.attn.q_proj.weight");
        assert_eq!(rename("model.layers.0.mlp.gate_proj.weight").unwrap(), "blk.0.ffn.gate_proj.weight");
        assert_eq!(rename("model.layers.5.mlp.shared_experts.up_proj.weight").unwrap(), "blk.5.shexp.up_proj.weight");
        assert_eq!(rename("model.layers.5.mlp.gate.weight").unwrap(), "blk.5.ffn.gate.weight");
        assert!(rename("model.layers.5.mlp.experts.7.up_proj.weight").is_none());
        let longest = rename("model.vision_model.transformer.layers.23.self_attn.out_proj.weight").unwrap();
        assert_eq!(longest, "clip.blk.23.self_attn.out_proj.weight");
        assert!(longest.len() < 64);
    }
}
