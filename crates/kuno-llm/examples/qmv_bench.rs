//! Bandwidth of qmv per weight: `qmv_bench <shards...>` (tensors from QMV_TENSORS, comma
//! separated, default a set of qwen4exp's), each run REPS times in one pass.
use kuno_image::engine::gpu::{Gpu, Select, Step, bytes_of};
use kuno_llm::{Gguf, quant};

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let k = quant::Kernels::new(&gpu).expect("kernels");
    eprintln!("subgroup {}", k.lanes);
    let names = std::env::var("QMV_TENSORS").unwrap_or_else(|_| {
        "output.weight,blk.0.attn_qkv.weight,blk.1.attn_qkv.weight,blk.0.attn_gate.weight,blk.2.attn_gate.weight,\
blk.0.ssm_out.weight,blk.0.hc_attn_down.weight,blk.0.hc_attn_up.weight,blk.0.hc_attn_inject.weight,\
blk.0.ffn_gate_inp.weight,blk.0.ffn_down_shexp.weight,blk.0.ffn_gate_shexp.weight,blk.3.attn_q.weight"
            .into()
    });
    let reps = 20;
    for name in names.split(',') {
        let m = g.matrix(name).expect("tensor");
        let q = quant::QMat::upload(&gpu, &m, 1).expect("upload");
        let x = quant::upload(&gpu, bytes_of(&vec![0.01f32; m.cols])).unwrap();
        let y = gpu.buffer((m.rows * 4) as u64).unwrap();
        let c = q.constants(0, 0, 0, false);
        let bufs = [&q.buffer, &x, &y, &k.tables];
        let steps: Vec<Step> = (0..reps).map(|_| k.qmv(&bufs, &c)).collect();
        gpu.pass(&steps).unwrap();
        let t = gpu.pass_profiled(&steps, &[]).unwrap();
        let ns = t[1..].iter().sum::<f64>() / (reps - 1) as f64;
        let bytes = m.bytes.len() as f64;
        println!("{name:32} {:?} {}x{}: {:7.1} us  {:6.1} GB/s", m.dtype, m.rows, m.cols, ns / 1e3, bytes / ns);
    }
}
