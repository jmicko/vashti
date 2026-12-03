//! Unlimited-SVG's preparation against the reference's (Pillow's): the canvas from each picture
//! compared byte for byte with the reference's input-2048.png.
//! Usage: svg_prepare <picture> <reference input-2048.png>...
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    for pair in args.chunks(2) {
        let (canvas, b) = kuno_llm::svg_vision::prepare(&std::fs::read(&pair[0]).unwrap()).unwrap();
        let want = image::open(&pair[1]).unwrap().to_rgb8().into_raw();
        let diff = canvas.iter().zip(&want).filter(|(a, b)| a != b).count();
        let worst = canvas.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
        assert_eq!(kuno_llm::svg_vision::picture_box(&std::fs::read(&pair[0]).unwrap()).unwrap(), b);
        println!("{}: box {b:?}, {diff} of {} bytes differ (at most by {worst})", pair[0], want.len());
    }
}
