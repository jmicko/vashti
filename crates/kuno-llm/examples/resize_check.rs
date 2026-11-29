//! Resizes a binary PPM with vision::resize_bicubic and writes the result as PPM (to compare
//! with Pillow's Image.resize(..., BICUBIC)). Args: in.ppm out.ppm width height.
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let d = std::fs::read(&a[0]).unwrap();
    let mut f = Vec::new();
    let mut i = 0;
    while f.len() < 4 {
        while d[i].is_ascii_whitespace() {
            i += 1;
        }
        let s = i;
        while !d[i].is_ascii_whitespace() {
            i += 1;
        }
        f.push(String::from_utf8_lossy(&d[s..i]).into_owned());
    }
    let (w, h): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
    let rgb = &d[i + 1..i + 1 + w * h * 3];
    let (ow, oh): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let out = kuno_llm::vision::resize_bicubic(rgb, w, h, ow, oh);
    let mut file = format!("P6\n{ow} {oh}\n255\n").into_bytes();
    file.extend_from_slice(&out);
    std::fs::write(&a[1], file).unwrap();
}
