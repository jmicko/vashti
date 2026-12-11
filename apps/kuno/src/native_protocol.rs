//! Private worker pipe ABI. Content never appears in argv or diagnostics.
//! A generate frame has fixed controls followed by bounded rendered UTF-8.
use std::io::{self, Read, Write};
use zeroize::{Zeroize, Zeroizing};
pub const REQUEST_MAGIC: &[u8; 4] = b"KNT2";
/// KNT2 with a flags word after the controls (`FLAG_CONTINUATION`). Sent only when a flag
/// is set, so a worker that reads only KNT2 serves every other request.
pub const REQUEST_MAGIC_FLAGS: &[u8; 4] = b"KNT3";
/// The prompt ends inside the model's reply: the first token may not end it.
pub const FLAG_CONTINUATION: u32 = 1;
/// Pictures follow the flags: a count, then each as its length and its file bytes (JPEG, PNG,
/// ...), before the prompt; the prompt marks each with one image token (the worker widens it
/// to the picture's rows).
pub const FLAG_IMAGES: u32 = 2;
pub const MAX_IMAGES: usize = 16;
/// A request to free device memory without unloading (no prompt; a u64 of bytes follows the
/// flags): the worker answers FREED with the bytes it freed, or REJECTED.
pub const FLAG_FREE: u32 = 4;
/// With FLAG_FREE: host memory to give up as well (a second u64 follows): the model parks
/// and drops its least used experts to the file (it keeps the ones its device held).
pub const FLAG_FREE_RAM: u32 = 8;
/// Not exact: an f32 follows (after any FLAG_FREE values): the share of a token's chosen
/// expert weight below which an expert its CPU would compute is left out (GLM; a model
/// without host experts ignores it). A "funky" model name asks for it.
pub const FLAG_SKIP: u32 = 16;
/// The chat cache's key: 32 bytes follow (after any FLAG_SKIP value). The worker encrypts
/// the chats it keeps on disk with it (its files under another key are deleted); a request
/// without one leaves the disk alone.
pub const FLAG_CACHE_KEY: u32 = 32;
pub const MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;
pub const RESPONSE_MAGIC: &[u8; 4] = b"KNR2";
pub const MAX_PROMPT_BYTES: usize = 1024 * 1024;
pub const MAX_FRAME_BYTES: usize = 64 * 1024;
pub const TEXT: u8 = 1;
pub const DONE: u8 = 2;
pub const ERROR: u8 = 3;
pub const CLOSED: u8 = 4;
pub const READY: u8 = 5;
/// Rejected before model execution; the retained worker remains clean and usable.
pub const REJECTED: u8 = 6;
/// The bytes a FLAG_FREE request freed: device, host, host the model could still give up,
/// the device's freed by its experts alone, before it parked, and the host memory it must
/// have back before it runs again (five u64; older workers: the device's only, or the first
/// three or four).
pub const FREED: u8 = 7;
/// As FREED, and the model parked: it gave up its whole device (asked for more than its
/// experts hold) and keeps them in host memory; its next request takes the device again.
pub const PARKED: u8 = 8;
pub const CONTROL_BYTES: usize = 36;
pub const DEFAULT_CONTEXT: u32 = 32768;
/// The most positions a worker or request may ask for (engines with growing caches take
/// memory only for what a conversation uses).
pub const MAX_CONTEXT: u32 = 131072;

pub struct Generate {
    pub prompt: Zeroizing<Vec<u8>>,
    pub outputs: u32,
    pub context: u32,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: i32,
    /// Continues the reply the prompt ends in (`FLAG_CONTINUATION`).
    pub continuation: bool,
    /// Pictures, in prompt order (`FLAG_IMAGES`).
    pub images: Vec<Zeroizing<Vec<u8>>>,
    /// Device bytes to free (`FLAG_FREE`; a preload's shape otherwise).
    pub free: Option<u64>,
    /// Host bytes to free as well (`FLAG_FREE_RAM`, with `free`).
    pub free_ram: Option<u64>,
    /// Light host experts left out (`FLAG_SKIP`; 0 = exact).
    pub skip: f32,
    /// The chat cache's key (`FLAG_CACHE_KEY`).
    pub cache_key: Option<Zeroizing<[u8; 32]>>,
}
impl Drop for Generate {
    fn drop(&mut self) {
        self.outputs.zeroize();
        self.context.zeroize();
        self.seed.zeroize();
        self.temperature.zeroize();
        self.top_p.zeroize();
        self.min_p.zeroize();
        self.top_k.zeroize();
    }
}
fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "native_worker_frame_invalid")
}
impl Generate {
    pub fn validate(&self) -> io::Result<()> {
        if !(512..=MAX_CONTEXT).contains(&self.context) {
            return Err(bad());
        }
        if !self.skip.is_finite() || !(0.0..=1.0).contains(&self.skip) {
            return Err(bad());
        }
        if self.free.is_some() && (!self.prompt.is_empty() || self.continuation || !self.images.is_empty() || self.skip > 0.0) {
            return Err(bad());
        }
        if self.prompt.is_empty()
            && self.outputs == 0
            && self.seed == 0
            && self.temperature == 0.
            && self.top_p == 1.
            && self.min_p == 0.
            && self.top_k == 1
        {
            return Ok(());
        }
        if self.prompt.is_empty()
            || self.prompt.len() > MAX_PROMPT_BYTES
            || std::str::from_utf8(&self.prompt).is_err()
            || self.outputs == 0
            || self.outputs > self.context.saturating_sub(9)
            || !self.temperature.is_finite()
            || !(0.0..=10.0).contains(&self.temperature)
            || !self.top_p.is_finite()
            || self.top_p <= 0.0
            || self.top_p > 1.0
            || !self.min_p.is_finite()
            || !(0.0..=1.0).contains(&self.min_p)
            || !(0..=64).contains(&self.top_k)
        {
            return Err(bad());
        }
        Ok(())
    }
    /// The frame before the prompt: the magic, the controls, and (KNT3) the flags.
    pub fn header(&self) -> io::Result<Zeroizing<Vec<u8>>> {
        let raw = self.controls()?;
        let mut out = Zeroizing::new(Vec::with_capacity(4 + CONTROL_BYTES + 4));
        if self.continuation || !self.images.is_empty() || self.free.is_some() || self.skip > 0.0 || self.cache_key.is_some() {
            let ram = self.free.is_some() && self.free_ram.is_some();
            let flags = if self.continuation { FLAG_CONTINUATION } else { 0 }
                | if self.images.is_empty() { 0 } else { FLAG_IMAGES }
                | if self.free.is_some() { FLAG_FREE } else { 0 }
                | if ram { FLAG_FREE_RAM } else { 0 }
                | if self.skip > 0.0 { FLAG_SKIP } else { 0 }
                | if self.cache_key.is_some() { FLAG_CACHE_KEY } else { 0 };
            out.extend_from_slice(REQUEST_MAGIC_FLAGS);
            out.extend_from_slice(&*raw);
            out.extend_from_slice(&flags.to_le_bytes());
            if let Some(bytes) = self.free {
                out.extend_from_slice(&bytes.to_le_bytes());
                if let (true, Some(ram)) = (ram, self.free_ram) {
                    out.extend_from_slice(&ram.to_le_bytes());
                }
            }
            if self.skip > 0.0 {
                out.extend_from_slice(&self.skip.to_le_bytes());
            }
            if let Some(key) = &self.cache_key {
                out.extend_from_slice(&key[..]);
            }
            if !self.images.is_empty() {
                out.extend_from_slice(&(self.images.len() as u32).to_le_bytes());
            }
        } else {
            out.extend_from_slice(REQUEST_MAGIC);
            out.extend_from_slice(&*raw);
        }
        Ok(out)
    }
    pub fn controls(&self) -> io::Result<Zeroizing<[u8; CONTROL_BYTES]>> {
        self.validate()?;
        let mut raw = Zeroizing::new([0u8; CONTROL_BYTES]);
        raw[0..4].copy_from_slice(&(self.prompt.len() as u32).to_le_bytes());
        raw[4..8].copy_from_slice(&self.outputs.to_le_bytes());
        raw[8..16].copy_from_slice(&self.seed.to_le_bytes());
        raw[16..20].copy_from_slice(&self.temperature.to_le_bytes());
        raw[20..24].copy_from_slice(&self.top_p.to_le_bytes());
        raw[24..28].copy_from_slice(&self.min_p.to_le_bytes());
        raw[28..32].copy_from_slice(&self.top_k.to_le_bytes());
        raw[32..36].copy_from_slice(&self.context.to_le_bytes());
        Ok(raw)
    }
}
/// EOF at a frame boundary is graceful shutdown. Truncation is a failure.
pub fn read_request(reader: &mut impl Read) -> io::Result<Option<Generate>> {
    let mut magic = [0; 4];
    loop {
        match reader.read(&mut magic[..1]) {
            Ok(0) => return Ok(None),
            Ok(1) => break,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            _ => return Err(bad()),
        }
    }
    reader.read_exact(&mut magic[1..])?;
    let flags = match &magic {
        m if m == REQUEST_MAGIC => false,
        m if m == REQUEST_MAGIC_FLAGS => true,
        _ => return Err(bad()),
    };
    let mut raw = Zeroizing::new([0u8; CONTROL_BYTES]);
    reader.read_exact(&mut *raw)?;
    let word = |at| u32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
    let length = word(0) as usize;
    if length > MAX_PROMPT_BYTES {
        return Err(bad());
    }
    let mut request = Generate {
        prompt: Zeroizing::new(vec![0; length]),
        outputs: word(4),
        context: word(32),
        seed: u64::from_le_bytes(raw[8..16].try_into().unwrap()),
        temperature: f32::from_bits(word(16)),
        top_p: f32::from_bits(word(20)),
        min_p: f32::from_bits(word(24)),
        top_k: i32::from_le_bytes(raw[28..32].try_into().unwrap()),
        continuation: false,
        images: Vec::new(),
        free: None,
        free_ram: None,
        skip: 0.0,
        cache_key: None,
    };
    if flags {
        let mut word = [0u8; 4];
        reader.read_exact(&mut word)?;
        let bits = u32::from_le_bytes(word);
        if bits & !(FLAG_CONTINUATION | FLAG_IMAGES | FLAG_FREE | FLAG_FREE_RAM | FLAG_SKIP | FLAG_CACHE_KEY) != 0 || (bits & FLAG_FREE_RAM != 0 && bits & FLAG_FREE == 0) {
            return Err(bad());
        }
        request.continuation = bits & FLAG_CONTINUATION != 0;
        if bits & FLAG_FREE != 0 {
            let mut long = [0u8; 8];
            reader.read_exact(&mut long)?;
            request.free = Some(u64::from_le_bytes(long));
            if bits & FLAG_FREE_RAM != 0 {
                reader.read_exact(&mut long)?;
                request.free_ram = Some(u64::from_le_bytes(long));
            }
        }
        if bits & FLAG_SKIP != 0 {
            reader.read_exact(&mut word)?;
            request.skip = f32::from_le_bytes(word);
            if request.skip <= 0.0 {
                return Err(bad());
            }
        }
        if bits & FLAG_CACHE_KEY != 0 {
            let mut key = Zeroizing::new([0u8; 32]);
            reader.read_exact(&mut key[..])?;
            request.cache_key = Some(key);
        }
        if bits & FLAG_IMAGES != 0 {
            reader.read_exact(&mut word)?;
            let count = u32::from_le_bytes(word) as usize;
            if count == 0 || count > MAX_IMAGES {
                return Err(bad());
            }
            for _ in 0..count {
                reader.read_exact(&mut word)?;
                let n = u32::from_le_bytes(word) as usize;
                if n == 0 || n > MAX_IMAGE_BYTES {
                    return Err(bad());
                }
                let mut bytes = Zeroizing::new(vec![0u8; n]);
                reader.read_exact(&mut bytes)?;
                request.images.push(bytes);
            }
        }
    }
    reader.read_exact(&mut request.prompt)?;
    request.validate()?;
    Ok(Some(request))
}
pub fn write_request(writer: &mut impl Write, request: &Generate) -> io::Result<()> {
    writer.write_all(&request.header()?)?;
    for image in &request.images {
        if image.is_empty() || image.len() > MAX_IMAGE_BYTES || request.images.len() > MAX_IMAGES {
            return Err(bad());
        }
        writer.write_all(&(image.len() as u32).to_le_bytes())?;
        writer.write_all(image)?;
    }
    writer.write_all(&request.prompt)?;
    writer.flush()
}
pub fn write_response(writer: &mut impl Write, kind: u8, bytes: &[u8]) -> io::Result<()> {
    if !matches!(kind, TEXT | DONE | ERROR | CLOSED | READY | REJECTED | FREED | PARKED)
        || bytes.len() > MAX_FRAME_BYTES
    {
        return Err(bad());
    }
    writer.write_all(RESPONSE_MAGIC)?;
    writer.write_all(&[kind])?;
    writer.write_all(&(bytes.len() as u32).to_le_bytes())?;
    writer.write_all(bytes)?;
    writer.flush()
}
#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Generate {
        Generate {
            prompt: Zeroizing::new("hello 🦦\n".as_bytes().to_vec()),
            outputs: 64,
            context: DEFAULT_CONTEXT,
            seed: 123,
            temperature: 0.,
            top_p: 0.95,
            min_p: 0.,
            top_k: 20,
            continuation: false,
            images: Vec::new(),
            free: None,
            free_ram: None,
            skip: 0.0,
            cache_key: None,
        }
    }
    #[test]
    fn cache_key_round_trips() {
        let mut r = request();
        r.skip = 0.15;
        r.cache_key = Some(Zeroizing::new([7u8; 32]));
        let mut bytes = Vec::new();
        write_request(&mut bytes, &r).unwrap();
        let back = read_request(&mut bytes.as_slice()).unwrap().unwrap();
        assert_eq!(back.cache_key.as_deref(), Some(&[7u8; 32]));
        assert_eq!(back.skip, 0.15);
        assert_eq!(*back.prompt, *r.prompt);
    }
    #[test]
    fn pictures_round_trip_before_the_prompt() {
        let mut r = request();
        r.images = vec![Zeroizing::new(vec![1, 2, 3]), Zeroizing::new(vec![9; 10])];
        r.continuation = true;
        let mut bytes = Vec::new();
        write_request(&mut bytes, &r).unwrap();
        let back = read_request(&mut &bytes[..]).unwrap().unwrap();
        assert!(back.continuation);
        assert_eq!(back.images.len(), 2);
        assert_eq!(&back.images[1][..], &[9; 10][..]);
        assert_eq!(&back.prompt[..], &r.prompt[..]);
    }
    #[test]
    fn skip_round_trips_with_pictures_and_refuses_bad_values() {
        let mut r = request();
        r.skip = 0.1;
        r.images = vec![Zeroizing::new(vec![7; 5])];
        let mut bytes = Vec::new();
        write_request(&mut bytes, &r).unwrap();
        let back = read_request(&mut &bytes[..]).unwrap().unwrap();
        assert_eq!(back.skip, 0.1);
        assert_eq!(&back.images[0][..], &[7; 5][..]);
        assert_eq!(&back.prompt[..], &r.prompt[..]);
        r.skip = 1.5;
        assert!(write_request(&mut Vec::new(), &r).is_err());
        r.skip = f32::NAN;
        assert!(write_request(&mut Vec::new(), &r).is_err());
    }
    #[test]
    fn continuation_is_a_flagged_frame_and_plain_frames_stay_knt2() {
        let mut r = request();
        let mut plain = Vec::new();
        write_request(&mut plain, &r).unwrap();
        assert_eq!(&plain[..4], REQUEST_MAGIC);
        r.continuation = true;
        let mut flagged = Vec::new();
        write_request(&mut flagged, &r).unwrap();
        assert_eq!(&flagged[..4], REQUEST_MAGIC_FLAGS);
        assert_eq!(flagged.len(), plain.len() + 4);
        assert!(
            read_request(&mut flagged.as_slice())
                .unwrap()
                .unwrap()
                .continuation
        );
        assert!(
            !read_request(&mut plain.as_slice())
                .unwrap()
                .unwrap()
                .continuation
        );
        // Unknown flags are refused.
        flagged[4 + CONTROL_BYTES] = 2;
        assert!(read_request(&mut flagged.as_slice()).is_err());
    }
    #[test]
    fn framed_requests_preserve_bytes_and_boundary_eof() {
        let a = request();
        let mut bytes = Vec::new();
        write_request(&mut bytes, &a).unwrap();
        write_request(&mut bytes, &a).unwrap();
        let mut input = bytes.as_slice();
        for _ in 0..2 {
            let b = read_request(&mut input).unwrap().unwrap();
            assert_eq!(*b.prompt, *a.prompt);
            assert_eq!(b.seed, 123);
        }
        assert!(read_request(&mut input).unwrap().is_none());
        for end in 1..(4 + CONTROL_BYTES + a.prompt.len()) {
            assert!(read_request(&mut &bytes[..end]).is_err());
        }
    }
    #[test]
    fn preload_is_a_canonical_control_frame_and_bad_preload_never_passes() {
        let mut r = request();
        r.prompt.clear();
        r.outputs = 0;
        r.seed = 0;
        r.top_k = 1;
        r.top_p = 1.;
        let mut raw = Vec::new();
        write_request(&mut raw, &r).unwrap();
        assert_eq!(
            read_request(&mut raw.as_slice()).unwrap().unwrap().outputs,
            0
        );
        r.temperature = f32::NAN;
        assert!(r.controls().is_err());
    }
    #[test]
    fn invalid_controls_and_oversize_reject_before_output() {
        let mut a = request();
        a.temperature = f32::NAN;
        assert!(a.controls().is_err());
        a.temperature = 0.;
        a.top_k = 65;
        assert!(a.controls().is_err());
        let mut raw = Vec::from(*REQUEST_MAGIC);
        raw.extend_from_slice(&((MAX_PROMPT_BYTES + 1) as u32).to_le_bytes());
        raw.extend_from_slice(&[0; CONTROL_BYTES - 4]);
        assert!(read_request(&mut raw.as_slice()).is_err());
        assert!(write_response(&mut Vec::new(), 9, b"x").is_err());
    }
    #[test]
    fn context_budget_roundtrips_and_protocol_versions_do_not_mix() {
        let mut r = request();
        r.context = 4096;
        let mut bytes = Vec::new();
        write_request(&mut bytes, &r).unwrap();
        assert_eq!(
            read_request(&mut bytes.as_slice())
                .unwrap()
                .unwrap()
                .context,
            4096
        );
        bytes[..4].copy_from_slice(b"KNT1");
        assert!(read_request(&mut bytes.as_slice()).is_err());
        r.context = 511;
        assert!(r.validate().is_err());
        r.context = MAX_CONTEXT + 1;
        assert!(r.validate().is_err());
        assert!(write_response(&mut Vec::new(), REJECTED, b"native_context_exceeded").is_ok());
    }

    #[test]
    fn a_request_to_free_device_memory_round_trips() {
        let mut ask = request();
        ask.prompt = Zeroizing::new(Vec::new());
        ask.outputs = 0;
        ask.seed = 0;
        ask.temperature = 0.0;
        ask.top_p = 1.0;
        ask.min_p = 0.0;
        ask.top_k = 1;
        ask.free = Some(5 << 30);
        let mut bytes = Vec::new();
        write_request(&mut bytes, &ask).unwrap();
        let back = read_request(&mut bytes.as_slice()).unwrap().unwrap();
        assert_eq!(back.free, Some(5 << 30));
        assert!(back.prompt.is_empty());
        // Both answers are written (a worker that parked tells so).
        for kind in [FREED, PARKED] {
            let mut out = Vec::new();
            write_response(&mut out, kind, &(5u64 << 30).to_le_bytes()).unwrap();
            assert_eq!(out[4], kind);
        }
        // Never with a prompt.
        let mut bad = request();
        bad.free = Some(1);
        assert!(write_request(&mut Vec::new(), &bad).is_err());
    }
}
