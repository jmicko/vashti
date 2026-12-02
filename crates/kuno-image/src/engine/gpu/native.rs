//! Machine-code kernels through Kuno's own Mesa (Intel Xe2).
//!
//! Kuno writes some kernels directly in Xe2 machine code (`engine::xe2`). They used to run
//! through Level Zero (Intel's compute runtime, from the system). They now run through
//! Vulkan: the driver compiles a template shader (`shaders/native.comp`) whose binary
//! (`VK_EXT_shader_object`) is then rewritten with the kernel's code and program data, and
//! loaded back. The binary layout is Mesa's (`anv_shader_serialize`) and is only trusted for
//! the release Kuno bundles; the template is parsed strictly, so a different layout fails
//! to load instead of running wrongly.
//!
//! The kernels use 256 registers per thread, which Mesa itself never does on Xe2: Kuno's Mesa
//! carries a patch (`apps/kuno/driver/patches`) that turns the large register file on for
//! them, and advertises it in the driver's info string (`LARGE_GRF`). Arguments are the
//! buffers' device addresses, pushed as constants; the driver hands them to the thread in
//! its inline data (register 1), exactly as Level Zero did.

/// In the driver info string of a Mesa built with Kuno's large-register patch.
pub const LARGE_GRF: &str = "kuno-large-grf";
/// Push-constant bytes: up to four 64-bit addresses (the 32-byte inline data).
pub const PUSH_BYTES: u32 = 32;

use ash::vk;

/// The device's shader-object functions and the driver's template binary.
pub(super) struct Native {
    pub loader: ash::ext::shader_object::Device,
    pub template: Template,
}
impl Native {
    /// Compiles the template and parses its binary.
    ///
    /// # Safety
    /// `device` was created with `VK_EXT_shader_object` and buffer device addresses.
    pub unsafe fn new(instance: &ash::Instance, device: &ash::Device) -> Result<Self, &'static str> {
        let loader = ash::ext::shader_object::Device::new(instance, device);
        let ranges = push_ranges();
        let mut size =
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(16);
        let info = vk::ShaderCreateInfoEXT::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .code_type(vk::ShaderCodeTypeEXT::SPIRV)
            .code(super::shaders::NATIVE)
            .name(c"main")
            .push_constant_ranges(&ranges)
            .flags(vk::ShaderCreateFlagsEXT::REQUIRE_FULL_SUBGROUPS)
            .push_next(&mut size);
        // SAFETY: the caller's contract; the template shader is destroyed before returning.
        unsafe {
            let shader = loader
                .create_shaders(&[info], None)
                .map_err(|_| "gpu_native_template")?[0];
            let blob = loader.get_shader_binary_data(shader);
            loader.destroy_shader(shader, None);
            let template = Template::parse(&blob.map_err(|_| "gpu_native_template")?)?;
            Ok(Self { loader, template })
        }
    }
    /// A machine-code kernel's shader object.
    ///
    /// # Safety
    /// The device is alive; the caller destroys the shader.
    pub unsafe fn shader(&self, code: &[u8], threads: u32) -> Result<vk::ShaderEXT, &'static str> {
        let blob = self.template.kernel(code, threads);
        let ranges = push_ranges();
        let info = vk::ShaderCreateInfoEXT::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .code_type(vk::ShaderCodeTypeEXT::BINARY)
            .code(&blob)
            .name(c"main")
            .push_constant_ranges(&ranges);
        // SAFETY: the caller's contract.
        unsafe { self.loader.create_shaders(&[info], None) }
            .map(|s| s[0])
            .map_err(|_| "gpu_native_kernel")
    }
}
pub(super) fn push_ranges() -> [vk::PushConstantRange; 1] {
    [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(PUSH_BYTES)]
}

const HEADER: usize = 80;
const COMPUTE: u32 = 5;
/// `struct brw_cs_prog_data` (Mesa 26.3, x86_64).
const PROG_DATA: usize = 160;
mod prog {
    pub const PUSH_SIZES: usize = 4;
    pub const TOTAL_SCRATCH: usize = 20;
    pub const TOTAL_SHARED: usize = 24;
    pub const PROGRAM_SIZE: usize = 28;
    pub const CONST_DATA_SIZE: usize = 32;
    pub const CONST_DATA_OFFSET: usize = 36;
    pub const NUM_RELOCS: usize = 40;
    pub const GRF_USED: usize = 68;
    pub const LOCAL_SIZE: usize = 88;
    pub const PROG_OFFSET: usize = 100;
    pub const PROG_MASK: usize = 112;
    pub const USES_BARRIER: usize = 120;
    pub const USES_SYSTOLIC: usize = 123;
    pub const GENERATE_LOCAL_ID: usize = 124;
    pub const PUSH: usize = 136;
}
const STATS: usize = 80;
const BLAKE3: usize = 32;
const SURFACE_ENTRY: usize = 16;
const SAMPLER_ENTRY: usize = 16;
const EMBEDDED_ENTRY: usize = 56;
const INPUT_ATTACHMENTS: usize = 36;
const PUSH_RANGES: usize = 32;
/// After the inline dwords: three set masks, the dynamic descriptors, the behaviour byte.
const TAIL: usize = 3 + 32 + 1;

/// A driver-compiled template, split where a kernel's binary differs from it.
#[derive(Clone)]
pub struct Template {
    header: [u8; HEADER],
    prog: [u8; PROG_DATA],
    /// From the relocations through the push ranges.
    middle: Vec<u8>,
    tail: [u8; TAIL],
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}
impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let out = self.b.get(self.at..self.at + n).ok_or("gpu_native_layout")?;
        self.at += n;
        Ok(out)
    }
    fn align(&mut self, n: usize) {
        self.at = self.at.div_ceil(n) * n;
    }
    fn u32(&mut self) -> Result<u32, &'static str> {
        self.align(4);
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u16(&mut self) -> Result<u16, &'static str> {
        self.align(2);
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }
    fn u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.bytes(1)?[0])
    }
}

fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn set(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

impl Template {
    /// Parses the driver's binary of `shaders/native.comp`.
    pub fn parse(blob: &[u8]) -> Result<Self, &'static str> {
        let bad = "gpu_native_layout";
        if blob.len() < HEADER
            || &blob[..16] != b"MesaVkShaderBin\0"
            || u64::from_le_bytes(blob[40..48].try_into().unwrap()) != blob.len() as u64
            || hash(blob) != blob[48..80]
        {
            return Err(bad);
        }
        let mut r = Reader { b: blob, at: HEADER };
        if r.u32()? != COMPUTE {
            return Err(bad);
        }
        let code = r.u32()? as usize;
        if !code.is_multiple_of(4) {
            return Err(bad);
        }
        r.bytes(code)?;
        let prog: [u8; PROG_DATA] = r.bytes(PROG_DATA)?.try_into().unwrap();
        // One SIMD16 program at offset 0, nothing pushed, no relocations or constants, and
        // the code size the driver uploads matches.
        if word(&prog, prog::PROGRAM_SIZE) as usize != code
            || word(&prog, prog::NUM_RELOCS) != 0
            || word(&prog, prog::CONST_DATA_SIZE) != 0
            || word(&prog, prog::PROG_MASK) != 2
            || word(&prog, prog::PROG_OFFSET + 4) != 0
            || word(&prog, prog::LOCAL_SIZE) != 16
            || prog[prog::PUSH_SIZES..prog::PUSH_SIZES + 8].iter().any(|&b| b != 0)
            || prog[prog::PUSH..PROG_DATA].iter().any(|&b| b != 0)
        {
            return Err(bad);
        }
        let middle_start = r.at;
        let stats = r.u32()? as usize;
        r.bytes(stats * STATS)?;
        if r.u32()? != 0 {
            return Err(bad); // transform feedback
        }
        r.u32()?; // instance multiplier
        r.u32()?;
        r.u32()?;
        r.u8()?; // push descriptors
        r.bytes(3 * BLAKE3)?;
        r.u16()?;
        r.u16()?;
        let surfaces = r.u8()? as usize;
        let samplers = r.u8()? as usize;
        let embedded = r.u16()? as usize;
        r.bytes(surfaces * SURFACE_ENTRY + samplers * SAMPLER_ENTRY + embedded * EMBEDDED_ENTRY)?;
        r.bytes(INPUT_ATTACHMENTS + PUSH_RANGES)?;
        let middle_end = r.at;
        // The template's six push dwords travel inline.
        let inline = r.u8()? as usize;
        if r.bytes(inline)? != [0, 1, 2, 3, 4, 5] {
            return Err(bad);
        }
        let tail: [u8; TAIL] = r.bytes(TAIL)?.try_into().unwrap();
        if r.at != blob.len() {
            return Err(bad);
        }
        Ok(Self {
            header: blob[..HEADER].try_into().unwrap(),
            prog,
            middle: blob[middle_start..middle_end].to_vec(),
            tail,
        })
    }

    /// The binary of machine-code kernel `code`, run by `threads` 16-lane threads per group
    /// with the large register file. Its arguments are all eight push dwords, inline.
    pub fn kernel(&self, code: &[u8], threads: u32) -> Vec<u8> {
        // The hardware prefetches past the last instruction: pad with a spare line.
        let mut code = code.to_vec();
        code.resize(code.len().div_ceil(64) * 64 + 64, 0);
        let mut prog = self.prog;
        set(&mut prog, prog::PROGRAM_SIZE, code.len() as u32);
        set(&mut prog, prog::GRF_USED, 256);
        set(&mut prog, prog::TOTAL_SCRATCH, 0);
        set(&mut prog, prog::TOTAL_SHARED, 0);
        set(&mut prog, prog::CONST_DATA_OFFSET, 0);
        set(&mut prog, prog::LOCAL_SIZE, 16 * threads);
        set(&mut prog, prog::LOCAL_SIZE + 4, 1);
        set(&mut prog, prog::LOCAL_SIZE + 8, 1);
        prog[prog::USES_BARRIER] = 0;
        prog[prog::USES_SYSTOLIC] = 1;
        prog[prog::GENERATE_LOCAL_ID] = 0;
        let mut out = self.header.to_vec();
        out.extend(COMPUTE.to_le_bytes());
        out.extend((code.len() as u32).to_le_bytes());
        out.extend(&code);
        out.extend(prog);
        out.extend(&self.middle);
        out.push(8);
        out.extend(0..8u8);
        out.extend(self.tail);
        let size = out.len() as u64;
        out[40..48].copy_from_slice(&size.to_le_bytes());
        out[48..80].fill(0);
        let digest = hash(&out);
        out[48..80].copy_from_slice(&digest);
        out
    }
}

/// BLAKE3 of a shader binary, its digest field read as zeros (Mesa's `vk_shader` check).
fn hash(blob: &[u8]) -> [u8; 32] {
    let mut zeroed = blob.to_vec();
    if zeroed.len() >= HEADER {
        zeroed[48..80].fill(0);
    }
    blake3(&zeroed)
}

const IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];
const PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const CHUNK_START: u32 = 1;
const CHUNK_END: u32 = 2;
const PARENT: u32 = 4;
const ROOT: u32 = 8;

fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(x);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(y);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

fn compress(cv: &[u32; 8], block: &[u32; 16], counter: u64, len: u32, flags: u32) -> [u32; 16] {
    let mut s = [
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7], IV[0], IV[1], IV[2], IV[3],
        counter as u32, (counter >> 32) as u32, len, flags,
    ];
    let mut m = *block;
    for round in 0..7 {
        g(&mut s, 0, 4, 8, 12, m[0], m[1]);
        g(&mut s, 1, 5, 9, 13, m[2], m[3]);
        g(&mut s, 2, 6, 10, 14, m[4], m[5]);
        g(&mut s, 3, 7, 11, 15, m[6], m[7]);
        g(&mut s, 0, 5, 10, 15, m[8], m[9]);
        g(&mut s, 1, 6, 11, 12, m[10], m[11]);
        g(&mut s, 2, 7, 8, 13, m[12], m[13]);
        g(&mut s, 3, 4, 9, 14, m[14], m[15]);
        if round < 6 {
            m = PERMUTATION.map(|i| m[i]);
        }
    }
    for i in 0..8 {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    s
}

fn words(bytes: &[u8]) -> [u32; 16] {
    let mut block = [0u8; 64];
    block[..bytes.len()].copy_from_slice(bytes);
    std::array::from_fn(|i| u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().unwrap()))
}
fn first8(s: [u32; 16]) -> [u32; 8] {
    s[..8].try_into().unwrap()
}

/// The last compression of a chunk or parent, left open for the root flag.
struct Output {
    cv: [u32; 8],
    block: [u32; 16],
    counter: u64,
    len: u32,
    flags: u32,
}
impl Output {
    fn chaining(&self) -> [u32; 8] {
        first8(compress(&self.cv, &self.block, self.counter, self.len, self.flags))
    }
}

fn chunk(bytes: &[u8], counter: u64) -> Output {
    let blocks: Vec<&[u8]> = if bytes.is_empty() {
        vec![&[]]
    } else {
        bytes.chunks(64).collect()
    };
    let mut cv = IV;
    let last = blocks.len() - 1;
    for (i, block) in blocks.iter().enumerate() {
        let flags = if i == 0 { CHUNK_START } else { 0 };
        if i == last {
            return Output {
                cv,
                block: words(block),
                counter,
                len: block.len() as u32,
                flags: flags | CHUNK_END,
            };
        }
        cv = first8(compress(&cv, &words(block), counter, 64, flags));
    }
    unreachable!()
}

fn parent(left: [u32; 8], right: [u32; 8]) -> Output {
    let mut block = [0u32; 16];
    block[..8].copy_from_slice(&left);
    block[8..].copy_from_slice(&right);
    Output { cv: IV, block, counter: 0, len: 64, flags: PARENT }
}

/// BLAKE3 (default hash, 32 bytes).
pub fn blake3(input: &[u8]) -> [u8; 32] {
    let chunks: Vec<&[u8]> = if input.is_empty() {
        vec![&[]]
    } else {
        input.chunks(1024).collect()
    };
    let mut stack: Vec<[u32; 8]> = Vec::new();
    let last = chunks.len() - 1;
    for (i, bytes) in chunks[..last].iter().enumerate() {
        let mut cv = chunk(bytes, i as u64).chaining();
        let mut total = i as u64 + 1;
        while total & 1 == 0 {
            cv = parent(stack.pop().unwrap(), cv).chaining();
            total >>= 1;
        }
        stack.push(cv);
    }
    let mut output = chunk(chunks[last], last as u64);
    while let Some(left) = stack.pop() {
        output = parent(left, output.chaining());
    }
    let s = compress(&output.cv, &output.block, output.counter, output.len, output.flags | ROOT);
    let mut out = [0u8; 32];
    for (i, w) in s[..8].iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }
    #[test]
    fn blake3_matches_the_reference_vectors() {
        // From the BLAKE3 test vectors: input byte i is i % 251.
        let input = |n: usize| (0..n).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        assert_eq!(
            hex(&super::blake3(&[])),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            hex(&super::blake3(&input(1))),
            "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"
        );
        assert_eq!(
            hex(&super::blake3(&input(1025))),
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
        );
        assert_eq!(
            hex(&super::blake3(&input(3073))),
            "7124b49501012f81cc7f11ca069ec9226cecb8a2c850cfe644e327d22d3e1cd3"
        );
    }
}
