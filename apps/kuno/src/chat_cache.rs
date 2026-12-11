//! Chats kept on disk, encrypted: the language workers' stashed chat states (`llm.rs`), so a
//! chat continued after its model was unloaded (or after more chats than host memory keeps)
//! starts where it was instead of being read again.
//!
//! The key is made by the gateway when it starts, from the kernel's random source, and is
//! never written anywhere: it lives in the gateway's memory (and in the workers' it is sent
//! to with each request), which never swaps (the service runs without swap). Files under an
//! earlier key cannot be read and are deleted: every start of the gateway, and every time
//! the system is about to write its memory to disk (`kuno-sleep.service`, which the
//! hibernate, hybrid-sleep and suspend-then-hibernate targets pull in, signals the gateway
//! first; plain suspend keeps memory powered and writes nothing), the key is dropped (a new one is made only once
//! the system is back: none is in memory while it sleeps, or in a hibernation image),
//! the workers drop theirs (SIGUSR2), and the files go. The workers also clear every chat
//! they hold in memory (host and device: device memory is copied to host memory before
//! sleep, and host memory into any hibernation image), and `kuno-sleep.service` holds the
//! system back until they have (or a few seconds passed: a worker in the middle of a reply
//! clears after it). Files name nothing: a random name,
//! then, sealed (XChaCha20-Poly1305), the chat's tokens, and its state in sealed chunks.
//!
//! Disk use is bounded per model, and a file is written only when the disk keeps a floor of
//! free space after it (the least recently used chats are deleted first to make room).
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use chacha20poly1305::aead::{Aead, AeadInPlace, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use zeroize::Zeroizing;

/// The environment variable naming a language worker's cache directory.
pub const ENV: &str = "KUNO_CHAT_CACHE";
const MAGIC: &[u8; 4] = b"KCC1";
/// State bytes per sealed chunk (chunks open in parallel).
const CHUNK: usize = 8 << 20;
/// Disk a model's chats take at most.
pub const DISK_MAX: u64 = 16 << 30;
/// Free space a write must leave: this much, and at least this share of the filesystem.
pub const FREE_MIN: u64 = 10 << 30;
pub const FREE_SHARE: u64 = 20; // (1/20: 5 %)
/// A worker's file saying it cleared its chats for sleep (then its process id).
const CLEARED: &str = ".cleared-";
/// The gateway's, in the cache's root: every worker cleared (or the wait for them over);
/// `kuno-sleep.service` waits for it before the system sleeps.
pub const READY: &str = ".ready-for-sleep";
/// How long the gateway waits for workers (one in the middle of a reply clears after it).
const CLEAR_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// Random bytes from the kernel.
pub fn random(out: &mut [u8]) -> Result<(), &'static str> {
    let mut at = 0;
    while at < out.len() {
        // SAFETY: the pointer and length are the slice's remainder.
        let n = unsafe { libc::getrandom(out[at..].as_mut_ptr().cast(), out.len() - at, 0) };
        if n < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err("chat_cache_random_failed");
        }
        at += n as usize;
    }
    Ok(())
}

// ---- The gateway's side: the key, the directories, sleep. ----

static ROOT: OnceLock<PathBuf> = OnceLock::new();
static KEY: Mutex<Option<Zeroizing<[u8; 32]>>> = Mutex::new(None);
static WORKERS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// At the gateway's start: every file an earlier key sealed deleted, a new key made, and
/// the watch for sleep started (before sleep the key is dropped, a new one made after).
pub fn init(state_dir: &Path) {
    let root = state_dir.join("chat-cache");
    let _ = fs::remove_dir_all(&root);
    if create_private(&root).is_err() {
        eprintln!("kuno: chat cache unavailable (directory)");
        return;
    }
    if rotate().is_err() {
        eprintln!("kuno: chat cache unavailable (random source)");
        return;
    }
    let _ = ROOT.set(root);
    // Before hibernation `kuno-sleep.service` sends SIGUSR2; once
    // the system is back (it stops) SIGUSR1.
    use tokio::signal::unix::{SignalKind, signal};
    match (signal(SignalKind::user_defined2()), signal(SignalKind::user_defined1())) {
        (Ok(mut sleeping), Ok(mut back)) => {
            tokio::spawn(async move {
                loop {
                    tokio::select! {
                        Some(()) = sleeping.recv() => {
                            if let Some(root) = ROOT.get() {
                                let _ = fs::remove_file(root.join(READY));
                            }
                            let workers = forget();
                            let all = wait_cleared(&workers).await;
                            trim();
                            if let Some(root) = ROOT.get() {
                                let _ = fs::File::create(root.join(READY));
                            }
                            if all {
                                eprintln!("kuno: chats cleared before sleep (key, files, workers' memory)");
                            } else {
                                eprintln!("kuno: chats cleared before sleep (key, files; a worker busy with a reply clears after it)");
                            }
                        }
                        Some(()) = back.recv() => {
                            if let Some(root) = ROOT.get() {
                                let _ = fs::remove_file(root.join(READY));
                            }
                            let fresh = KEY.lock().map(|k| k.is_none()).unwrap_or(false);
                            if fresh && rotate().is_ok() {
                                eprintln!("kuno: chat cache key made after sleep");
                            }
                        }
                        else => break,
                    }
                }
            });
        }
        _ => eprintln!("kuno: chat cache: no sleep notice (files are cleared when Kuno starts)"),
    }
}

fn create_private(dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)
}

/// A new key (the old one cleared).
fn rotate() -> Result<(), &'static str> {
    let mut key = Zeroizing::new([0u8; 32]);
    random(&mut key[..])?;
    let mut held = KEY.lock().map_err(|_| "chat_cache_key_unavailable")?;
    *held = Some(key);
    if let Some(k) = held.as_ref() {
        // (Kept out of swap even where the service's no-swap limit is lifted.)
        // SAFETY: the key's own bytes, which outlive the call.
        unsafe { libc::mlock(k.as_ptr().cast(), k.len()) };
    }
    Ok(())
}

/// The key for a request to a language worker (none: no disk cache).
pub fn key() -> Option<Zeroizing<[u8; 32]>> {
    ROOT.get()?;
    KEY.lock().ok()?.as_ref().map(|k| Zeroizing::new(**k))
}

/// The cache directory of the language worker for `source` (its model's path), made if new.
pub fn dir_for(source: &std::ffi::OsStr) -> Option<PathBuf> {
    use sha2::{Digest, Sha256};
    let root = ROOT.get()?;
    let digest = Sha256::digest(source.as_encoded_bytes());
    let name: String = digest[..8].iter().map(|b| format!("{b:02x}")).collect();
    let dir = root.join(name);
    create_private(&dir).ok()?;
    Some(dir)
}

/// A started language worker, told to drop its key when the system sleeps.
pub fn register(pid: u32) {
    if let Ok(mut w) = WORKERS.lock() {
        let me = std::process::id();
        w.retain(|&p| parent_of(p) == Some(me));
        w.push(pid);
    }
}

fn parent_of(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // (After the command name's closing parenthesis: state, then the parent's pid.)
    stat.rsplit_once(')')?.1.split_whitespace().nth(1)?.parse().ok()
}

/// Before sleep: the key dropped, every file deleted, and the workers told (they drop
/// theirs and clear every chat they hold): the workers told.
fn forget() -> Vec<u32> {
    // (No key until the system is back: one made now would be in a hibernation image.)
    if let Ok(mut held) = KEY.lock() {
        *held = None;
    }
    if let Some(root) = ROOT.get() {
        // (The directories stay: the workers may write only in theirs as it is.)
        for dir in fs::read_dir(root).into_iter().flatten().flatten() {
            for file in fs::read_dir(dir.path()).into_iter().flatten().flatten() {
                let _ = fs::remove_file(file.path());
            }
        }
    }
    let mut told = Vec::new();
    if let Ok(w) = WORKERS.lock() {
        let me = std::process::id();
        for &pid in w.iter().filter(|&&p| parent_of(p) == Some(me)) {
            // SAFETY: a signal to our own child (its handler only stores to atomics).
            if unsafe { libc::kill(pid as i32, libc::SIGUSR2) } == 0 {
                told.push(pid);
            }
        }
    }
    told
}

/// Waits (up to `CLEAR_WAIT`) for every worker told to say it cleared its chats: whether all did.
async fn wait_cleared(workers: &[u32]) -> bool {
    let Some(root) = ROOT.get() else { return true };
    let started = std::time::Instant::now();
    loop {
        let mut said = Vec::new();
        for dir in fs::read_dir(root).into_iter().flatten().flatten() {
            for file in fs::read_dir(dir.path()).into_iter().flatten().flatten() {
                if let Some(pid) = file.file_name().to_str().and_then(|n| n.strip_prefix(CLEARED)).and_then(|p| p.parse::<u32>().ok()) {
                    said.push(pid);
                }
            }
        }
        // (A worker that exited meanwhile holds nothing.)
        let me = std::process::id();
        if workers.iter().all(|p| said.contains(p) || parent_of(*p) != Some(me)) {
            return true;
        }
        if started.elapsed() >= CLEAR_WAIT {
            return false;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

// ---- The worker's side: files. ----

/// The worker's key, in words the SIGUSR2 handler (the system is about to sleep) clears
/// itself: none left in memory while the system sleeps, even in an idle worker.
static WKEY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static HAS_KEY: AtomicBool = AtomicBool::new(false);
/// Bumped by every key change (and drop): a write begun under an earlier key is deleted.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Bumped by every sleep notice (the worker then clears every chat it holds).
static SLEEPS: AtomicU64 = AtomicU64::new(0);

extern "C" fn on_sleep(_: libc::c_int) {
    on_forget(0);
    SLEEPS.fetch_add(1, Ordering::SeqCst);
}

extern "C" fn on_forget(_: libc::c_int) {
    HAS_KEY.store(false, Ordering::SeqCst);
    for w in &WKEY {
        w.store(0, Ordering::SeqCst);
    }
    GENERATION.fetch_add(1, Ordering::SeqCst);
}

/// In a language worker: the sleep notice (SIGUSR2) drops its key at once and counts.
pub fn watch_sleep() {
    // SAFETY: the handler only stores to atomics.
    unsafe {
        libc::signal(libc::SIGUSR2, on_sleep as extern "C" fn(libc::c_int) as libc::sighandler_t);
    }
}

/// Sleep notices so far (a change: clear every chat held).
pub fn sleeps() -> u64 {
    SLEEPS.load(Ordering::SeqCst)
}

/// A worker's word that it holds no chat any more (a file the gateway waits for before
/// the system sleeps).
pub fn cleared() {
    if let Some(dir) = std::env::var_os(ENV).map(PathBuf::from).filter(|d| d.is_absolute()) {
        let _ = fs::File::create(dir.join(format!("{CLEARED}{}", std::process::id())));
    }
}

/// Unused heap memory given back to the system (freed buffers that held chats are then not
/// in this process's memory, nor in a hibernation image).
pub fn trim() {
    #[cfg(target_env = "gnu")]
    // SAFETY: plain allocator call.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// The worker's key, if it has one.
fn worker_key() -> Option<Zeroizing<[u8; 32]>> {
    if !HAS_KEY.load(Ordering::SeqCst) {
        return None;
    }
    let mut k = Zeroizing::new([0u8; 32]);
    for (i, w) in WKEY.iter().enumerate() {
        k[i * 8..i * 8 + 8].copy_from_slice(&w.load(Ordering::SeqCst).to_le_bytes());
    }
    HAS_KEY.load(Ordering::SeqCst).then_some(k)
}

fn set_worker_key(key: &[u8; 32]) {
    let before = GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
    for (i, w) in WKEY.iter().enumerate() {
        w.store(u64::from_le_bytes(key[i * 8..i * 8 + 8].try_into().unwrap()), Ordering::SeqCst);
    }
    HAS_KEY.store(true, Ordering::SeqCst);
    // (Dropped for sleep meanwhile: dropped.)
    if GENERATION.load(Ordering::SeqCst) != before {
        on_forget(0);
    }
}

/// A chat on disk (what its file's sealed head says).
pub struct Entry {
    pub name: String,
    pub keys: Zeroizing<Vec<u64>>,
    pub tokens: Zeroizing<Vec<u32>>,
    pub skip: u32,
    pub len: u64,
    /// The file's bytes.
    size: u64,
    /// Last use (seconds; the file's modification time).
    used: u64,
}

struct Shared {
    entries: Mutex<Vec<Entry>>,
}

/// A worker's cache directory: the chats in it under the current key, and a writer thread.
pub struct Disk {
    dir: PathBuf,
    fingerprint: u64,
    /// The key generation its entries are for.
    known: u64,
    shared: Arc<Shared>,
    writer: std::sync::mpsc::Sender<Sealing>,
    thread: std::thread::JoinHandle<()>,
}

/// A chat to write: its position keys, tokens, skip and state.
pub struct Job {
    pub keys: Zeroizing<Vec<u64>>,
    pub tokens: Zeroizing<Vec<u32>>,
    pub skip: u32,
    pub state: Arc<kuno_llm::model::State>,
}

struct Sealing {
    job: Job,
    key: Zeroizing<[u8; 32]>,
    generation: u64,
}

impl Disk {
    /// The worker's directory (from `ENV`, if the gateway gave one), for the model whose
    /// files have `fingerprint`. Installs the sleep notice's handler (`watch_sleep`).
    pub fn open(fingerprint: u64) -> Option<Self> {
        let dir = PathBuf::from(std::env::var_os(ENV)?);
        if !dir.is_absolute() || !dir.is_dir() {
            return None;
        }
        watch_sleep();
        let shared = Arc::new(Shared { entries: Mutex::new(Vec::new()) });
        let (writer, jobs) = std::sync::mpsc::channel::<Sealing>();
        let (d, sh) = (dir.clone(), shared.clone());
        let thread = std::thread::Builder::new()
            .name("chat-cache".into())
            .spawn(move || {
                // (Below the engine's threads: sealing runs beside decoding.)
                // SAFETY: this thread's own priority.
                unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 10) };
                for s in jobs {
                    write(&d, fingerprint, &sh, s);
                }
            })
            .ok()?;
        Some(Self { dir, fingerprint, known: GENERATION.load(Ordering::SeqCst), shared, writer, thread })
    }

    /// Before sleep: every chat it knows forgotten, every file here deleted (a write under
    /// way stops: its key is gone).
    pub fn forget_all(&mut self) {
        self.known = GENERATION.load(Ordering::SeqCst);
        let Ok(mut e) = self.shared.entries.lock() else { return };
        e.clear();
        for file in fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            if !file.file_name().to_string_lossy().starts_with(CLEARED) {
                let _ = fs::remove_file(file.path());
            }
        }
    }

    /// Waits for the writes asked for so far (the worker is exiting).
    pub fn finish(self) {
        drop(self.writer);
        let _ = self.thread.join();
    }

    /// Whether there is no key (dropped for sleep: then nothing is read or written until a
    /// request brings the new one). Entries under another key are forgotten.
    fn forgotten(&mut self) -> bool {
        let g = GENERATION.load(Ordering::SeqCst);
        if g != self.known {
            self.known = g;
            if let Ok(mut e) = self.shared.entries.lock() {
                e.clear();
            }
        }
        !HAS_KEY.load(Ordering::SeqCst)
    }

    /// The key a request brought: a new one makes every file here unreadable (deleted), the
    /// first one finds the chats the files under it hold.
    pub fn set_key(&mut self, key: &[u8; 32]) {
        if worker_key().is_some_and(|k| *k == *key) {
            self.forgotten();
            return;
        }
        set_worker_key(key);
        if self.forgotten() {
            return;
        }
        let mut found = Vec::new();
        for file in fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            let path = file.path();
            match open_head(&path, key, self.fingerprint) {
                Some(e) => found.push(e),
                None => {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        if let Ok(mut e) = self.shared.entries.lock() {
            *e = found;
        }
    }

    /// Writes a chat (in the background; skipped when the disk has no room for it).
    pub fn keep(&mut self, job: Job) {
        if self.forgotten() {
            return;
        }
        let generation = GENERATION.load(Ordering::SeqCst);
        let Some(key) = worker_key() else { return };
        let _ = self.writer.send(Sealing { job, key, generation });
    }

    /// The longest chat on disk that `keys` extend (computed with `skip`): its name and length.
    pub fn best(&mut self, keys: &[u64], skip: u32) -> Option<(String, usize)> {
        if self.forgotten() {
            return None;
        }
        let e = self.shared.entries.lock().ok()?;
        e.iter().filter(|e| e.skip == skip && e.keys.len() < keys.len() && keys.starts_with(&e.keys)).max_by_key(|e| e.keys.len()).map(|e| (e.name.clone(), e.keys.len()))
    }

    /// Reads chat `name` into host memory the device copies from: its position keys, tokens
    /// and state (none: it is unreadable, and deleted).
    pub fn read(&mut self, name: &str, gpu: &kuno_image::engine::gpu::Gpu) -> Option<(Zeroizing<Vec<u64>>, Zeroizing<Vec<u32>>, kuno_llm::model::State)> {
        if self.forgotten() {
            return None;
        }
        let key = worker_key()?;
        let path = self.dir.join(name);
        let got = read_whole(&path, &key, self.fingerprint, gpu);
        let mut e = self.shared.entries.lock().ok()?;
        match got {
            Some((keys, tokens, state)) => {
                let now = now();
                if let Some(x) = e.iter_mut().find(|x| x.name == name) {
                    x.used = now;
                }
                let _ = fs::File::options().write(true).open(&path).and_then(|f| f.set_modified(std::time::SystemTime::now()));
                Some((keys, tokens, state))
            }
            None => {
                e.retain(|x| x.name != name);
                let _ = fs::remove_file(&path);
                None
            }
        }
    }
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn cipher(key: &[u8; 32]) -> XChaCha20Poly1305 {
    XChaCha20Poly1305::new(key.into())
}

/// A chunk's associated data: which file head (its nonce), which chunk of how many, of what length.
fn chunk_aad(head_nonce: &[u8; 24], i: u64, count: u64, len: u64) -> [u8; 56] {
    let mut a = [0u8; 56];
    a[..8].copy_from_slice(b"KCC1data");
    a[8..32].copy_from_slice(head_nonce);
    a[32..40].copy_from_slice(&i.to_le_bytes());
    a[40..48].copy_from_slice(&count.to_le_bytes());
    a[48..56].copy_from_slice(&len.to_le_bytes());
    a
}

fn chunk_nonce(prefix: &[u8; 16], i: u64) -> XNonce {
    let mut n = [0u8; 24];
    n[..16].copy_from_slice(prefix);
    n[16..].copy_from_slice(&i.to_le_bytes());
    n.into()
}

/// File: MAGIC, head nonce (24), sealed head's length (u32), sealed head; then chunk nonce
/// prefix (16), chunk count (u64), each chunk's tag (16 each), the sealed state (its length).
/// Head: fingerprint u64, skip u32, state length u64, key count u32, keys u64 each, token
/// count u32, tokens u32 each.
fn write(dir: &Path, fingerprint: u64, shared: &Shared, s: Sealing) {
    let Sealing { job, key, generation } = s;
    let len = job.state.len();
    let count = (len as usize).div_ceil(CHUNK) as u64;
    let mut head = Zeroizing::new(Vec::with_capacity(32 + job.keys.len() * 8 + job.tokens.len() * 4));
    head.extend_from_slice(&fingerprint.to_le_bytes());
    head.extend_from_slice(&job.skip.to_le_bytes());
    head.extend_from_slice(&len.to_le_bytes());
    head.extend_from_slice(&(job.keys.len() as u32).to_le_bytes());
    job.keys.iter().for_each(|k| head.extend_from_slice(&k.to_le_bytes()));
    head.extend_from_slice(&(job.tokens.len() as u32).to_le_bytes());
    job.tokens.iter().for_each(|t| head.extend_from_slice(&t.to_le_bytes()));
    let mut head_nonce = [0u8; 24];
    let mut prefix = [0u8; 16];
    let mut id = [0u8; 16];
    if random(&mut head_nonce).is_err() || random(&mut prefix).is_err() || random(&mut id).is_err() {
        return;
    }
    let c = cipher(&key);
    let Ok(sealed_head) = c.encrypt(&head_nonce.into(), Payload { msg: &head, aad: MAGIC }) else { return };
    let size = 4 + 24 + 4 + sealed_head.len() as u64 + 16 + 8 + 16 * count + len;
    // Room: under the model's cap, and the disk's floor of free space kept after it.
    if !make_room(dir, shared, size) {
        return;
    }
    let name: String = id.iter().map(|b| format!("{b:02x}")).collect();
    let tmp = dir.join(format!(".{name}.tmp"));
    let done = (|| -> std::io::Result<()> {
        let mut f = fs::File::options().write(true).create_new(true).open(&tmp)?;
        f.write_all(MAGIC)?;
        f.write_all(&head_nonce)?;
        f.write_all(&(sealed_head.len() as u32).to_le_bytes())?;
        f.write_all(&sealed_head)?;
        f.write_all(&prefix)?;
        f.write_all(&count.to_le_bytes())?;
        let tags_at = f.stream_position()?;
        f.write_all(&vec![0u8; 16 * count as usize])?;
        let mut tags = Vec::with_capacity(16 * count as usize);
        let mut buf = Zeroizing::new(vec![0u8; CHUNK]);
        for (i, chunk) in job.state.bytes().chunks(CHUNK).enumerate() {
            // (The key dropped for sleep: stop now, not after the whole state.)
            if GENERATION.load(Ordering::SeqCst) != generation {
                return Err(std::io::Error::other("dropped"));
            }
            let b = &mut buf[..chunk.len()];
            b.copy_from_slice(chunk);
            let aad = chunk_aad(&head_nonce, i as u64, count, len);
            let tag = c.encrypt_in_place_detached(&chunk_nonce(&prefix, i as u64), &aad, b).map_err(|_| std::io::Error::other("seal"))?;
            tags.extend_from_slice(&tag);
            f.write_all(b)?;
        }
        f.seek(SeekFrom::Start(tags_at))?;
        f.write_all(&tags)?;
        f.sync_all()
    })();
    // (A key changed meanwhile: the file is under the old one.)
    drop(c);
    drop(key);
    // (Checked and renamed under the lock `forget_all` takes: a file is either deleted by it
    // or never named.)
    let Ok(mut e) = shared.entries.lock() else {
        let _ = fs::remove_file(&tmp);
        return;
    };
    if done.is_err() || GENERATION.load(Ordering::SeqCst) != generation || fs::rename(&tmp, dir.join(&name)).is_err() {
        let _ = fs::remove_file(&tmp);
        return;
    }
    // (Those it extends say nothing more.)
    let gone: Vec<String> = e.iter().filter(|x| x.skip == job.skip && job.keys.starts_with(&x.keys)).map(|x| x.name.clone()).collect();
    for n in &gone {
        let _ = fs::remove_file(dir.join(n));
    }
    e.retain(|x| !gone.contains(&x.name));
    e.push(Entry { name, keys: job.keys, tokens: job.tokens, skip: job.skip, len, size, used: now() });
}

/// Deletes the least recently used chats until `size` more bytes fit under the model's cap
/// and leave the disk's floor of free space: whether they do.
fn make_room(dir: &Path, shared: &Shared, size: u64) -> bool {
    let Ok(mut e) = shared.entries.lock() else { return false };
    loop {
        let held: u64 = e.iter().map(|x| x.size).sum();
        let free = free_space(dir);
        let fits = held + size <= DISK_MAX && free.is_some_and(|(avail, total)| avail.saturating_sub(size) >= FREE_MIN.max(total / FREE_SHARE));
        if fits {
            return true;
        }
        let Some(i) = (0..e.len()).min_by_key(|&i| e[i].used) else { return false };
        let x = e.swap_remove(i);
        let _ = fs::remove_file(dir.join(&x.name));
    }
}

/// The bytes free to this user on `dir`'s filesystem, and its size.
fn free_space(dir: &Path) -> Option<(u64, u64)> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: a zeroed statvfs is valid; the path is a C string.
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(path.as_ptr(), &mut st) } != 0 {
        return None;
    }
    Some((st.f_bavail as u64 * st.f_frsize as u64, st.f_blocks as u64 * st.f_frsize as u64))
}

/// A file's head: the chat it holds, if the key opens it and it is this model's.
fn open_head(path: &Path, key: &[u8; 32], fingerprint: u64) -> Option<Entry> {
    let name = path.file_name()?.to_str()?.to_owned();
    if name.starts_with('.') {
        return None;
    }
    let mut f = fs::File::open(path).ok()?;
    let meta = f.metadata().ok()?;
    let (head, _, _) = read_head(&mut f, key)?;
    let (fp, skip, len, keys, tokens) = parse_head(&head)?;
    if fp != fingerprint {
        return None;
    }
    let used = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
    Some(Entry { name, keys, tokens, skip, len, size: meta.len(), used })
}

/// The opened head and its nonce; the file then at the chunk part.
fn read_head(f: &mut fs::File, key: &[u8; 32]) -> Option<(Zeroizing<Vec<u8>>, [u8; 24], ())> {
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).ok()?;
    if &magic != MAGIC {
        return None;
    }
    let mut nonce = [0u8; 24];
    f.read_exact(&mut nonce).ok()?;
    let mut n = [0u8; 4];
    f.read_exact(&mut n).ok()?;
    let n = u32::from_le_bytes(n) as usize;
    if n > 64 << 20 {
        return None;
    }
    let mut sealed = vec![0u8; n];
    f.read_exact(&mut sealed).ok()?;
    let head = cipher(key).decrypt(&nonce.into(), Payload { msg: &sealed, aad: MAGIC }).ok()?;
    Some((Zeroizing::new(head), nonce, ()))
}

#[allow(clippy::type_complexity)]
fn parse_head(h: &[u8]) -> Option<(u64, u32, u64, Zeroizing<Vec<u64>>, Zeroizing<Vec<u32>>)> {
    let mut at = 0;
    let mut take = |n: usize| -> Option<&[u8]> {
        let s = h.get(at..at + n)?;
        at += n;
        Some(s)
    };
    let fp = u64::from_le_bytes(take(8)?.try_into().ok()?);
    let skip = u32::from_le_bytes(take(4)?.try_into().ok()?);
    let len = u64::from_le_bytes(take(8)?.try_into().ok()?);
    let nk = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
    let keys = Zeroizing::new(take(nk * 8)?.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect());
    let nt = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
    let tokens = Zeroizing::new(take(nt * 4)?.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect());
    Some((fp, skip, len, keys, tokens))
}

#[allow(clippy::type_complexity)]
fn read_whole(path: &Path, key: &[u8; 32], fingerprint: u64, gpu: &kuno_image::engine::gpu::Gpu) -> Option<(Zeroizing<Vec<u64>>, Zeroizing<Vec<u32>>, kuno_llm::model::State)> {
    use rayon::prelude::*;
    let mut f = fs::File::open(path).ok()?;
    let (head, head_nonce, _) = read_head(&mut f, key)?;
    let (fp, _, len, keys, tokens) = parse_head(&head)?;
    if fp != fingerprint {
        return None;
    }
    let mut prefix = [0u8; 16];
    f.read_exact(&mut prefix).ok()?;
    let mut c = [0u8; 8];
    f.read_exact(&mut c).ok()?;
    let count = u64::from_le_bytes(c);
    if count != (len as usize).div_ceil(CHUNK) as u64 {
        return None;
    }
    let mut tags = vec![0u8; 16 * count as usize];
    f.read_exact(&mut tags).ok()?;
    kuno_image::host_memory::take(len).ok()?;
    let mut state = kuno_llm::model::State::empty(gpu, len).ok()?;
    let bytes = state.bytes_mut();
    f.read_exact(bytes).ok()?;
    let cipher = cipher(key);
    let ok = bytes.par_chunks_mut(CHUNK).enumerate().all(|(i, b)| {
        let aad = chunk_aad(&head_nonce, i as u64, count, len);
        cipher.decrypt_in_place_detached(&chunk_nonce(&prefix, i as u64), &aad, b, tags[i * 16..i * 16 + 16].into()).is_ok()
    });
    ok.then_some((keys, tokens, state))
}
