//! How much host memory a load may take, the same answer for the engines and the gateway on
//! any machine: what the kernel reports available, less a reserve for the rest of the system
//! that scales with its size, and within every memory limit of this process's cgroups.
//!
//! Memory a GPU driver pins in host RAM cannot be reclaimed or swapped: a host that runs
//! short thrashes to a standstill instead of killing a process (and a cgroup limit may not
//! see that memory). So loads check before they allocate, again as they go, and stop when the
//! kernel reports processes stalled on memory.

const GIB: u64 = 1 << 30;

/// Room kept for the rest of the system: a tenth of its memory, 4 to 12 GiB.
pub fn reserve(total: u64) -> u64 {
    (total / 10).clamp(4 * GIB, 12 * GIB)
}

/// Processes stalled on memory beyond this share of the last 10 s (all at once: `full`)
/// means the host is thrashing.
const STALL_PERCENT: f64 = 10.0;

/// `MemTotal` and `MemAvailable`, in bytes.
pub fn meminfo() -> Option<(u64, u64)> {
    parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// What a load may take now (none known: no limit is read).
pub fn room() -> Option<u64> {
    let (total, available) = meminfo()?;
    let mut room = available.saturating_sub(reserve(total));
    for (_, headroom) in cgroup_limits() {
        // (A limit's own margin: the kernel kills inside the group at its limit.)
        room = room.min(headroom.saturating_sub(GIB));
    }
    Some(room)
}

/// The most any load could take here with nothing else loaded: the host's memory less the
/// reserve, within every cgroup limit.
pub fn capacity() -> Option<u64> {
    let (total, _) = meminfo()?;
    let mut capacity = total.saturating_sub(reserve(total));
    for (max, _) in cgroup_limits() {
        capacity = capacity.min(max.saturating_sub(GIB));
    }
    Some(capacity)
}

/// Whether `bytes` more may be taken: `host_memory_too_small` when this host could never
/// hold them; `host_memory_low` when that leaves less than the reserve now, crosses a
/// cgroup limit, or the host is thrashing already.
pub fn take(bytes: u64) -> Result<(), &'static str> {
    if capacity().is_some_and(|c| c < bytes) {
        return Err("host_memory_too_small");
    }
    if thrashing() {
        return Err("host_memory_low");
    }
    match room() {
        Some(room) if room < bytes => Err("host_memory_low"),
        _ => Ok(()),
    }
}

/// Whether processes are stalled on memory (the kernel's pressure report; none: no).
pub fn thrashing() -> bool {
    std::fs::read_to_string("/proc/pressure/memory").ok().and_then(|p| parse_full_avg10(&p)).is_some_and(|s| s >= STALL_PERCENT)
}

/// Each memory limit of this process's cgroup and its parents, with the room under it: the
/// limit less what is charged, the group's clean page cache counted as free (it is
/// reclaimed first).
fn cgroup_limits() -> Vec<(u64, u64)> {
    let Ok(cgroups) = std::fs::read_to_string("/proc/self/cgroup") else {
        return Vec::new();
    };
    let Some(path) = cgroups.lines().find_map(|l| l.strip_prefix("0::")) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut dir = std::path::PathBuf::from("/sys/fs/cgroup");
    dir.push(path.trim_start_matches('/'));
    loop {
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
        if let (Some(max), Some(current)) = (read("memory.max"), read("memory.current"))
            && let (Ok(max), Ok(current)) = (max.trim().parse::<u64>(), current.trim().parse::<u64>())
        {
            let clean = read("memory.stat").map_or(0, |s| clean_cache(&s));
            out.push((max, (max + clean).saturating_sub(current)));
        }
        if dir == std::path::Path::new("/sys/fs/cgroup") || !dir.pop() {
            break;
        }
    }
    out
}

fn parse_meminfo(info: &str) -> Option<(u64, u64)> {
    let field = |name: &str| -> Option<u64> {
        let line = info.lines().find(|l| l.starts_with(name))?;
        line.split_whitespace().nth(1)?.parse::<u64>().ok()?.checked_mul(1024)
    };
    Some((field("MemTotal:")?, field("MemAvailable:")?))
}

/// A cgroup's page cache that is neither dirty nor being written (`memory.stat`).
fn clean_cache(stat: &str) -> u64 {
    let field = |name: &str| stat.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.trim().parse::<u64>().ok()).unwrap_or(0);
    (field("active_file") + field("inactive_file")).saturating_sub(field("file_dirty") + field("file_writeback"))
}

fn parse_full_avg10(pressure: &str) -> Option<f64> {
    let line = pressure.lines().find(|l| l.starts_with("full "))?;
    line.split_whitespace().find_map(|f| f.strip_prefix("avg10="))?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_scales_with_the_host() {
        assert_eq!(reserve(8 * GIB), 4 * GIB);
        assert_eq!(reserve(64 * GIB), 64 * GIB / 10);
        assert_eq!(reserve(125 * GIB), 12 * GIB);
        assert_eq!(reserve(1024 * GIB), 12 * GIB);
    }

    #[test]
    fn reports_are_read() {
        assert_eq!(parse_meminfo("MemTotal:       131000000 kB\nMemFree: 1 kB\nMemAvailable:   122000000 kB\n"), Some((131000000 * 1024, 122000000 * 1024)));
        assert_eq!(parse_meminfo("MemTotal: 1 kB\n"), None);
        let psi = "some avg10=31.50 avg60=2.00 avg300=0.00 total=1\nfull avg10=12.25 avg60=1.00 avg300=0.00 total=1\n";
        assert_eq!(parse_full_avg10(psi), Some(12.25));
        let stat = "anon 100\nfile 900\nactive_file 300\ninactive_file 500\nfile_dirty 50\nfile_writeback 25\nactive_file_x 7\n";
        assert_eq!(clean_cache(stat), 725);
    }
}
