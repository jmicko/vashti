//! Which loaded models to stop so a model can load (docs/kuno-scheduler.md, phase 2).
//!
//! A pure decision over what is loaded now (residents), the live free memory of each GPU and
//! of the host, and the memory the model about to load needs, as the benchmark measured it on
//! that GPU (`benchmarks.json`). Nothing about any card or model is assumed: a model never
//! measured on the card (or whose files changed since) is treated as needing everything,
//! which is what Kuno did before the scheduler, and so is a resident whose use of memory is
//! unknown.
//!
//! The gateway applies a plan, then asks again with fresh numbers, until the model is
//! resident or fits (each round stops at least one resident, so this ends).

/// Memory a model holds when loaded with the engine's defaults, and how long it takes to load.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Footprint {
    pub vram: u64,
    /// The least GPU memory it loads in (MoE models size their expert cache from the room
    /// they find, slower in less); `vram` for others.
    pub min_vram: u64,
    pub ram: u64,
    /// Seconds from start to a first reply, with its files in the page cache.
    pub load_s: f64,
}

/// Something loaded: a worker on a GPU (or Ollama's own loaded models: `device` None, any GPU).
#[derive(Clone, Debug, PartialEq)]
pub struct Resident {
    /// The gateway's name for it (e.g. `text:<model>`, `image`, `ollama:<pci>`).
    pub unit: String,
    pub device: Option<String>,
    /// `None`: unknown (not measured, or not measurable, like an image worker whose memory
    /// grows with the picture): stopped whenever its GPU, or the host's RAM, is needed.
    pub footprint: Option<Footprint>,
    /// Running a request now: never stopped (the model waits for it instead).
    pub busy: bool,
    /// Seconds since its last request.
    pub idle_s: f64,
    /// Holds memory only on its own GPU (not host RAM), so a model of unknown needs on
    /// another GPU leaves it (Ollama's workers: as Kuno did before the scheduler).
    pub gpu_only: bool,
    /// Device bytes it can give up without unloading (its experts leave the GPU, its replies
    /// run slower; asked for more than its experts hold, it parks: off the GPU, its experts
    /// kept in RAM), as the benchmark measured it; 0: none.
    pub shrinkable: u64,
    /// Parked: holds RAM but (almost) nothing on its GPU; it needs room there to run again.
    pub parked: bool,
    /// Host bytes it can give up without unloading (it parks, and its least used experts
    /// are left in the model file); 0: none.
    pub ram_shrinkable: u64,
    /// Its experts take whatever room its GPU has free before each request (an expert
    /// cache, as at a load): other models there that are idle go before its requests.
    pub grows: bool,
}

/// Memory a resident is asked to give up, staying loaded.
#[derive(Clone, Debug, PartialEq)]
pub struct Ask {
    pub unit: String,
    pub vram: u64,
    /// Host bytes (it parks for them).
    pub ram: u64,
}

/// The model about to run.
#[derive(Clone, Debug, PartialEq)]
pub struct Need {
    pub unit: String,
    pub device: String,
    /// `None`: never measured here: every other resident is stopped (but `gpu_only` ones on
    /// other GPUs).
    pub footprint: Option<Footprint>,
}

/// Free memory now: per GPU (PCI address, free bytes) and the host's available RAM.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Free {
    pub vram: Vec<(String, u64)>,
    pub ram: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Plan {
    /// Loaded already.
    Ready,
    /// Load it now (it fits, or nothing more can be stopped: the engine then decides, as
    /// before; the language engines size their expert cache from what is free).
    Load,
    /// Stop these, then ask again.
    Evict(Vec<String>),
    /// Ask these to give up memory (staying loaded), then ask again.
    Shrink(Vec<Ask>),
    /// Only busy residents are in the way: ask again when one finishes.
    Wait,
}

/// Room kept free beyond a measured footprint (allocations vary a little between loads).
pub const VRAM_MARGIN: u64 = 1 << 30;
pub const RAM_MARGIN: u64 = 2 << 30;

pub fn plan(need: &Need, residents: &[Resident], free: &Free) -> Plan {
    if let Some(me) = residents.iter().find(|r| r.unit == need.unit && !r.parked) {
        return regrow(me, need, residents);
    }
    // (A parked model's own memory is not in its way: the rest is planned as for a load.)
    let residents: Vec<Resident> = residents.iter().filter(|r| r.unit != need.unit).cloned().collect();
    let residents = &residents[..];
    let same_device = |r: &Resident| r.device.as_deref().is_none_or(|d| d.eq_ignore_ascii_case(&need.device));
    let Some(want) = need.footprint else {
        // Unknown needs: everything else goes.
        let in_way: Vec<&Resident> = residents.iter().filter(|r| same_device(r) || !r.gpu_only).collect();
        return settle(in_way.iter().filter(|r| !r.busy).map(|r| r.unit.clone()).collect(), in_way.iter().any(|r| r.busy));
    };
    let free_vram = free.vram.iter().find(|(d, _)| d.eq_ignore_ascii_case(&need.device)).map_or(0, |(_, f)| *f);
    let mut vram_short = (want.vram + VRAM_MARGIN).saturating_sub(free_vram);
    let mut ram_short = if want.ram > 0 { (want.ram + RAM_MARGIN).saturating_sub(free.ram) } else { 0 };
    // Residents of unknown needs on this GPU always go (they may grow into the new model's
    // memory); elsewhere, when RAM is short.
    let mut evict: Vec<String> = Vec::new();
    let mut busy_in_way = false;
    for r in residents.iter().filter(|r| r.footprint.is_none()) {
        if same_device(r) || (ram_short > 0 && !r.gpu_only) {
            if r.busy {
                busy_in_way = true;
            } else {
                evict.push(r.unit.clone());
            }
        }
    }
    if !evict.is_empty() || busy_in_way {
        // What they free is unknown: ask again with fresh numbers.
        return settle(evict, busy_in_way);
    }
    // (A model that sizes its expert cache from the room it finds loads in less.)
    // (Only for what busy residents hold, or what nothing loaded can give: an idle one
    // that can only unload goes rather than the new model running slower beside it, and
    // one that can give memory up and stay loaded gives what it can first.)
    let idle_frees: u64 = residents
        .iter()
        .filter(|r| same_device(r) && !r.busy && !r.parked)
        .map(|r| if r.shrinkable > 0 { r.shrinkable } else { r.footprint.map_or(0, |f| f.vram) })
        .sum();
    let flex = want.vram.saturating_sub(want.min_vram).min(vram_short.saturating_sub(idle_frees));
    // (Loaded in less GPU memory, a model that keeps its other experts in host memory keeps
    // those the GPU has no room for there too: that much more RAM.)
    let spills = want.ram > 0;
    let with_spill = |vram_short: u64| want.ram + if spills { vram_short } else { 0 };
    if vram_short <= flex && ram_short == 0 && (want.ram == 0 || with_spill(vram_short) + RAM_MARGIN <= free.ram) {
        return Plan::Load;
    }
    // Residents that can give up memory and stay loaded do, when that covers the shortfall:
    // nothing reloads from disk later. The least valued give first. Host memory first (those
    // park, which frees their GPU too), then the GPU's.
    let mut asks: Vec<Ask> = Vec::new();
    let mut vram_left = vram_short;
    let mut ram_left = ram_short;
    if ram_left > 0 {
        let mut give: Vec<&Resident> = residents.iter().filter(|r| !r.busy && r.ram_shrinkable > 0).collect();
        if give.iter().map(|r| r.ram_shrinkable).sum::<u64>() >= ram_left {
            give.sort_by(|a, b| value(a).total_cmp(&value(b)));
            for r in give {
                if ram_left == 0 {
                    break;
                }
                let n = r.ram_shrinkable.min(ram_left);
                let vram = if same_device(r) && !r.parked { r.shrinkable } else { 0 };
                vram_left = vram_left.saturating_sub(vram);
                ram_left -= n;
                asks.push(Ask { unit: r.unit.clone(), vram, ram: n });
            }
        }
    }
    if ram_left == 0 && vram_left > 0 {
        let mut give: Vec<&Resident> =
            residents.iter().filter(|r| same_device(r) && !r.busy && r.shrinkable > 0 && !asks.iter().any(|a| a.unit == r.unit)).collect();
        if give.iter().map(|r| r.shrinkable).sum::<u64>() + flex >= vram_left {
            give.sort_by(|a, b| value(a).total_cmp(&value(b)));
            for r in give {
                if vram_left == 0 {
                    break;
                }
                let n = r.shrinkable.min(vram_left);
                asks.push(Ask { unit: r.unit.clone(), vram: n, ram: 0 });
                vram_left -= n;
            }
        }
    }
    let mut spill_short = 0;
    if ram_left == 0 && vram_left <= flex {
        let asked: u64 = asks.iter().map(|a| a.ram).sum();
        let extra = (with_spill(vram_left) + RAM_MARGIN).saturating_sub(free.ram + asked);
        if extra == 0 {
            return if asks.is_empty() { Plan::Load } else { Plan::Shrink(asks) };
        }
        // The spilled experts' RAM from those that can give it (beyond what they were asked).
        let had = |asks: &[Ask], r: &Resident| asks.iter().find(|a| a.unit == r.unit).map_or(0, |a| a.ram);
        let mut give: Vec<&Resident> = residents.iter().filter(|r| !r.busy && r.ram_shrinkable > had(&asks, r)).collect();
        // (Short of it, but others give memory already: what they can, then fresh numbers.)
        if give.iter().map(|r| r.ram_shrinkable - had(&asks, r)).sum::<u64>() >= extra || !asks.is_empty() {
            give.sort_by(|a, b| value(a).total_cmp(&value(b)));
            let mut left = extra;
            for r in give {
                if left == 0 {
                    break;
                }
                let n = (r.ram_shrinkable - had(&asks, r)).min(left);
                left -= n;
                match asks.iter_mut().find(|a| a.unit == r.unit) {
                    Some(a) => a.ram += n,
                    None => asks.push(Ask { unit: r.unit.clone(), vram: if same_device(r) && !r.parked { r.shrinkable } else { 0 }, ram: n }),
                }
            }
            return Plan::Shrink(asks);
        }
        // Else residents go: what is still short on the GPU, and the RAM its spill needs.
        vram_short = vram_left;
        ram_short = extra;
        spill_short = if spills { vram_left } else { 0 };
    }
    // The cheapest to lose first: long idle and quick to load again.
    let mut candidates: Vec<&Resident> = residents
        .iter()
        .filter(|r| (vram_short > 0 && same_device(r)) || (ram_short > 0 && r.footprint.is_some_and(|f| f.ram > 0)))
        .collect();
    candidates.sort_by(|a, b| value(a).total_cmp(&value(b)));
    for r in candidates {
        if vram_short == 0 && ram_short == 0 {
            break;
        }
        let f = r.footprint.expect("unknown footprints handled above");
        // (A parked one holds RAM only.)
        let frees_vram = same_device(r) && vram_short > 0 && !r.parked;
        let frees_ram = ram_short > 0 && f.ram > 0;
        if !frees_vram && !frees_ram {
            continue;
        }
        if r.busy {
            busy_in_way = true;
            continue;
        }
        let mut freed_ram = f.ram;
        if same_device(r) && !r.parked {
            vram_short = vram_short.saturating_sub(f.vram);
            // (Its GPU memory taken by the new model's experts: less of them spill.)
            let less = spill_short.min(f.vram);
            spill_short -= less;
            freed_ram += less;
        }
        ram_short = ram_short.saturating_sub(freed_ram);
        evict.push(r.unit.clone());
        // (Others could give memory and stay loaded: one at a time, then fresh numbers; with
        // this one gone, they may give enough.)
        if residents.iter().any(|o| !o.busy && !evict.contains(&o.unit) && (o.ram_shrinkable > 0 || (o.shrinkable > 0 && same_device(o) && !o.parked))) {
            return Plan::Evict(evict);
        }
    }
    if vram_short > flex || ram_short > 0 {
        // Not enough even then: wait for busy ones, else stop what helps and load anyway.
        if busy_in_way {
            return Plan::Wait;
        }
    }
    settle(evict, false)
}

/// A loaded model whose experts grow into its GPU's free room (it may have loaded beside
/// another model, or given memory up for one): idle residents there leave the GPU, so it
/// runs at full speed rather than beside a model nobody is using (as a load: `plan`). Those
/// that can park do (their experts kept in host memory: a quicker return); the rest unload.
/// Busy or protected ones stay, and it runs in what it has (never waits for them).
fn regrow(me: &Resident, need: &Need, residents: &[Resident]) -> Plan {
    if !me.grows {
        return Plan::Ready;
    }
    let device = me.device.as_deref().unwrap_or(&need.device);
    let idle = residents.iter().filter(|r| r.unit != me.unit && !r.busy && !r.parked && r.device.as_deref().is_some_and(|d| d.eq_ignore_ascii_case(device)));
    let (park, evict): (Vec<&Resident>, Vec<&Resident>) = idle.partition(|r| r.shrinkable > 0);
    if !evict.is_empty() {
        return Plan::Evict(evict.into_iter().map(|r| r.unit.clone()).collect());
    }
    if park.is_empty() {
        return Plan::Ready;
    }
    // (Asked for more than its experts hold, a model parks.)
    Plan::Shrink(park.into_iter().map(|r| Ask { unit: r.unit.clone(), vram: r.footprint.map_or(0, |f| f.vram).max(r.shrinkable) + 1, ram: 0 }).collect())
}

fn settle(evict: Vec<String>, busy: bool) -> Plan {
    if !evict.is_empty() {
        Plan::Evict(evict)
    } else if busy {
        Plan::Wait
    } else {
        Plan::Load
    }
}

/// How much keeping a resident is worth: its reload time, less the longer it sits unused.
fn value(r: &Resident) -> f64 {
    let load = r.footprint.map_or(0.0, |f| f.load_s);
    (load + 1.0) / (r.idle_s / 60.0 + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    const GB: u64 = 1 << 30;
    const B70: &str = "0000:2d:00.0";
    const RTX: &str = "0000:04:00.0";

    fn fp(vram_gb: f64, ram_gb: f64, load_s: f64) -> Option<Footprint> {
        Some(Footprint { vram: (vram_gb * GB as f64) as u64, min_vram: (vram_gb * GB as f64) as u64, ram: (ram_gb * GB as f64) as u64, load_s })
    }
    fn res(unit: &str, device: &str, footprint: Option<Footprint>, idle_s: f64) -> Resident {
        Resident { unit: unit.into(), device: Some(device.into()), footprint, busy: false, idle_s, gpu_only: false, shrinkable: 0, parked: false, ram_shrinkable: 0, grows: false }
    }
    fn need(unit: &str, device: &str, footprint: Option<Footprint>) -> Need {
        Need { unit: unit.into(), device: device.into(), footprint }
    }
    fn free(b70: f64, rtx: f64, ram: f64) -> Free {
        Free { vram: vec![(B70.into(), (b70 * GB as f64) as u64), (RTX.into(), (rtx * GB as f64) as u64)], ram: (ram * GB as f64) as u64 }
    }

    // GLM loading in less GPU memory beside a busy Llama keeps the experts that don't fit
    // in RAM: that RAM comes from the parked Qwen4, else Qwen4 goes (2026-12-11: GLM was
    // refused).
    #[test]
    fn experts_spilled_to_ram_are_counted() {
        let glm = need("text:glm", B70, Some(Footprint { vram: 32 * GB, min_vram: 8 * GB, ram: 90 * GB, load_s: 60.0 }));
        let mut llama = res("text:llama", B70, fp(8.3, 0.4, 5.0), 0.0);
        llama.busy = true;
        let mut qwen = res("text:qwen4", B70, fp(30.0, 60.0, 60.0), 60.0);
        qwen.parked = true;
        qwen.ram_shrinkable = 11 * GB;
        // 11 GB short on the GPU: 90 + 11 + 2 margin - 95 free = 8 GB more RAM.
        assert_eq!(plan(&glm, &[qwen.clone(), llama.clone()], &free(22.0, 12.0, 95.0)), Plan::Shrink(vec![Ask { unit: "text:qwen4".into(), vram: 0, ram: 8 * GB }]));
        // Enough RAM: loads in less GPU memory.
        assert_eq!(plan(&glm, &[qwen.clone(), llama.clone()], &free(22.0, 12.0, 103.0)), Plan::Load);
        // Qwen4 cannot give that much: it unloads.
        qwen.ram_shrinkable = 4 * GB;
        assert_eq!(plan(&glm, &[qwen.clone(), llama.clone()], &free(22.0, 12.0, 95.0)), Plan::Evict(vec!["text:qwen4".into()]));
        // Llama idle: it goes (alone; Qwen4 may then give enough), GLM loads whole.
        llama.busy = false;
        assert_eq!(plan(&glm, &[qwen, llama], &free(22.0, 12.0, 95.0)), Plan::Evict(vec!["text:llama".into()]));
    }

    // A model that can load in less GPU memory does so only beside busy residents: an idle
    // one that can only unload goes (it was loaded but not in use), then the model loads
    // whole (2026-12-11).
    #[test]
    fn idle_residents_go_rather_than_a_model_loading_in_less() {
        let glm = need("text:glm", B70, Some(Footprint { vram: 31 * GB, min_vram: 8 * GB, ram: 90 * GB, load_s: 60.0 }));
        let mut llama = res("text:llama", B70, fp(8.3, 0.4, 5.0), 1.0);
        assert_eq!(plan(&glm, &[llama.clone()], &free(23.0, 12.0, 110.0)), Plan::Evict(vec!["text:llama".into()]));
        // Busy: GLM loads in what is free beside it.
        llama.busy = true;
        assert_eq!(plan(&glm, &[llama.clone()], &free(23.0, 12.0, 110.0)), Plan::Load);
        // Busy beside an idle one: the idle one goes, then GLM loads beside the busy one.
        let svg = res("text:svg", B70, fp(5.0, 2.0, 10.0), 1.0);
        assert_eq!(plan(&glm, &[llama.clone(), svg], &free(18.0, 12.0, 110.0)), Plan::Evict(vec!["text:svg".into()]));
        // Too little beside the busy one even so: it waits.
        assert_eq!(plan(&glm, &[llama], &free(5.0, 12.0, 110.0)), Plan::Wait);
    }

    // Qwen4 gave GPU memory to Llama already: GLM needs more than parking Qwen4 frees.
    // Llama goes first, alone (Qwen4 may then only park, not unload).
    #[test]
    fn evictions_go_one_at_a_time_while_others_can_give() {
        let glm = need("text:glm", B70, Some(Footprint { vram: 31 * GB, min_vram: 20 * GB, ram: 92 * GB, load_s: 60.0 }));
        let llama = res("text:llama", B70, fp(8.3, 0.4, 5.0), 60.0);
        let mut qwen = res("text:qwen4", B70, fp(30.0, 60.0, 60.0), 60.0);
        qwen.shrinkable = 18 * GB;
        qwen.ram_shrinkable = 60 * GB;
        assert_eq!(plan(&glm, &[qwen, llama], &free(1.0, 12.0, 46.0)), Plan::Evict(vec!["text:llama".into()]));
    }

    #[test]
    fn resident_model_is_ready() {
        let r = [res("text:llama", B70, fp(8.3, 0.4, 13.0), 5.0)];
        assert_eq!(plan(&need("text:llama", B70, fp(8.3, 0.4, 13.0)), &r, &free(0.0, 0.0, 0.0)), Plan::Ready);
    }

    #[test]
    fn measured_models_share_a_card_when_they_fit() {
        let r = [res("text:llama", B70, fp(8.3, 0.4, 13.0), 5.0)];
        assert_eq!(plan(&need("vectorize:svg", B70, fp(8.0, 4.9, 18.0)), &r, &free(23.0, 11.0, 100.0)), Plan::Load);
    }

    #[test]
    fn a_whole_card_model_evicts_what_is_on_its_card_only() {
        // Qwen4 takes what the card holds (its expert cache): Llama on the B70 goes, audio on
        // the 3060 stays.
        let r = [res("text:llama", B70, fp(8.3, 0.4, 13.0), 5.0), res("text:small", RTX, fp(2.5, 0.0, 6.0), 1.0)];
        assert_eq!(plan(&need("text:qwen4", B70, fp(30.4, 61.0, 63.0)), &r, &free(23.0, 9.0, 100.0)), Plan::Evict(vec!["text:llama".into()]));
    }

    #[test]
    fn cheapest_to_lose_goes_first() {
        // 10 GB short: the quick-to-reload, long-idle model goes, not the slow one.
        let r = [res("text:glm", B70, fp(12.0, 0.0, 70.0), 30.0), res("text:llama", B70, fp(8.3, 0.0, 13.0), 600.0), res("text:crimson", B70, fp(7.6, 0.0, 12.0), 900.0)];
        let p = plan(&need("text:big", B70, fp(13.0, 0.0, 20.0)), &r, &free(3.5, 11.0, 100.0));
        assert_eq!(p, Plan::Evict(vec!["text:crimson".into(), "text:llama".into()]));
    }

    #[test]
    fn host_ram_decides_between_large_moe_models() {
        // GLM's 92 GB of experts in RAM leave no room for Qwen4's 61 GB, whatever the cards hold.
        let r = [res("text:glm", B70, fp(30.8, 92.0, 71.0), 10.0)];
        let p = plan(&need("text:qwen4", RTX, fp(10.0, 61.0, 63.0)), &r, &free(1.0, 11.0, 25.0));
        assert_eq!(p, Plan::Evict(vec!["text:glm".into()]));
    }

    #[test]
    fn unmeasured_model_clears_everything_as_before() {
        let mut ollama = res("ollama:rtx", RTX, None, 1.0);
        ollama.gpu_only = true;
        let r = [res("text:llama", B70, fp(8.3, 0.4, 13.0), 5.0), res("image", RTX, None, 1.0), ollama.clone()];
        assert_eq!(plan(&need("text:new", B70, None), &r, &free(23.0, 0.0, 100.0)), Plan::Evict(vec!["text:llama".into(), "image".into()]));
        // On its own card, Ollama's worker goes too.
        let p = plan(&need("text:new", RTX, None), &r, &free(23.0, 0.0, 100.0));
        assert_eq!(p, Plan::Evict(vec!["text:llama".into(), "image".into(), "ollama:rtx".into()]));
    }

    #[test]
    fn unknown_resident_on_the_card_always_goes() {
        // An image worker's memory grows with the picture: it never shares a card with a load.
        let r = [res("image", B70, None, 1.0), res("text:llama", RTX, fp(8.8, 0.0, 26.0), 1.0)];
        assert_eq!(plan(&need("text:svg", B70, fp(8.0, 4.9, 18.0)), &r, &free(12.0, 3.0, 100.0)), Plan::Evict(vec!["image".into()]));
        // On the other card, with RAM to spare, it stays.
        assert_eq!(plan(&need("text:svg", RTX, fp(5.0, 4.9, 18.0)), &r, &free(12.0, 3.0, 100.0)), Plan::Evict(vec!["text:llama".into()]));
    }

    #[test]
    fn busy_residents_are_waited_for() {
        let mut r = res("text:llama", B70, fp(8.3, 0.0, 13.0), 0.0);
        r.busy = true;
        assert_eq!(plan(&need("text:qwen4", B70, fp(30.4, 61.0, 63.0)), &[r.clone()], &free(23.0, 11.0, 100.0)), Plan::Wait);
        assert_eq!(plan(&need("text:new", B70, None), &[r], &free(23.0, 11.0, 100.0)), Plan::Wait);
    }

    #[test]
    fn nothing_left_to_stop_loads_anyway() {
        // Memory held outside Kuno (the display): the engine decides, as before.
        assert_eq!(plan(&need("text:qwen4", B70, fp(30.4, 61.0, 63.0)), &[], &free(29.0, 11.0, 100.0)), Plan::Load);
    }

    #[test]
    fn rounds_end() {
        // Applying each plan (dropping what it evicts) reaches Load or Ready.
        let mut r = vec![
            res("a", B70, fp(5.0, 10.0, 5.0), 1.0),
            res("b", B70, None, 2.0),
            res("c", RTX, fp(5.0, 50.0, 50.0), 3.0),
            res("d", RTX, None, 4.0),
        ];
        let n = need("e", B70, fp(30.0, 60.0, 60.0));
        for _ in 0..=r.len() {
            match plan(&n, &r, &free(1.0, 1.0, 10.0)) {
                Plan::Evict(units) => r.retain(|x| !units.contains(&x.unit)),
                Plan::Load => return,
                other => panic!("{other:?}"),
            }
        }
        panic!("did not settle");
    }

    #[test]
    fn a_model_short_of_ram_takes_it_from_one_that_parks() {
        // GLM on the B70 (31 GB; 28 it gives up parked, then 45 GB of its RAM); Qwen4 wants
        // 30 GB there and 62 of RAM, 30 free.
        let mut glm = res("text:glm", B70, fp(30.8, 92.0, 64.0), 30.0);
        glm.shrinkable = 28 * GB;
        glm.ram_shrinkable = 45 * GB;
        let qwen = need("text:qwen4", B70, fp(30.0, 62.0, 60.0));
        let ram_short = 62 * GB + RAM_MARGIN - 30 * GB;
        assert_eq!(plan(&qwen, &[glm.clone()], &free(3.0, 12.0, 30.0)), Plan::Shrink(vec![Ask { unit: "text:glm".into(), vram: 28 * GB, ram: ram_short }]));
        // Parked already: only its RAM.
        let mut parked = glm.clone();
        parked.parked = true;
        parked.shrinkable = 0;
        assert_eq!(plan(&qwen, &[parked.clone()], &free(31.0, 12.0, 30.0)), Plan::Shrink(vec![Ask { unit: "text:glm".into(), vram: 0, ram: ram_short }]));
        // Not enough RAM to give: it unloads, as before.
        glm.ram_shrinkable = 10 * GB;
        assert_eq!(plan(&qwen, &[glm.clone()], &free(3.0, 12.0, 30.0)), Plan::Evict(vec!["text:glm".into()]));
        // A parked model that gave RAM up wants it back: the other parked one gives it.
        let mut q = res("text:qwen4", B70, fp(30.0, 62.0, 60.0), 5.0);
        q.parked = true;
        q.ram_shrinkable = 40 * GB;
        let back = need("text:glm", B70, Some(Footprint { ram: 20 * GB, ..fp(30.8, 92.0, 64.0).unwrap() }));
        assert_eq!(plan(&back, &[q], &free(33.0, 12.0, 5.0)), Plan::Shrink(vec![Ask { unit: "text:qwen4".into(), vram: 0, ram: 20 * GB + RAM_MARGIN - 5 * GB }]));
    }

    #[test]
    fn a_model_that_sizes_its_experts_to_the_room_loads_in_less() {
        // Qwen4 measured at 30 GB with the defaults, 13 with no experts on the GPU. GLM
        // parks (28 GB) and gives RAM: Qwen4 then loads in the 29 GB free, GLM stays.
        let mut glm = res("text:glm", B70, fp(30.8, 92.0, 64.0), 30.0);
        glm.shrinkable = 28 * GB;
        glm.ram_shrinkable = 45 * GB;
        let mut q = fp(30.4, 60.0, 57.0).unwrap();
        q.min_vram = 13 * GB;
        let qwen = need("text:qwen4", B70, Some(q));
        let ram_short = q.ram + RAM_MARGIN - 18 * GB;
        // (Loaded in 2.4 GB less GPU memory, Qwen4 keeps those experts in RAM: GLM gives
        // what it can of that too.)
        assert_eq!(plan(&qwen, &[glm.clone()], &free(1.0, 12.0, 18.0)), Plan::Shrink(vec![Ask { unit: "text:glm".into(), vram: 28 * GB, ram: 45 * GB }]));
        let _ = ram_short;
        // Then: parked, its RAM given. Qwen4 loads (60 + 2.4 spilled + 2 margin).
        glm.parked = true;
        glm.shrinkable = 0;
        glm.ram_shrinkable = 0;
        assert_eq!(plan(&qwen, &[glm.clone()], &free(29.0, 12.0, 65.0)), Plan::Load);
        // A model that cannot load in less: GLM unloads instead.
        glm.parked = false;
        glm.shrinkable = 28 * GB;
        let rigid = need("text:dense", B70, fp(30.0, 2.0, 20.0));
        assert_eq!(plan(&rigid, &[glm], &free(1.0, 12.0, 64.0)), Plan::Evict(vec!["text:glm".into()]));
    }

    #[test]
    fn a_model_that_can_give_up_memory_shrinks_instead_of_unloading() {
        // Qwen4 on the B70 (30 GB, 17 of them experts it can give up); Llama wants 9 and 2 are free.
        let mut qwen = res("text:qwen4", B70, fp(30.0, 62.0, 60.0), 5.0);
        qwen.shrinkable = 17 * GB;
        let llama = need("text:llama", B70, fp(8.3, 0.2, 3.0));
        let short = (fp(8.3, 0.0, 0.0).unwrap().vram + VRAM_MARGIN).saturating_sub(2 * GB);
        assert_eq!(plan(&llama, &[qwen.clone()], &free(2.0, 12.0, 40.0)), Plan::Shrink(vec![Ask { unit: "text:qwen4".into(), vram: short, ram: 0 }]));
        // More than it can give: it unloads, as before.
        let big = need("text:big", B70, fp(25.0, 0.0, 10.0));
        assert_eq!(plan(&big, &[qwen.clone()], &free(2.0, 12.0, 40.0)), Plan::Evict(vec!["text:qwen4".into()]));
        // Busy: it is not asked (the request waits).
        qwen.busy = true;
        assert_eq!(plan(&llama, &[qwen.clone()], &free(2.0, 12.0, 40.0)), Plan::Wait);
        // RAM short too: shrinking frees none of it.
        qwen.busy = false;
        let hungry = need("text:hungry", B70, fp(8.3, 60.0, 10.0));
        assert_eq!(plan(&hungry, &[qwen], &free(2.0, 12.0, 30.0)), Plan::Evict(vec!["text:qwen4".into()]));
    }

    #[test]
    fn a_parked_model_needs_its_gpu_again_but_not_its_ram() {
        // GLM parked (its 92 GB of RAM held, its GPU given up) while a picture model runs on the B70.
        let mut glm = res("text:glm", B70, fp(30.8, 92.0, 64.0), 30.0);
        glm.parked = true;
        let image = res("text:svg", B70, fp(8.0, 5.0, 10.0), 1.0);
        let wants = need("text:glm", B70, Some(Footprint { ram: 0, ..fp(30.8, 92.0, 64.0).unwrap() }));
        // Not ready: room on its GPU first (the other model goes), none of its RAM again.
        assert_eq!(plan(&wants, &[glm.clone(), image.clone()], &free(24.0, 12.0, 20.0)), Plan::Evict(vec!["text:svg".into()]));
        assert_eq!(plan(&wants, &[glm.clone()], &free(32.0, 12.0, 20.0)), Plan::Load);
        // Another model wanting the B70: the parked one frees no GPU memory by going.
        let llama = need("text:llama", B70, fp(8.3, 0.2, 3.0));
        assert_eq!(plan(&llama, &[glm.clone(), image], &free(2.0, 12.0, 20.0)), Plan::Evict(vec!["text:svg".into()]));
        // Short of RAM: it goes (its RAM is what it holds).
        let hungry = need("text:hungry", RTX, fp(4.0, 40.0, 10.0));
        assert_eq!(plan(&hungry, &[glm], &free(30.0, 12.0, 20.0)), Plan::Evict(vec!["text:glm".into()]));
    }

    // Qwen4 shrank for Llama (or loaded beside a kept one); Qwen4 asked again with Llama
    // idle: Llama goes so Qwen4 grows back. Busy (or protected) Llama stays and Qwen4 runs in
    // what it has; parked residents and other GPUs are not in its way; a model of fixed size
    // takes nothing back.
    #[test]
    fn a_growing_model_takes_its_gpu_back_from_idle_ones() {
        let mut q = res("text:qwen4", B70, fp(31.0, 61.0, 50.0), 30.0);
        q.grows = true;
        let llama = res("text:llama", B70, fp(8.3, 0.4, 13.0), 5.0);
        let parked = Resident { parked: true, ..res("text:glm", B70, fp(28.0, 60.0, 50.0), 60.0) };
        let other = res("text:svg", RTX, fp(2.0, 1.0, 5.0), 1.0);
        let n = need("text:qwen4", B70, None);
        let f = free(2.0, 2.0, 50.0);
        assert_eq!(plan(&n, &[q.clone(), llama.clone(), parked.clone(), other.clone()], &f), Plan::Evict(vec!["text:llama".into()]));
        let busy = Resident { busy: true, ..llama.clone() };
        assert_eq!(plan(&n, &[q.clone(), busy, parked, other], &f), Plan::Ready);
        // An idle expert model there parks instead (after the ones that can only unload).
        let glm = Resident { shrinkable: 20 * GB, ..res("text:glm", B70, fp(28.0, 60.0, 50.0), 60.0) };
        assert_eq!(plan(&n, &[q.clone(), llama.clone(), glm.clone()], &f), Plan::Evict(vec!["text:llama".into()]));
        assert_eq!(plan(&n, &[q.clone(), glm], &f), Plan::Shrink(vec![Ask { unit: "text:glm".into(), vram: 28 * GB + 1, ram: 0 }]));
        q.grows = false;
        assert_eq!(plan(&n, &[q, llama], &f), Plan::Ready);
    }
}
