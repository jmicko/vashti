# Kuno scheduler: one residency manager for every model and GPU

Status: **design, for the user's review (2026-12-04). Nothing here is built yet.**

## Why

Kuno grew one model kind at a time, and each kind has its own config section, worker field,
routing branch and eviction rule: `native_text`, `glm`, `ollama_takeover`, `vectorize`,
`image`, `audio`, plus the managed Ollama workers. Loading is "evict everything else": a
native text model stops every other native model, the image worker and the Ollama workers on
every GPU (`evict_natives_except`, `Pool::prepare_native_text`). An image request stops
every native model. The GPU for each kind is fixed in its config.

The cost is easy to see on this host. Switching Qwen4 to Qwen3.8 Flash Next and back took 54 s
and 58 s (v21 acceptance), and the same happens when a chat model uses another model as a
tool, then goes back to the conversation.

## Goals

1. **One scheduler** decides where every model runs (text, vision, image, video, audio,
   vectorize, Ollama's), what stays loaded, and what is evicted.
2. **Companions go to the other card.** A model used alongside a large one (OCR for a
   document, voice in a conversation, an image model the chat model calls as a tool) loads
   where it does not displace the large one: usually the RTX 3060.
3. **Direct use gets the best card.** The same image model asked for directly (the user
   working in Images) takes the B70.
4. **Shrink before evicting.** When room is needed on a card, a large model gives up its
   optional memory (its GPU expert cache) before it is unloaded.
5. **Never fail for lack of room** when any placement works: degrade to slower placements,
   and swap only as the last resort.
6. **A catalog of models**, not one config section per kind, so `kuno pull` can later add
   entries the scheduler already knows how to place.

Not goals now: pulling from Hugging Face, the Ollama fallback for architectures Kuno cannot
run (the user's rule: use Ollama if installed, else refuse the pull). The catalog is built
so they slot in later.

## Hardware this host gives it

| Resource | Size | Notes |
|---|---|---|
| Intel Arc Pro B70 (`0000:2d:00.0`) | 32 GB | PCIe Gen3 x16 (~11 GB/s) |
| RTX 3060 (`0000:04:00.0`) | 12 GB, less a reserve for the display (default 1 GB, configurable) | x4 Gen3 via chipset (~2.9 GB/s); drives the display; intermittent Vulkan upload corruption (audio verifies uploads; the image engine does not yet) |
| Host RAM | 125 GB | MoE experts in RAM; page cache speeds reloads |
| CPU | Ryzen 9 5900XT, 16 cores | runs RAM-resident experts |

RAM is a scheduled resource too: Qwen4 holds ~64 GB of experts and GLM ~90 GB, so they can
never both be loaded, whatever the cards hold.

## Concepts

- **Device:** a GPU (VRAM budget, speed class) or the host (RAM budget, CPU).
- **Model entry (catalog):** a name, a kind (`text`, `image`, `video`, `audio`,
  `vectorize`), its engine and files, its capabilities, and its **placements**.
- **Placement:** one way to run the model, measured, with:
  - the devices it uses and the memory on each (`fixed` bytes it needs, plus `elastic`
    bytes it uses when available, e.g. the GPU expert cache);
  - its load time (cold, and warm from the page cache);
  - its speed class, so the scheduler can prefer the fastest that fits.
  
  Each model lists its placements in order of preference. Engines report what they can
  do; Kuno measures footprints and load times once per model and keeps them in the entry.
- **Resident:** a loaded worker with its placement, the memory it holds now, its in-flight
  requests and its last use.

## Placements on this host (first table; footprints to be measured in phase 1)

| Model | Preferred | Also | Load (cold) |
|---|---|---|---|
| Qwen4 35B-A3B BF16 | B70 (dense + hot experts, elastic) + RAM ~64 GB | — | ~50 s |
| Qwen3.8 Flash Next IQ3_S | B70 (elastic experts) + RAM | — | ~54 s |
| GLM 5.3 Flash IQ3_XXS | B70 ~23 GB experts + RAM ~90 GB | — | 144-170 s |
| Ollama takeover (Llama, Mistral Nemo…) | B70 | 3060 when it fits | seconds |
| Qwen Image 2.1 / 2512 | B70 | 3060 with weights streamed from RAM (slower; needs upload verification first) | to measure |
| MiniMax H3 video | B70 | — | to measure |
| LFM3 audio (2.5 GB VRAM) | 3060 | B70 | to measure |
| Unlimited-SVG (vectorize) | B70 | 3060 | ~11 s |

"Elastic" is what makes shrinking work: the MoE engines already size their GPU expert bank
from a budget (Qwen4 trades experts adaptively). Shrinking means asking the worker to drop
to a smaller bank (its non-GPU experts stay in RAM), and growing back is a trade, not a
reload.

## Deciding where a request runs

A request names a model. The scheduler marks some residents **protected**:

1. **Explicit:** when a request carries `keep_loaded`, it decides alone: the models it
   lists are protected, and no others are. `keep_loaded: []` protects nothing, so a client
   that knows better than the timing rule can say so: a person who switched tasks within
   5 s, or another person using the same app at the same time (Kuno cannot tell users of
   Vashti, or of different apps, apart).
2. **Inferred** (requests without `keep_loaded`): a resident is protected for a short
   **window after its last request ends** (default **5 s**, configurable). The window is
   seconds on purpose: a tool call follows the chat model's reply almost at once, while a
   person moving to another part of Vashti takes longer, and that request should get the
   best card.

Whatever the request says, a request already running is never interrupted: a model with
one in flight can only be shrunk or evicted once it finishes, so the scheduler compares
waiting for it with a placement elsewhere.

Then, in order, the first that works:

1. **Already resident** → run it (grow its elastic memory if the card has room).
2. **A placement fits in free memory** → load it there.
3. **A placement fits after evicting unprotected residents** → evict the least valuable ones
   (least recently used, weighted by reload cost: dropping a 2 s model beats dropping a 50 s
   one) and load.
4. **Shrink protected residents' elastic memory** on the preferred card enough to fit →
   shrink, load.
5. **A slower placement on another device** that fits (steps 2-4 there): this is where a
   companion lands on the 3060.
6. **Evict protected residents** (the old behaviour) → load on the preferred card.
7. Only if the model fits nowhere at all: `model_too_large`.

Steps 4 and 5 are ordered by measured cost. For the companion case, the comparison is the
companion's slowdown on the 3060 versus the protected model's reload (or re-grow) time.
For direct use (nothing protected), step 3 simply gives the new model the B70.

**Examples:**
- Chat with Qwen4, then a document needs OCR (a future OCR model; none is installed today): Qwen4 is protected (in flight or within 5 s) →
  OCR loads on the 3060 → Qwen4 continues with no reload.
- Chat, then 40 s later the user generates an image in Images: nothing protected → the image
  model gets the B70; Qwen4 shrinks or is evicted by cost.
- Voice conversation: speech and transcription on the 3060 while the chat model holds the
  B70; requests in flight on each run at the same time.
- Two large MoE models: RAM decides; the second evicts the first.

## Running in parallel

Today one global admission slot serializes every request (except audio). The scheduler
replaces it with a **lane per device**: requests whose placements share no GPU run at the
same time; each GPU runs one job at a time, as now. A placement using RAM experts also takes
a CPU share; two RAM-heavy models never run together (RAM rules that out anyway). Queueing
limits and timeouts stay as they are, per lane.

## API

Ollama-compatible requests stay as they are. Additions (Kuno extensions; Ollama ignores
unknown fields, so clients that do not send them are unaffected):

- `keep_loaded`: the model names to protect while this request runs (`[]`: none; absent:
  Kuno infers it), accepted on
  `/api/chat`, `/api/generate`, the OpenAI endpoints, `/kuno/v1/images/*`,
  `/kuno/v1/videos/generate`, vectorize and audio. Best effort: Kuno honours it when a
  placement allows, and never fails a request because of it.
- `keep_alive` (Ollama's) keeps its meaning: how long a model may stay idle before it is
  unloaded; `0` unloads it after the request.
- `/api/ps` reports each resident's device(s) and `size_vram`, as Ollama does.
- `/kuno/v1/capabilities` gains `scheduling: {"keep_loaded": true}` so Vashti can detect it.

Vashti's side (Codex, via the coordination guide): send `keep_loaded: [<chat model>]` on
requests it makes on the chat model's behalf (tool calls that run another model), and
`keep_loaded: []` when the user uses a model directly (Images, a new chat with another
model), so its requests never rely on the timing rule.

## Privacy

Usage stays content-free. The scheduler reads the per-model call counts and last-use times
Kuno already keeps (`usage.rs`: name, digest, count, last use) and holds the rest in memory
(in-flight requests, protection windows). Nothing about a request's content, prompts or
routed experts is written to disk.

## Config and migration

The per-kind sections become one `models` list of catalog entries; devices come from the
existing PCI addresses. `kuno upgrade` converts the current config (native text models,
GLM, takeover, vectorize workflows, image collections, audio) into entries, keeping model
names, so Vashti and other clients see the same catalog. The `configure-*` commands become
`kuno model add|remove`, the shape `kuno pull` will use later.

## Build order

1. **Measure:** each model's fixed and elastic memory per placement and its cold and warm
   load times. Store them in the entries.
2. **Catalog + scheduler core:** model entries, residents, the decision procedure above with
   eviction only (steps 1-3, 6); replace `evict_natives_except` and the pool's
   stop-everything calls. Behaviour on one card matches today; tests drive it with
   synthetic devices.
3. **Second card and protection:** placements on the 3060, the inferred window and
   `keep_loaded` (steps 5 and the companion examples); per-device lanes.
4. **Elastic shrink and grow** for the MoE engines (step 4).
5. **Images on the 3060:** upload verification in the image engine first, then the
   streamed-weights placement.
6. Coordination entry and Vashti integration (Codex), then install.
7. Later: `kuno pull` into the catalog, and the Ollama fallback.
8. Later: other hosts as devices (below).

Each phase is installed only after on-host acceptance (switch times, companion cases,
images, video, audio), as with earlier versions.

## Later: other hosts (a mesh)

The user has other computers that can run models. Kuno on each could offer its devices to
the others, and the scheduler would treat a remote host as more placements:

- **Run where the model is:** a host that already has the model serves the request; the
  placement's cost includes the network round trip.
- **Load over the network:** to save disk, a host loads a model it does not store from a
  peer. The first load is slower for large models (gigabit moves ~110 MB/s), so this suits
  small models (embeddings, OCR, speech) best.

Prompts and outputs would cross the network, so peers must be the user's own hosts,
paired explicitly, with the traffic encrypted and authenticated, and the same content-free
rules on every host. The catalog, placements and per-device lanes above are the shape this
needs; nothing in phases 1-6 should assume one host.

## Decisions (user, 2026-12-04)

- Protection window: **5 s**, with `keep_loaded: []` to waive it explicitly.
- Keep a **VRAM reserve on the 3060** for the display.
- **Build images on the 3060** (phase 5), including upload verification: smaller image
  models are coming that suit it.
- A mesh of the user's hosts is a later goal; design for it, do not build it yet.
