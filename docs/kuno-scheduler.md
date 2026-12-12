# Kuno scheduler: one residency manager for every model and GPU

Status (2026-12-05): phases 1-3 (benchmark, scheduler core, second card, protection,
lanes) installed as v22 and on `main`; phase 4 (pause and resume) built. Phases 5 onward
are design.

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

### First benchmark (this host, 2026-12-05, dev build)

| Model | Card | Experts | Load | VRAM | RAM | Prefill | Decode | Output |
|---|---|---|---|---|---|---|---|---|
| Qwen4 35B-A3B BF16 | B70 | default | 63 s cold, 60 s warm | 30.4 GB | 61 GB | 951 tok/s | 27.8 | correct |
| Qwen4 35B-A3B BF16 | B70 | none | 55 s | 13.3 GB | 60 GB | 866 | 13.7 | correct |
| Qwen3.8 Flash Next IQ3_S | B70 | default | 64 s cold, 45 s warm | 30.7 GB | 48 GB | 535 | 35.5 | correct |
| Qwen3.8 Flash Next IQ3_S | B70 | none | 38 s | 12.9 GB | 48 GB | 255 | 19.6 | correct |
| GLM 5.3 Flash IQ3_XXS | B70 | default | 71 s (to first reply) | 30.8 GB | 92 GB | 177 | 13.8-14.4 | correct |
| GLM 5.3 Flash IQ3_XXS | B70 | none | fails to load (engine needs a minimum bank) | | | | | |
| Llama 3.1 8B Q8_0 | B70 | — | 17 s | 8.3 GB | ~0 | 2532 | 62.0 | correct |
| Llama 3.1 8B Q8_0 | 3060 | — | 25 s | 8.8 GB | ~0 | 26 | 35.5 | **wrong** (fixed: below) |
| Crimson Cafe 12B Q4_K_M | B70 | — | 15 s | 7.6 GB | ~0 | 1548 | 62.7 | correct |
| Crimson Cafe 12B Q4_K_M | 3060 | — | 25 s | 8.3 GB | ~0 | 16 | 30.8 | **wrong** (fixed: below) |

After the NVIDIA kernel fix (cd3e1c2a) and with images, vectorize and audio added:

| Model | Card | Load | VRAM | Speed | Output |
|---|---|---|---|---|---|
| Llama 3.1 8B Q8_0 | 3060 | 26 s | 8.8 GB | prefill 349 tok/s, decode 35.7 | correct |
| Crimson Cafe 12B Q4_K_M | 3060 | 25 s | 8.3 GB | prefill 117, decode 31.7 | correct |
| Unlimited-SVG | B70 | 19 s | 8.0 GB | prefill 1567, decode 275 | correct (SVG) |
| Unlimited-SVG | 3060 | 49 s (incl. a 15 s first picture) | 8.0 GB | prefill 347, decode 167 | correct (same SVG as the B70) |
| Qwen Image 2512 | B70 / 3060 | 14 s / 19 s | 19.6 / 7.3 GB | 512x512, 8 steps: 3.7 s / 29.5 s | 3060 matches the B70 |
| Qwen Image 2.1 | B70 / 3060 | 5.5 s / 12.9 s | 8.9 / 8.5 GB | 512x512, 8 steps: 3.4 s / 13.8 s | 3060 matches the B70 |
| LFM3 audio | B70 / 3060 | 5.4 s / 6.1 s | 2.6 / 2.5 GB | a 3 s sentence: speak 0.2 / 0.4 s, transcribe 0.1 / 0.2 s | heard back right |

(Image load is the first generation's time less the second's; the check compares the 3060's
picture with the B70's, PSNR >= 30 dB.)

Qwen3.8 and Qwen4 need more than the 3060's 12 GB even without experts (recorded as
`model_too_large`, not loaded). Kuno's text engine runs on the 3060 but its output is
wrong there, so those placements are unusable until that is fixed: the scheduler must
never use a placement whose check failed. Dense models' "no experts" run repeats the
default (no elastic memory); the benchmark can skip it once engines report whether they
have an expert cache.

## Deciding where a request runs

A request names a model. The scheduler marks some residents **protected**. Kuno never
guesses a client's plans from a reply's content; it only notes how the reply ended, which
it reports to the client anyway (`done_reason` / `finish_reason`).

1. **Tool-call window:** when a reply ends in a **tool call**, its model is protected for a
   short **window** (default **5 s**, configurable). A fast tool (the weather) finds the
   model still loaded, as if it had kept talking, so five lookups in one answer cost no
   swap. A reply that ends any other way (the model finished) gets **no** window: that is
   where another request may take the card.
2. **`keep_loaded`:** a request listing models protects them while it runs, and they get a
   fresh window when it ends, so the chat model's next turn finds them loaded. Nested tools
   (agents calling agents) keep the same model protected the same way.
3. **Release (a courtesy):** a client may end a window early, when it knows a tool will run
   long (a timer, a long render). It only saves a waiting request a few seconds; a client
   that never sends it costs others at most the window. Kuno cannot tell users apart, so
   any client may release.

So the longest anyone waits on an **idle** model is the window: a tool that runs for two
hours does not keep a card reserved, and nobody waits on a tool that never calls back.

A **busy** model keeps its card for as long as its work continues, without a time limit:
requests in flight, and new requests that arrive in its windows. A long research answer or
a coding agent working through tool calls is one continuous piece of work, and the user
decided (2026-12-05) that it may hold the card. Other requests **for the same model** run
on it in between (first come, first served on its lane); requests that need **another
model** on that card wait until the model's work ends with a reply that is not a tool call
(a harness that restarts the agent after each finished answer leaves that gap) or a window
passes unused. Priorities (below) are how something more important gets in sooner.

**Reload ahead.** When `keep_loaded` names a model that is not resident (it was released
or its window passed, and another request took its card), it means "this model is needed
again soon". The scheduler places the request's own model so it does not need that card if
a placement allows (the companion goes to the 3060), and queues the named model to reload
on its preferred card as soon as the residents in the way are idle and unprotected. The
reload overlaps the tool's work instead of following it. Requests that name the same model
collapse into one queued reload; when several clients name different models that need the
same card, the most recent request wins and the others load when asked, as today.

## Priorities

Each request has a **priority**: `low`, `normal` or `high`. A request without one is
`normal`: most clients (a coding harness, apps that do not know Kuno's API) send none.
Vashti sends `high` for a person's messages and `low` for background work with no
deadline (a "dream" pass, watching for deals).

- Waiting requests are admitted highest priority first, then first come, first served.
- Protection (windows, `keep_loaded`, a busy model's continuing work) holds only against
  requests of the **same or lower** priority. A higher-priority request that has no other
  placement does not wait for it.
- A higher-priority request that has nowhere to run **pauses** lower-priority requests in
  the way instead of waiting for them. A paused request is not cancelled, does not fail and
  keeps its connection: it is resumed automatically once the higher-priority work is done
  (its model reloaded if it was evicted), continuing from the token where it stopped, like
  Vashti's continue feature but inside Kuno. Same-priority requests never pause each other.

**Pausing and resuming (text, Kuno's own engines).** The paused request keeps its prompt
tokens, the tokens generated so far and its sampler state (seed, RNG position), in memory
only, never on disk. Its KV cache is kept in RAM if RAM allows, otherwise dropped and
rebuilt on resume by prefilling prompt + generated tokens. Resumed output is the same as if
it had never paused (same tokens, same sampler stream), as far as the engine is
deterministic. Models served through Ollama cannot be paused mid-reply: a
higher-priority request gives such a reply a **grace period** (default **10 s**,
configurable) to finish, then cancels it with an error (an `error` chunk on a stream, as
Ollama sends; an error status otherwise), and the client handles it or regenerates. Adding
native support for a model removes the problem. Images and video can pause between
denoising steps (keeping the latents) in a later phase; until then they finish first.

**Keeping a paused connection alive.** A paused stream must not look dead to its client:
- streaming requests get keep-alive output while paused: empty-content chunks on Ollama's
  NDJSON (`"content": ""`, `done: false`), SSE comment lines on the OpenAI endpoints; both
  are valid for clients and carry no text;
- for requests **without** a priority (the client likely does not know Kuno and may have a
  short timeout), Kuno first generates a small buffer of tokens ahead before yielding the
  card, then releases them slowly during the pause, so clients that time out on missing
  content (not only missing bytes) still see progress;
- non-streaming requests (`stream: false`): the response status and headers are already
  sent, and leading whitespace before the JSON body is valid JSON, so Kuno sends a space
  now and then while paused.

Then, in order, the first that works:

1. **Already resident** → run it. An expert model first takes its card back from idle
   models there (they park if they can, else unload; one only briefly protected is waited
   out), then grows its experts into whatever the card has free.
2. **A placement fits in free memory** → load it there.
3. **A placement fits after evicting unprotected residents** → evict the least valuable ones
   (least recently used, weighted by reload cost: dropping a 2 s model beats dropping a 50 s
   one) and load.
4. **Shrink protected residents' elastic memory** on the preferred card enough to fit →
   shrink, load.
5. **A slower placement on another device** that fits (steps 2-4 there): this is where a
   companion lands on the 3060.
6. **Wait** for the protected residents' work to end (a window passes, or a reply ends
   without a tool call), then evict → load on the preferred card. A higher-priority request
   pauses lower-priority work instead (above).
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
- Two large MoE models: the first parks (experts kept in RAM, giving RAM to the second as
  needed); switching back unparks it (GLM ~41 s, Qwen4 ~37 s, against ~60 s cold).
- Llama writing a long reply when a GLM request arrives: GLM waits (one request per GPU),
  meanwhile loading its experts into RAM; when Llama's reply ends, Llama unloads and GLM
  only places its GPU share (answers 11-23 s after Llama ends, against ~55-60 s).
- A quick tool: GLM answers with five weather lookups; each tool returns in 200 ms and
  GLM's next turn arrives within the window → no swap.
- Two people (the user's edge case, 2026-12-05): person A's GLM reply ends in a tool call
  whose tool uses another model; person B's Qwen request (same priority) arrives first.
  GLM is in its window, so B waits up to 5 s. If the tool's request arrives with
  `keep_loaded: [GLM]`, its model goes to the 3060 and GLM stays; B runs once GLM's answer
  ends without a tool call. If Vashti knew the tool was slow and released GLM, or the
  window passed, Qwen takes the B70; a later `keep_loaded: [GLM]` then queues GLM to reload
  once B's request finishes, so it loads while the tool runs.
- A coding harness (no priority, so `normal`) runs an agent on a coding model for hours.
  Another `normal` request for a different model on the B70 gets in when the agent's answer
  ends and the harness starts the next one. A person's message from Vashti (`high`) pauses
  the agent's request, runs, and the agent's request resumes where it stopped; the harness
  only sees a slow stretch of output.

## Running in parallel

Today one global admission slot serializes every request (except audio). The scheduler
replaces it with a **lane per device**: requests whose placements share no GPU run at the
same time; each GPU runs one job at a time, as now. A placement using RAM experts also takes
a CPU share; two RAM-heavy models never run together (RAM rules that out anyway). Queueing
limits and timeouts stay as they are, per lane.

## API

Ollama-compatible requests stay as they are. Additions (Kuno extensions; Ollama ignores
unknown fields, so clients that do not send them are unaffected):

- `keep_loaded`: the model names to protect while this request runs and for the window
  after it. A listed model that is not resident is reloaded ahead (above). Accepted on
  `/api/chat`, `/api/generate`, the OpenAI endpoints, `/kuno/v1/images/*`,
  `/kuno/v1/videos/generate`, vectorize and audio. Best effort: Kuno honours it when a
  placement allows, and never fails a request because of it.
- `priority`: `"low" | "normal" | "high"` (absent: `normal`), accepted on the same
  requests (above).
- `release`: model names whose window ends now (a courtesy), accepted on the same requests
  (so a user switching to Images can release the chat model in the image request itself)
  and alone as `POST /kuno/v1/models/release {"models": [...]}` (a client starting a long
  tool). It never interrupts a running request and never unloads anything by itself.
- `keep_alive` (Ollama's) keeps its meaning: how long a model may stay idle before it is
  unloaded; `0` unloads it after the request.
- `/api/ps` reports each resident's device(s) and `size_vram`, as Ollama does.
- `/kuno/v1/capabilities` gains `scheduling: {"keep_loaded": true, "release": true, "priority": true}` so Vashti can detect it.

Vashti's side (Codex, via the coordination guide): send `keep_loaded: [<chat model>]` on
requests it makes on the chat model's behalf (tool calls that run another model);
release the chat model when it starts a tool it knows is slow; `priority: "high"` for a
person's requests and `"low"` for background work. All optional: without them Kuno's window
still bounds every wait on an idle model to seconds.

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

1. **Measure (benchmark):** Kuno measures every model on every GPU of the host it runs
   on; nothing about card speed, size or load times is written into Kuno (other hosts have
   other cards). `kuno benchmark [--model NAME] [--device PCI]` (root; the service's
   control endpoint `POST /kuno/v1/benchmark`) holds admission, unloads everything, and
   for each model and GPU runs: the engine's default expert cache from a cold page cache
   (then a warm restart), and with no expert cache (the model's fixed GPU memory, which may
   fit a smaller card). Each run records load time cold and warm, GPU memory and RAM held,
   prompt and generation speed, and whether the output is right (the prompt is a counting
   sequence; a model must continue it, which also catches a card that corrupts weights).
   Results go to `benchmarks.json` in the state directory, numbers only, keyed by the
   model's files, the device and the Kuno version. Later the scheduler benchmarks a new
   model by itself as low-priority work when the GPUs are idle.
2. **Catalog + scheduler core:** model entries, residents, the decision procedure above with
   eviction only (steps 1-3, 6); replace `evict_natives_except` and the pool's
   stop-everything calls. Behaviour on one card matches today; tests drive it with
   synthetic devices.
   *Built (2026-12-05):* `apps/kuno/src/scheduler.rs` (the decision, pure, with tests on
   synthetic devices) and `Gateway::make_room`, which replaces the stop-everything calls
   for native text models, vectorize and pictures. What it does now:
   - a model measured on its GPU (`benchmarks.json`, the engine's defaults, same files)
     loads beside what is there when the GPU's free memory, less a 1 GiB margin, and the
     host's available RAM, less 2 GiB, hold it; else the residents cheapest to lose (quick
     to reload, long idle) are stopped until it fits. On the B70, Llama 8B, Crimson Cafe
     12B and Unlimited-SVG stay loaded together (~24 GB); Qwen4 stops all three; Llama
     after Qwen4 stops Qwen4;
   - a model never measured on its GPU (or whose files changed), and every picture (its
     memory grows with the size; not measured yet), stops every other resident, except
     Ollama's workers on other GPUs: Kuno's behaviour before the scheduler;
   - a resident of unknown memory (the image worker, Ollama's workers) is stopped whenever
     a load needs its GPU, or RAM;
   - Ollama's own loaded models (outside Kuno's workers) are unloaded before any load, as
     before.
   Requests forwarded to Ollama keep their old path (every native model stopped; the pool
   places them), and the global admission lease still runs one request at a time, so
   waiting on busy residents (step 6) only matters once lanes exist (phase 3).
   Known limit: footprints are what a model holds after a short reply, not its peak (an
   SVG job's picture encoding, a long context), hence the margin.
3. **Second card and protection:** placements on the 3060, the tool-call window,
   `keep_loaded`, `release` and priority ordering (steps 5 and the companion examples);
   per-device lanes.
   *Built (2026-12-05):* `apps/kuno/src/admission.rs` (lanes) and the gateway's
   placement, protection table and reload-ahead. What it does now:
   - **Lanes.** Admission is per GPU: a request holds the GPUs it runs on (and those it
     stops a model on), so requests on different GPUs run together. Waiters go by priority,
     then arrival; a better-ranked waiter reserves the GPUs it waits for. Pictures, video,
     models never measured, unloads and requests forwarded to Ollama hold every GPU, as
     before, and wait while a model protected against them is loaded.
   - **Placement.** Where the model is loaded; else its configured GPU (stopping what is
     not busy or protected); else another GPU the benchmark verified it on
     (`output_correct`), fastest decode first, through `benchmark::on_device`.
   - **Protection** holds against requests of the same or lower priority: a model in use;
     a request's `keep_loaded` models while it runs and for `tool_window_seconds` (5)
     after; a reply that ended in a tool call (the response decides; until it does, a 2 s
     grace keeps the GPU from changing hands). `release` (field or
     `POST /kuno/v1/models/release`) ends windows. A kept model that is not loaded is
     reloaded ahead on its configured GPU, and the request goes elsewhere if it can.
   - Loads under way count against free memory until done.
   On-host (dev gateway, both cards): a long Qwen4 reply on the B70 and a Llama request
   ran together, Llama loading on the 3060; Crimson right after a Qwen4 tool call went to
   the 3060; after a plain Qwen4 reply Llama took the B70 (8 s); a vectorize request with
   `keep_loaded: [Qwen4]` ran on the 3060 while Qwen4 reloaded on the B70; after a tool
   call, `release` let Llama take the B70 at once.
   Not yet: a higher-priority request does not interrupt a running one (phase 4).
   *Host memory safeguards (2026-12-05),* so Kuno is safe on any host, not just this one
   (memory a GPU driver pins in RAM cannot be reclaimed: running short freezes the host):
   `kuno_image::host_memory` gives one answer to engines and scheduler: available memory
   less a reserve scaled to the host (a tenth, 4-12 GiB), within every cgroup limit
   (clean page cache counted free). MoE engines check the whole model before loading,
   then each bank and 1 GiB piece, and stop on memory stalls (PSI `full avg10` >= 10%).
   A model larger than the host could ever hold fails fast with
   `native_model_too_large_for_host` (benchmark outcome too). Tested: in a 48 GB cgroup,
   Qwen4 and GLM were refused in ~15 s (peak 3-11 GiB) and Llama still ran; GLM's
   benchmark at full size (113 GB cap) loaded with 18 GB still available and stalls under
   4%, and its no-expert-cache run was refused cleanly.
4. **Pause and resume** for Kuno's text engines: priority preemption, keep-alive output,
   the token buffer for requests without a priority.
   *Built (2026-12-05):* a request waiting for a GPU that a lower-priority request holds
   asks it to yield (`admission::Yield`; same priorities never). A native text reply
   (Kuno's engines and taken-over models without the tools fallback) pauses: the gateway
   sends the worker SIGUSR1 (ignored until it is ready; resent every 0.5 s while a load or
   prompt is under way) and the worker ends the reply after its current token, as done.
   The gateway gives the GPU up cleanly, sends an empty chunk every 5 s on streams, waits
   its turn again at the request's priority (another GPU or a reload as the scheduler
   decides), then continues with the prompt plus the text so far as a continuation (the
   worker's prompt cache makes that cheap when the model stayed loaded), with the
   remaining `num_predict` and summed metrics. Text and state stay in memory only.
   On host: a low Qwen4 story paused when a high Qwen3.8 request needed the B70, got
   11-12 keep-alive chunks, resumed after Qwen4 reloaded and finished its 300 tokens; the
   seam is seamless, and the resumed text matched an uninterrupted run as far as two
   uninterrupted runs match each other.
   Replies forwarded to a managed Ollama worker get `ollama_grace_seconds` (10), then end
   with the stream's own error line (`{"error":"kuno_preempted"}` on NDJSON, an SSE `data:`
   error on OpenAI streams; other bodies just end) and the worker is stopped, as for an
   interrupted reply: clean, no recovery. On the service a low LFM3 stream ended 10 s after
   a high Qwen3.8 request asked, which then ran; LFM3 answered again afterwards.
   Not yet: pictures finish first; an opaque (unmanaged) upstream finishes; requests
   with the taken-over tools fallback finish first; non-streaming requests get no
   keep-alive bytes; no token buffer for requests without a priority.
5. **Elastic shrink and grow** for the MoE engines (step 4).
   Built for Qwen4 and Qwen3.8 (2026-12-06): the engine re-places its routed experts on
   the GPU in any budget from their copies in host RAM, most used lately first
   (`Qwen4Exp::resize_experts`; shrinking takes 0.1-0.4 s, growing 24 GiB back 2.6 s against
   a 56 s cold load). The gateway asks an idle worker to free N bytes (the worker protocol's
   `FLAG_FREE` request; the worker answers `FREED` with what it freed). The scheduler plans
   `Shrink` before `Evict`: when RAM is not short and the idle shrinkable residents on the
   GPU cover its shortfall, the least valued give what is needed and stay loaded. What a
   model can give is measured, not assumed: its benchmark's VRAM with the defaults less
   that with no experts on the GPU (Qwen4 17 GiB, Qwen3.8 18 GiB). A worker that gives
   less than asked, or refuses, is stopped instead in the next round. The worker takes
   memory back at its next request when the GPU has room (at least 1 GiB, or a tenth of
   its size at load), while that request holds the GPU, so no load races it.
   Checked: after shrinking to 0 and growing back, every expert record matches the file and
   greedy replies match the loaded model token for token (`expert_resize` example); on the
   dev gateway, idle Qwen4 freed 8 GiB for Llama on the B70 (both stayed loaded, Qwen4's
   reply beside Llama unchanged) and grew back once Llama left.
   Found on the way, older than this: extras restored after hybrid or prefetched batches
   were copied on the copy engine and only its fence waited for, which does not make the
   writes visible to later compute passes; replies after some prompts ran stale experts.
   Those restores now copy on the compute queue (`Gpu::copy_regions`).
   GLM (2026-12-06): its device experts have no host copy, and host memory is full, so
   shrinking moves the least used device experts into the host slots of the least used
   host experts, which are left in the model file (`Glm::shrink_experts`; host memory stays
   as it is). The host computes those from the file's mapping (the kernel reads their pages
   as they are touched); prompts read hybrid instead of streamed meanwhile (streaming copies
   from host memory). `regrow` brings the most used host experts back to the device (first
   as many per block as it has in the file), then a thread reads the file's experts into
   the host slots that frees; what the device did not take back (its reserve) gets new host
   memory, if the host has it. Measured on the B70: 8 GiB freed in 0.9 s, everything the
   banks' own slots hold (14.8 GiB) in 1.5 s; regrow 1-1.7 s, the file's experts back in
   12-19 s in the background; decode 8.6 tok/s with 6 GiB of experts on the device; every
   record checks against the file after each step (`glm_resize` example). GLM's greedy
   replies vary from run to run anyway (host and device compute an expert with different
   rounding, and trades move them), so text is compared against reruns without a resize.
   The benchmark now measures what an engine frees when asked for everything
   (`freeable_bytes`), how long that takes (`shrink_s`) and the next short reply
   (`regrow_reply_s`, checked); the gateway prefers that figure (GLM cannot run without
   experts on the device: too large for host memory). Dev gateway: idle GLM freed 8 GiB
   for Llama on the B70, both stayed loaded, GLM grew back once Llama left.
   Parking (2026-12-06): asked for more than its experts hold, a GLM or Qwen worker parks:
   its device experts move to host memory (GLM's into the slots of its coldest host
   experts, which drop to the file), the engine goes, the banks stay; it answers PARKED.
   Its next request is planned as a load on its GPU needing no new RAM; the worker rebuilds
   the engine around the kept banks (dense weights from the file). Service benchmarks:
   GLM parks 28 GB in 1.45 s, unpark plus a first reply 16.9 s (warm load 61 s); Qwen4
   26 GB, 0.12 s, 10.0 s (55 s); Qwen3.8 26 GB, 0.14 s, 10.8 s (29 s). Service scenario:
   GLM shrank 8 GiB for Llama, parked for Crimson (all three loaded), and was back 23 s
   after its next request (Llama and Crimson stopped), decoding 12-17 tok/s while its
   dropped experts were read back (the restore threads wait while GLM computes and read
   between replies: running alongside, they halved GLM's decode).
   RAM (2026-12-06): short of host memory, the scheduler asks models that park to give it
   before stopping any. A parked model drops its least used experts to the file and lets
   go of whole arena chunks (about 1 GiB; a bank's last chunk is made anew at the size it
   keeps), keeping the most used half of what its GPU held. Benchmarks record what it can
   give (ram_freeable_bytes) and the GPU memory it runs in with its experts given up
   (min_vram_bytes): such a model loads in less than its measured GPU memory. Qwen reads
   dropped experts back while unparking (it needs that RAM back first); GLM computes them
   from the file and reads them back as RAM allows, and a returning model asks others for
   the RAM it gave only where they can give it without unloading. Service scenario (GLM
   resident, Qwen4, GLM, Qwen4): nothing unloads; GLM gave 56 GB and Qwen4 51 GB; but each
   switch re-reads ~50 GB from disk (first replies 60-77 s, like reloads), and GLM decodes
   at 3.5 tok/s until its restore (which waits while it replies) finishes.
   Policy (2026-12-06, measured): the scheduler does not ask for RAM this way; a model
   short of host memory unloads the other. 16 mixed requests (short and long prompts and
   answers) alternating GLM and Qwen4, twice per policy, total output tokens over total
   time from send to last token: unloading 3.21 tok/s (1827 s, longest wait 105 s);
   keeping both with RAM given back to the returning model 2.31 (2535 s, 254 s); keeping
   both without 2.75 (2123 s, 256 s). A GLM computing dropped experts from the file took
   190-250 s on a 2.4k-token prompt (77 s reloaded). Workers keep the ability (FLAG_FREE_RAM)
   and benchmarks still record ram_freeable_bytes, should a pairing make it worth it.
   *Superseded (2026-12-09):* giving RAM became cheap (whole least-used arena chunks, no
   copying: 62 GB in under 1 s) and reading it back fast (direct positional reads, all
   banks in parallel: 63 GB in 32 s), so sharing is the default again: the same 16-request
   mix took 735 s (4.00 tok/s, longest wait 92 s) against 907 s unloading (3.24, 103 s).
   GLM's blocks and unpark place in parallel since 2026-12-10 (unpark 26 -> 15.8 s).
   **Squeeze or unload, and loading while waiting (2026-12-11/12).** The user's policy: a
   request already running keeps its speed (a newcomer for another model never slows it);
   an idle model gives way at once (no waiting period); a model requested alone gets the
   card.
   - *Idle residents go rather than a model loading in less beside them.* A model that can
     load in less GPU memory (its expert cache smaller) does so only for what busy or
     protected residents hold; idle ones that can give memory up do, and the rest unload.
     Live: GLM asked with Llama idle on the B70 stopped Llama and loaded whole (54 s).
   - *Loading parked while waiting.* Each GPU runs one request at a time, so a model asked
     for while its GPU runs another's request waits. Meanwhile, if the host has the RAM a
     load holds there (nothing is stopped or asked for it), the gateway starts its worker
     parked (`KUNO_LLM_PRELOAD`: GLM loads every expert but the GPU's share into host
     memory, sized so the host part stays within what a load holds, since device-visible
     host memory is capped by the driver; Qwen4 loads every expert into host memory). When
     the GPU frees, the request only unparks. Live, with Llama writing a 50 s reply: GLM
     answered 11-23 s after Llama ended (cold 54-62 s), Qwen4 15.4 s (cold 59.6 s). A failed
     preload is tried again only once the host has more memory free than when it failed;
     an engine that cannot load parked answers `native_preload_unsupported` and is not
     tried again.
   - *Brief protection waited out.* A model only protected for a few more seconds (the
     2 s grace after a reply, a tool window) is waited for instead of loading beside it in
     less memory, then it gives way as an idle one.
   - *Growing back.* Expert caches take whatever their GPU has free before each request
     (as a load places them), with no cap at the size they loaded in. A request for one
     first has idle models on its GPU leave: those that can park park, the rest unload;
     busy or kept ones stay and it runs in what it has. Live: Llama squeezed Qwen4 by 8 GB;
     Qwen4's next request stopped the idle Llama and grew. GLM loaded beside a kept Llama
     decoded 8.6-10.3 tok/s; asked right after a Llama reply, it waited out the grace,
     stopped Llama and grew: 12.9-13.6 tok/s.
   - *Squeezed loads fit the host.* A model loading in less GPU memory than measured
     (beside a `keep_loaded` model) gets the host budget a load alone holds
     (`KUNO_LLM_HOST_BUDGET`); GLM then loads parked within it and unparks. Before, the
     extra experts went to device-visible host memory past the driver's cap and the load
     failed (`gpu_memory`). Live: GLM beside a kept Llama loaded in 64 s.
   Failed loads and unparks log the engine's own code (`native_load_failed
   engine_code=...`, an identifier only).
6. **Images on the 3060:** upload verification in the image engine first, then the
   streamed-weights placement; pausing images and video between steps.
7. Coordination entry and Vashti integration (Codex), then install.
8. Later: `kuno pull` into the catalog, and the Ollama fallback.
9. Later: other hosts as devices (below).

Each phase is installed only after on-host acceptance (switch times, companion cases,
images, video, audio), as with earlier versions.

## Later: quantize on load (one file, several sizes)

The user's idea (2026-12-05): keep one high-precision copy of a model (e.g. Qwen4 BF16) and
make smaller quantizations from it when loading, so one download gives several sizes: a
small one for speed or a small card, the full one for quality.

- **How:** Kuno reads the BF16 tensors and quantizes while loading: on the GPU for the
  weights the GPU holds (fast; the upload is the same), on the CPU in parallel for experts
  kept in RAM. Formats with a simple recipe come first (Q8_0, Q6_K, Q5_K, Q4_K); i-quants
  (IQ3_S, IQ2) need a search per block and an importance matrix, so they come later if at all.
- **Cost:** a load reads the full BF16 file (Qwen4: 111 GB, the same read as today), plus
  the quantization (seconds on the GPU; tens of seconds on 16 CPU cores for RAM experts).
  The benchmark measures each.
- **Gain:** RAM and VRAM drop with the size (Qwen4's RAM experts: ~64 GB at BF16, ~18 GB at
  Q4_K), and decode, bound by memory bandwidth, speeds up roughly in proportion. A Q4 model
  might leave room for a second model in RAM, or fit a smaller card.
- **Quality:** the same as the usual quantization of that type without an importance
  matrix; an importance matrix (small, computed once per model) can be added for the K-quants.
- **Scheduler:** each size is another placement of the model (its own memory, load time and
  speed from the benchmark); a request may name a size, else the scheduler picks the best
  that fits. Optionally a size used often can be cached on disk, if the user wants the
  space traded for load time.
- **Limit:** it needs a high-precision source; Qwen3.8 IQ3_S and GLM IQ3_XXS cannot be
  made larger.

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

- Protection window: **5 s**, after a reply that ends in a tool call (revised 2026-12-05;
  replies that end otherwise get none).
- Keep a **VRAM reserve on the 3060** for the display.
- **Build images on the 3060** (phase 5), including upload verification: smaller image
  models are coming that suit it.
- A mesh of the user's hosts is a later goal; design for it, do not build it yet.
- (2026-12-05) Kuno does not guess from reply content; it only uses how a reply ended
  (tool call or not). No long holds: a model idle after a tool call is protected for at
  most the window; clients may release early. `keep_loaded` naming an evicted model queues
  its reload. `keep_loaded: []` waives nothing.
- (2026-12-05) No time budget: a busy model (long research answer, coding agent) may hold
  its card as long as its work continues. Same-model requests share it; other models wait
  for a reply that ends without a tool call. A count of follow-ups and a waiter's time
  budget were both rejected.
- (2026-12-05) Priorities low/normal/high (absent = normal). Higher pauses lower when it has
  nowhere to run; the paused request resumes automatically on the same connection, kept
  alive by empty chunks, and by a slow trickle of pre-generated tokens for requests without
  a priority. Ollama-served replies cannot pause: cancelled with an error after a 10 s grace.
