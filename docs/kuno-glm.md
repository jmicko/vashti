# Kuno GLM: GLM 5.3 Flash on Kuno's Own Engine

Kuno serves Z.ai's GLM 5.3 Flash (320B total, ~18B active per token; unsloth's
`UD-IQ3_XXS` GGUF, 120 GB) with its own Rust engine on the B70 (Vulkan) and the CPU. No
Ollama, no llama.cpp. Code: `crates/kuno-glm` (engine), `apps/kuno/src/glm.rs` (worker,
config), `apps/kuno/src/native_chat.rs` (`render_glm`, GLM tool calls).

## Install

```sh
sudo kuno configure-glm --models /media/jmicko/faststore/kuno-models/glm-5.3-flash/UD-IQ3_XXS [--gpu 0000:2d:00.0] [--context 32768] [--yes]
```

The directory holds the four `GLM-5.3-Flash-UD-IQ3_XXS-0000N-of-00004.gguf` shards
(`unsloth/GLM-5.3-Flash-GGUF` at `a38483c8`; `PINS.txt` lists their sha256). The service
sees it read-only at `/var/lib/kuno/glm-models` (a bind mount in its unit). The section
needs the managed pool. `kuno configure-glm --disable` removes it.

`--funky <share>` also offers `kuno-glm-5.3-flash:iq3_xxs-funky`: the same loaded model,
not exact. An expert the router chose that the CPU would compute (it is not on the GPU) is
left out when its weight is below `share` of the token's chosen weights; the GPU's experts
always run. The worker switches per request (state computed with another setting is not
reused), so both names share one load. Measured 2026-12-07 (B70, 5 prompts: story, code,
arithmetic, explanation, list; 160 tokens each fed back from the exact answer; next-token
agreement with it, then free-running decode with 2 drafts):

| share | agreement | in exact top 5 | host runs left out | decode tok/s |
|---|---|---|---|---|
| 0 (exact) | 97.8% (run-to-run floor) | 100% | 0% | 11.8 |
| 0.05 | 96.2% | 100% | 9% | 12.3 |
| 0.10 | 95.4% | 100% | 56% | 18.5 |
| 0.15 | 89.1% | 99.6% | 78% | 24.3 |
| 0.25 | 76.0% | 94.9% | 93% | 29.3 (repeats words) |
| 1 | 52.8% | 78.9% | 100% | 35.4 (breaks down) |

At 0.10-0.15 the text stays coherent but differs from the exact model's (other names,
other phrasing); at 0.25 and above it loops. Tool: `kuno-llm` example `glm_skip`.

## API

The model is a native text model like the configured `native_text` one: the name
`kuno-glm-5.3-flash:iq3_xxs` appears in `/api/tags` and `/v1/models`
(`"kuno_backend": "rust-vulkan"`, family `glm5next`), `/api/show` describes it, and
`/api/ps` lists it while it is loaded. `/api/chat` and `/api/generate` take the same fields
and options as the other native model (`native_text::prepare`):

- `think`: `false`/absent (no reasoning), `true` or `"high"` (reasoning effort Max),
  `"medium"` (High), `"low"` (Low). Reasoning comes back as `message.thinking` (or
  `thinking` for generate), apart from the content, streamed as it is produced.
- `tools` and `tool` messages: GLM's own call format, parsed into Ollama's `tool_calls`
  (arguments typed by the tool's schema). Earlier assistant turns may carry `thinking`.
- Options: `temperature` (default 1.0), `top_p` (0.95), `top_k` (40, at most 64), `min_p`,
  `seed`, `num_predict` (1024), `num_ctx` (up to the configured context, default 32768).
  `temperature: 0` is greedy.
- `keep_alive: 0` unloads it. Images, `format` and `suffix` are refused with
  `native_request_feature_unsupported` (or `native_images_unsupported`).

## Continuing a reply

A chat whose last message is the assistant's continues that message instead of starting a
new turn (Ollama has no such feature). Send the conversation as it should stand, with the
reply as far as it should be kept, possibly edited or cut short:

```json
{"model": "kuno-glm-5.3-flash:iq3_xxs", "think": true, "messages": [
  {"role": "user", "content": "Tell me a story."},
  {"role": "assistant", "thinking": "A short tale.", "content": "Once upon a ti"}]}
```

- The response carries only the continuation (append it to the message as sent).
- The reply is rendered open, exactly as given (not trimmed). If it has reasoning and no
  content yet, it continues inside the reasoning (`thinking` first, then the content).
- Its first token may not end the reply (a reply that had stopped continues).
- A reply cut mid-word ("Once upon a ti") is healed: its last token is decided again
  among those that complete it ("time"), and only what follows the text sent comes back.
- A last message with `tool_calls` cannot be continued (`native_continuation_unsupported`).
- Which models do this: those whose `/api/show` `capabilities` include `continuation`
  (Kuno's native models and the Ollama models Kuno serves itself, since v18). Other models
  are Ollama's: what a trailing assistant message does there depends on their template.
- For a model Kuno took over from Ollama, the model's own chat template renders the reply
  open (reasoning is not sent to those models); an empty last reply starts afresh.

The worker reuses its state only where it matches the request token for token: the live
state when the request extends exactly what it holds (continuing straight after a reply),
else the longest of its three saved points (the ends of recent prompts) that the request
extends and that its caches still hold, else it reads the request from the start. An
edited, shorter reply is therefore never continued from the longer state. `prompt_eval_count`
is the number of tokens read for the request (as Ollama counts a cached prefix).

## Behavior

- **Residency.** The worker needs most of the B70's memory and about 90 GB of RAM (the
  experts the B70 does not hold). Before it runs, the gateway stops image/video work and
  the managed Ollama workers, and the other native model; any other model's request stops
  it. It also stops after five idle minutes, so the RAM returns.
- **Load.** The engine is ready in about 10 s; the first request then reads every block's
  experts (about 50 s from a warm page cache, longer cold), shown as `load_duration`.
- **Speed.** About 13-15 tokens/s generating (two tokens drafted per step with the model's
  NextN block and checked together). A prompt of up to ~160 new tokens is read in small
  batches (~30 ms/token after ~1.3 s); longer prompts in batches of up to 2048 tokens
  (about 100-140 tokens/s, at least ~6-8 s per batch).
- **Conversations.** The worker keeps the sequence's state and saved points at the ends of
  its last three prompts (in device memory only). A request whose rendered prompt starts
  with one of them (a chat's next turn, with the earlier turns unchanged) reads only the
  new part (see Continuing a reply for the exact rule).
- **Seeds.** A seed fixes the sampler's random draws, but the experts move between the B70
  and the CPU as their use changes, and the two compute in slightly different precision,
  so the same seed can give slightly different text.
- **Memory** (`kuno_image::host_memory`, the same for every engine and the scheduler).
  Before anything loads, the worker checks the whole model's RAM against what may be
  taken: the kernel's available memory less a reserve for the rest of the system (a tenth
  of its memory, 4 to 12 GiB), within every cgroup limit of the service. It checks again
  before each block and each 1 GiB piece, and stops when the kernel reports processes
  stalled on memory (`full avg10` of 10% or more). Short now: `native_memory_busy` (503,
  retryable). More than this host could hold with nothing else loaded (its memory less
  the reserve, or a cgroup limit): `native_model_too_large_for_host` (500, as Ollama
  answers a model larger than memory), in seconds and before the big allocations. The unit caps the service at 90%
  of RAM (`MemoryMax`), so a shortage kills inside Kuno rather than freezing the desktop.
- **Privacy.** Content never reaches argv, logs or disk; the worker runs with core dumps
  off, no swap, and no writable filesystem (as the other workers). Expert-use counts that
  steer the placement are kept in memory only.

Errors are Ollama's `{"error": code}`: `native_context_exceeded` (prompt plus `num_predict`
over the context, 400), `native_load_failed`, `native_gpu_memory_busy`,
`native_memory_busy`, `native_worker_failed` (503, retryable; the next request starts a
fresh worker).
