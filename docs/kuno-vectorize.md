# Kuno picture to SVG (vectorize)

Kuno turns a picture into an SVG on its own engine on the B70. The model reads one picture
and writes SVG source token by token; Kuno streams it as it is written.

Each model is a **workflow**, chosen by the request's `workflow` field, the same way images
work. Discovery lists every workflow with its own state, canvas and output limits. Today there
is one: `unlimited-svg/v1`, Baidu's [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)
(MIT; revision `b6398465`). A later model is a new workflow on the same route.

Kuno takes any sampling values the model can run and sets no product limits. Clients choose
their own settings, size limits, and crops. Kuno reports where the picture sits on the
model's canvas.

## Model and engine: `unlimited-svg/v1`

- Vision: DeepSeek-OCR's DeepEncoder (SAM ViT-B with windowed and global attention, its
  neck, CLIP-L and a projector) on one 2048x2048 canvas, giving 1057 image tokens.
- Language: a DeepSeek-V2 mixture of experts (12 layers; 64 experts, 6 used plus 2 shared;
  about 0.5B parameters active of 3.3B).
- Weights: the published BF16 values, unchanged. `kuno svg-import <model dir> <out.gguf>`
  only repacks them into Kuno's model format (renamed, experts stacked, tokenizer in the
  metadata). It takes about 3 seconds and writes a 6.7 GB file.
- Accuracy: checked against an f32 CPU run of Baidu's code.
  - Kuno's greedy choice matched the f32 reference at every step of two test runs (192 and
    487 tokens). Baidu's own BF16 CUDA run differs from f32 at 4 and 28 of those steps.
  - Picture preparation is byte-identical to Pillow's.
- Speed (B70, greedy):
  - The first text arrives after about 3 s (encoder 2.2 s, prompt 0.7 s).
  - Decoding runs at about 270 tokens/s for short replies and 220 tokens/s at 10K tokens.
  - A diagram (486 tokens) takes 4.7 s in total.
  - A detailed photo (11,527 tokens) takes 55 s. Baidu's recipe took 462 s for it on an
    RTX 3060.
  - Starting the worker adds about 11 s on first use, or after it was stopped.
- Memory: about 10 GB of B70 memory. Like the other native models, it holds the B70 alone:
  - Before it runs, Kuno stops the other native text models and the image worker.
  - It is stopped when another model runs, or after five idle minutes.
- Privacy: nothing is logged or written. The picture and the SVG exist only in the request's
  memory and the worker's. A client that disconnects stops the worker.

## Discovery

`GET /kuno/v1/capabilities` has a `vectorize` section. It is absent on older Kuno; treat
absence as unsupported.

```json
"vectorize": {
  "api_version": 1,
  "access": "trusted_lan",
  "state": "ready",
  "path": "/kuno/v1/images/vectorize",
  "workflows": [
    {
      "id": "unlimited-svg/v1",
      "state": "ready",
      "canvas": 2048,
      "max_outputs": 31600,
      "default_outputs": 30000
    }
  ],
  "max_request_bytes": 50331648,
  "max_image_bytes": 33554432,
  "max_image_side": 16384
}
```

The request and picture limits apply to every workflow. Each workflow has:
- `state`: `ready`; `unavailable`, with `reason` `vectorize_model_unavailable` when its model
  file is missing; or `disabled`, when this host has no model configured for it.
- `canvas`: the side of the model's square canvas, in pixels.
- `max_outputs` and `default_outputs`: the range and default of the request's `max_tokens`.

The section's `state` is `ready` when any workflow is ready. It is `unavailable` (with the
first unavailable workflow's `reason`) when workflows are configured but none is ready, and
`disabled` when none is configured. Offer only workflows whose own `state` is `ready`.

## Request

`POST /kuno/v1/images/vectorize` with `Content-Type: application/json`, keyless like images:

```json
{
  "workflow": "unlimited-svg/v1",
  "image": "<base64 PNG, JPEG, WebP, GIF or BMP>",
  "temperature": 0.2,
  "top_p": 1.0,
  "top_k": 0,
  "min_p": 0.0,
  "seed": "42",
  "max_tokens": 30000
}
```

Only `workflow` and `image` are required.

| Field | Default | Accepted values |
| --- | --- | --- |
| `temperature` | `0`, Baidu's recipe: always the most probable token | any finite value ≥ 0 |
| `top_p` | `1` | (0, 1] |
| `top_k` | `0`, no limit | any value ≥ 0 |
| `min_p` | `0` | [0, 1] |
| `seed` | a fresh seed | decimal, 0 to 9223372036854775807 |
| `max_tokens` | the workflow's `default_outputs` (30000) | 1 to its `max_outputs` (31600) |

- With `temperature` 0, the same picture always gives the same SVG on the same Kuno.
- Even with `top_k` 0, Kuno samples only among the 64 most probable tokens.
- `seed` matters only when sampling.
- Long, detailed pictures can need more than 10K tokens.
- Unknown fields are rejected.

Picture limits:
- At most 32 MiB decoded, with sides of at most 16384.
- Kuno turns the picture upright by its EXIF orientation and flattens transparency onto
  white.
- Kuno fits the picture into the canvas with its aspect ratio kept, centers it, and pads the
  rest with gray (127). This is Baidu's recipe.

Errors before streaming use the usual non-2xx `{"error": code}` responses:

| Code | Status | Cause |
| --- | --- | --- |
| `unsupported_vectorize_workflow` | 400 | a `workflow` this Kuno does not know |
| `vectorize_request_invalid` | 400 | malformed JSON or unknown fields |
| `vectorize_image_invalid` | 400 | missing, not base64, too large or not a picture |
| `vectorize_sampling_invalid` | 400 | a sampling value out of range |
| `vectorize_max_tokens_invalid` | 400 | `max_tokens` out of range |
| `vectorize_seed_invalid` | 400 | `seed` out of range |
| `vectorize_request_too_large` | 413 | request body over `max_request_bytes` |
| `image_content_type_required` | 415 | the request is not `application/json` |
| `vectorize_not_configured` | 503 | no model configured for the workflow on this host |
| admission codes | 503 | the queue is full or paused |

## Streamed response

HTTP 200, `application/x-ndjson`, `Cache-Control: no-store`, `X-Accel-Buffering: no`:

```json
{"type":"started","canvas":{"width":2048,"height":2048},"content":{"x":0,"y":342,"width":2048,"height":1365}}
{"type":"text","text":"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1024\" height=\"1024\" viewBox=\"0 0 1024 1024\">\n"}
{"type":"text","text":"  <g id=\"background\">"}
{"type":"result","mime_type":"image/svg+xml","svg":"<svg ...>...</svg>","complete":true,"tokens":486,"canvas":{"width":2048,"height":2048},"content":{"x":0,"y":342,"width":2048,"height":1365},"prompt_ms":690,"generate_ms":1786,"total_ms":4680}
```

- `started` comes at once. `content` is where the picture sits on the canvas, in canvas
  pixels.
- `text` events carry the SVG as it is decided: append them in order. There may be many
  short pieces.
- The terminal event is exactly one `result` or `error` (`{"type":"error","code":...}`), then
  EOF. EOF without one means delivery was interrupted, not that the job succeeded.
- `result.svg` is the whole text, the same as the `text` events joined. `complete` is false
  when `max_tokens` ran out first; the SVG is then cut off and usually not valid XML.
- `prompt_ms` is the model reading its prompt (the 1057 picture tokens and the instruction;
  about 0.7 s). `generate_ms` is the writing that follows. `total_ms` is the whole job and
  also covers encoding the picture (about 2.2 s) and starting the worker when it was not
  running (about 11 s).
- Closing the response stops generation and the worker. The next request starts a fresh
  worker, adding about 11 s.
- A request for another workflow than the worker holds also starts a fresh worker.
- Errors in the stream:
  - `vectorize_image_invalid`: the picture could not be decoded after all.
  - `native_gpu_memory_busy`: the B70 had no room.
  - `native_worker_*`: worker failures. Kuno replaces the worker, so the next request runs
    normally.

### Canvas, padding and cropping

The model draws the whole canvas, including the gray padding as a gray (often darker) band or
background. The SVG's `viewBox` spans the canvas; Unlimited-SVG writes `0 0 1024 1024`. To keep
only the picture, map the content box into the viewBox:

```
s = viewBox.width / canvas.width          (here 1024 / 2048 = 0.5)
viewBox' = (viewBox.x + content.x * s, viewBox.y + content.y * s,
            content.width * s, content.height * s)
```

Set `width`/`height` to match the new aspect ratio, or remove them. Shapes outside the new
viewBox stay in the file but are not shown. A square picture fills the whole canvas, so
there is nothing to crop.

### Rendering safely

The output is model-written SVG. Treat it as untrusted markup:
- Before rendering it inline, remove scripts, event handler attributes (`on*`),
  `foreignObject`, and external references (`href`/`xlink:href` to anything but `#...`, CSS
  `url(...)` to anything but `#...`, `@import`).
- Alternatively, render it in an `<img>` from a blob URL, where scripts never run.

## Configuration and installation

Each workflow the host offers gets a model:

```
kuno configure-vectorize --workflow unlimited-svg/v1 --model /path/unlimited-svg-bf16.gguf [--gpu 0000:2d:00.0] [--yes]
kuno configure-vectorize --workflow unlimited-svg/v1 --disable [--yes]   # remove that workflow
kuno configure-vectorize --disable [--yes]                               # remove all
```

This writes, in `/etc/kuno/config.json`:

```json
"vectorize": {
  "workflows": {
    "unlimited-svg/v1": {
      "model": "/media/jmicko/faststore/kuno-models/unlimited-svg/unlimited-svg-bf16.gguf",
      "pci_address": "0000:2d:00.0"
    }
  }
}
```

Each model's directory is bound read-only into the service. The `vectorize` configuration
needs the managed pool, like the other native models. The Unlimited-SVG model file is made
once from the published repository with `kuno svg-import <Unlimited-SVG dir> <out.gguf>`.

## Compatibility

- Old Kuno: no `vectorize` section, and the path returns 404. Hide the feature.
- Old Vashti: ignores `vectorize`. Nothing else changes.
- Undecodable pictures sent to the native text models with pictures (`images` on Qwen 3.8 and
  GLM) are now refused with `native_images_invalid` (400). Before, the worker was restarted
  and the request failed with 503.

## Tools (development)

These live in `crates/kuno-llm/examples`. They need the reference dumps of a run of Baidu's
recipe; Kuno does not need any of them.
- `svg_tokens`: tokenizer decode and encode against reference text.
- `svg_lm`: the language model, teacher-forced against the f32 reference's top choices.
- `svg_vision`: SAM, CLIP and projector against the f32 dumps.
- `svg_prepare`: picture preparation against Pillow.
