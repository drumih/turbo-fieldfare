# Handover — multimodal (image, video, PDF) and Qwen 4 4E-16R

Read `AGENTS.md` and `docs/plan-qwen4-vision.md` first. This file is the state at
the pause on 2026-12-04 and the prompt for the next session.

## Prompt for the next session

> Resume TinyTitan's multimodal work from `docs/handover-vision-media.md`.
> Qwen 4 4E-16R and Ornith 1.5 35B-A3B already serve images end-to-end. Video
> and PDF are implemented but their live API gates have not run; Inkling's Q4
> install was interrupted and its NVFP4 install has not started. In this order:
> (1) finish the Inkling Q4 install and run `api-feature-check --media` against
> it, then install NVFP4 and repeat; (2) exercise the video path end-to-end on
> Qwen 4 and Ornith with the `video_url` row and confirm a red clip answers
> "Red"; (3) exercise PDF input on both; (4) only then treat v7.5.1's README
> claims as true. Do not tag or publish 7.5.1 before the video and PDF gates
> pass. Report 12G/1M as not met (15.06G floor on bf16 rest) unless a new
> recipe is chosen.

## State on disk

| Install | Text | Image | Video | PDF |
| --- | --- | --- | --- | --- |
| `models/qwen4-35b-a3b_4E16R` | qualified | **live, 11/11** | code wired, live gate pending | code + unit tests, live gate pending |
| `models/ornith-1.5_35B_A3B_4Bit` | qualified | **live, 11/11** | code wired, live gate pending | generic path, live gate pending |
| `models/inkling-2-mini_GGUF-Q4` | install interrupted at 1.7 GB (`--resume` state present) | tower/marker verified, no live run | not supported (no protocol) | would render to images, unverified |
| `models/inkling-2-mini_NVFP4` | not installed | same | not supported | same |

Qwen 4 4E-16R: 64.77 GB / 49 files, golden `benchmark/golden/qwen4-35b-a3b-4e16r.txt`
(SHA-256 `d245d782…`), `api-feature-check --media` 11/11, **6.21 tok/s** at
12G/256K (40 slots, resident 5.76G, estimate 11.84G), 1M floor **15.06G** at
4-bit KV.

Ornith: 20.09 GB / 47 files, `api-feature-check --media` 11/11 (red PNG →
"Red"). Its tokenizer arrived corrupt (curl retry concatenated a partial
response); the install was repaired from the published 12.8 MB file, the
manifest re-hashed and the receipt re-issued. `prepare_agentworld.py` now
fetches to a file and parses JSON before adopting.

## What is verified

- Qwen/Ornith tower: max \|diff\| 0.00458 (Qwen) and 0.000426 (Ornith) against
  their reference classes; image decode + PIL resize 0.0; plugin encoder
  0.00462 (Qwen).
- Inkling class-token tower: max \|diff\| **3.46e-6**, mean 4.7e-7. Its image
  marker `<|content_image|><|unused_200054|><|end_message|>` tokenizes to
  special ids with one pad and expands to 40 tokens for a 300×200 page.
- Video core: 4-frame 160×96 clip preprocessing **5.9e-8**, tower **max
  0.00463 / mean 0.00032** with per-frame attention (`cu_seqlens` splits each
  frame; positions repeat per frame). AVFoundation sampler and the
  `EncodedVideo` path build; the encoder smoke test was interrupted.
- PDF: `PDFPageRenderer` renders pages at 4K PNG; 5/5 model-free tests cover
  OpenAI `file`, Anthropic `document` and Responses `input_file`. Not yet run
  against a live server.
- Full lint 19/19 on the last committed source (`62db560`); later PDF/video
  commits need a final full lint.

## Remaining, in order

1. **Inkling Q4** — `tools/install_models.sh inkling-q4-k-xl-unsloth` resumes
   from `<install>.resume.json`. Then copy `models/.vision/inkling-2-mini` into
   `<install>/vision/`, `plugin-check`, start the server and run
   `tools/api-feature-check.py --port <p> --media` (expect 11/11, red → "Red").
2. **Inkling NVFP4** — install `inkling2mini`, copy the same sidecar, repeat.
   Its plugin has `imagePadToken: "<|unused_200054|>"` and the class-token
   encoder wired.
3. **Video live** — re-run `QwenVideoEncoderTests`
   (`TINYTITAN_VISION_WEIGHTS=… TINYTITAN_VIDEO_SAMPLE=.build/qwen4-video-oracle/red.mp4`),
   add a `--video` row to `tools/api-feature-check.py` with the 1.7 KB red MP4
   (base64), and run it against Qwen 4 and Ornith. If it answers "Red", video is
   live; otherwise debug the timestamp/pad injection first.
4. **PDF live** — add a `--pdf` row (a small multi-page PDF rendered at 4K) and
   run it against both. The unit path is green.
5. **Release** — only after 3 and 4 pass, run `tools/lint.sh`, golden checks and
   `RELEASE.md`'s runbook for v7.5.1. The README announcement is already in
   place; it is not a release note until the gates pass.
6. **12G / 1M and ANE** — not solved by this work: bf16 rest lifts the 1M floor
   to 15.06G, and the ANE sidecar was rejected on non-identical output for the
   superseded build. Treat as measured limits unless the owner chooses another
   recipe.

## Traps

- A vision sidecar is **outside the text receipt**; `--verify-install` warns
  "Unattested entry … vision" by design. Copy it into `<install>/vision/`, do
  not add it to the manifest.
- Qwen/Ornith use `<|image_pad|>`/`<|video_pad|>`; Inkling uses
  `<|unused_200054|>`. `EngineFactory.imagePadToken`/`videoPadToken` carry this.
- A video marker becomes **one block per temporal group**, each preceded by
  `<{t:.1f} seconds>`; the rows are contiguous per group and the tower attends
  **per frame**. `preparePrompt` is async because video sampling is async.
- PDF pages are images: no native PDF tensors. 4K pages can consume ~10k image
  tokens each; the context check is the guard, and the renderer caps 32 pages /
  64 MB.
- The old `packed_experts`/`models/.vision` sidecars are shared; do not delete
  them when removing an install.
