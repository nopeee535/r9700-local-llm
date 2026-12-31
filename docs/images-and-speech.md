# Images and speech on the same card

Side notes from October to December 2026.

## ComfyUI with ROCm

ComfyUI 0.41.2, `int8_convrot` checkpoints, 220 W. Times with the model already loaded:

| Model | Setting | Size | Time | Energy |
|---|---|---|---|---|
| Qwen-Image 2.1 | Turbo LoRA, 8 steps | 1K | about 8 s | 0.4 Wh |
| Qwen-Image 2.1 | 25 steps | 1K | about 30 s | 1.3 Wh |
| Qwen-Image 2.1 | Turbo LoRA, 8 steps | 2720×1536 | about 97 s | 5.9 Wh |
| Krea 2 Turbo | 8 steps | 1K | about 25 s | 1.2 Wh |
| Krea 2 Turbo | 8 steps | 2720×1536 | 57 s | 4.9 Wh |

- `int8_convrot` produced no black images on gfx1201.
- `torch`, `torchvision` and `torchaudio` must come from the **same ROCm build**. A mixed set fails with `operator torchvision::nms does not exist`.
- SeedVR2 upscaling: the 3B model takes 1024 to 4096 pixels in 75 s. The 7B model failed because of system RAM, not VRAM (24 GB was not enough).
- Run Python in Docker with `--init`. Otherwise it ignores SIGTERM, and stopping takes 20 s.
- Give the ComfyUI container a memory limit. Without one, the OOM killer hit other services.

## Speech next to an LLM

Qwen3-ASR 1.7B Q8 and Qwen3-TTS 1.7B Q8, both through llama.cpp on Vulkan.

| Task | Speed |
|---|---|
| Recognition, 15 s of audio | 0.4–0.6 s (21–37 × real time) |
| Text-to-speech, 15.8 s of audio | 8.5 s including loading and MP3 encoding |

**Memory:** recognition grew to **3.4 GB** in a long run, more than I had reserved after short tests. TTS needs about 2.4 GB.

**Long-run test, 22 December 2026:** 288 clips of 25 s (a two-hour meeting), three at a time, while Glimmer wrote in four slots with a 1.25M pool and also read 4K pictures. It took 201 s without errors, peaked at 32,488 of 32,624 MiB, and nothing was evicted from VRAM.

### Next to Mistral 5 Nano, 28 December 2026

[Mistral 5 Nano](models/mistral-5-nano.md) leaves only about 1.6 GiB of VRAM free. My [Strata patch](../strata/nemochonk-batching/README.md) therefore lends about 2 GiB of unused context pool while speech runs, and takes it back afterwards. Same two-hour meeting, three clips at a time, next to three writing chats and 15 pictures (1080p and 4K):

| | Result |
|---|---|
| Recognition | 220 s for two hours of audio (33 × real time), no errors, all on the GPU |
| Each chat | 21 t/s (median) |
| Each picture | 5–8 s |
| Lowest free VRAM | 257 MiB (66 MiB before I raised the margin next to pictures from 64 to 256 MiB) |

**Update, 30 December 2026:** with the [drafter and more experts on the card](models/mistral-5-nano.md#what-limits-the-vram), less than 1 GiB is free, and the engine lends about 3 GiB. The same meeting took 206 s next to three writing chats, 13 pictures took 2–17 s, and at least 284 MiB stayed free. No errors.

About 80 MiB of the engine still moved to system RAM and stayed there until a restart. These were 2 MiB chunks of the context pool, not experts. It happened when the vision encoder allocated more than 1 GiB at once, even with 257 MiB free. I have not checked whether they return to VRAM when a chat uses them.

**Update, evening of 30 December 2026:** the cause is probably that [freed VRAM is not free at once](r9700.md#freed-vram-is-not-free-yet). In a test program, blocks moved this way could hold wrong data, so please do not use the older versions of my patch. The [current one](../strata/nemochonk-batching/README.md) waits for the driver. It takes the room for speech and pictures from the experts instead of the context pool. The same meeting next to eight slots took 193 s with 19 pictures and no errors, and at least 257 MiB stayed free.

### Settings

- For `llama-tts`, set `-c 2048 -b 512 -ub 256 -fit off`. The default context took about 4.5 GB, and layers silently moved to the CPU.
- Write out abbreviations, codes and numbers before text-to-speech. The model read "A-4711" as single digits.
