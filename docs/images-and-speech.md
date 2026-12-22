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

- For `llama-tts`, set `-c 2048 -b 512 -ub 256 -fit off`. The default context took about 4.5 GB, and layers silently moved to the CPU.
- Write out abbreviations, codes and numbers before text-to-speech. The model read "A-4711" as single digits.
