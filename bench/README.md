# Benchmark scripts

Python 3, standard library only. They talk to any OpenAI-compatible server that returns llama.cpp-style `timings`.

```bash
python3 decode.py --url http://127.0.0.1:8081 --parallel 1,2,4
python3 prompt.py --url http://127.0.0.1:8081 --tokens 8000,32000
python3 needle.py --url http://127.0.0.1:8081 --tokens 100000
```

| Script | Measures |
|---|---|
| `decode.py` | Decode for code and prose, alone and in parallel, with draft acceptance |
| `prompt.py` | Reading speed for prompts that are not in the cache |
| `needle.py` | Reading, retrieval of a hidden value and a follow-up from the cache |

- If the server runs on the same machine as the GPU, the scripts also print clock, power, VRAM and GTT. Check them: a low clock at low power makes a run worthless.
- These are English rewrites of my original scripts, which used German prompts. Do not expect exactly the numbers from the docs.
- `prompt.py` and `needle.py` block other users of the server while they read.
