#!/usr/bin/env python3
"""Prompt reading speed without the prefix cache."""
import time
from common import Gpu, chat, filler, parser

p = parser(__doc__)
p.add_argument("--tokens", default="8000,32000", help="approximate prompt sizes")
a = p.parse_args()

chat(a, [{"role": "user", "content": "Say hello."}], 50)   # warm-up
for n in (int(x) for x in a.tokens.split(",")):
    with Gpu() as gpu:
        r = chat(a, [{"role": "user", "content": filler(n, time.time()) + "\n\nReply with OK."}], 1)
    t = r["timings"]
    count = t.get("prompt_n") or r["usage"]["prompt_tokens"]
    speed = t.get("prompt_per_second") or count / r["wall"]
    print(f"{count} tokens: {speed:.0f} t/s, {r['wall']:.1f} s | {gpu}", flush=True)
