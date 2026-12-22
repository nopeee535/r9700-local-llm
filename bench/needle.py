#!/usr/bin/env python3
"""Hides one value in a long prompt, asks for it, then sends a follow-up that should come from the cache."""
import random, time
from common import Gpu, chat, filler, parser

p = parser(__doc__)
p.add_argument("--tokens", type=int, default=100000)
p.add_argument("--position", type=float, default=0.4, help="0 = start of the text, 1 = end")
a = p.parse_args()

seed = int(time.time())
value = f"Heron-{random.Random(seed).randint(1000, 9999)}"
words = filler(a.tokens, seed).split()
words.insert(int(len(words) * a.position), f"\n\nThe project code name is {value}.\n\n")
messages = [{"role": "user", "content": " ".join(words) + "\n\nWhat is the project code name in the text? Reply with the name only."}]

for step in ("first question", "follow-up"):
    with Gpu() as gpu:
        r = chat(a, messages, 1500, cache=True)
    answer = (r["choices"][0]["message"].get("content") or "").strip()
    t = r["timings"]
    print(f"{step}: {'FOUND' if value in answer else 'NOT FOUND'} ({answer[:60]!r}) | read {t.get('prompt_n')} tokens at "
          f"{t.get('prompt_per_second') or 0:.0f} t/s, {t.get('cache_n')} from cache | {r['wall']:.1f} s | {gpu}", flush=True)
    messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": "Repeat only the code name."}]
