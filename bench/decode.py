#!/usr/bin/env python3
"""Decode speed for code and prose, with 1..n parallel requests."""
import threading, time
from common import Gpu, chat, parser

TASKS = {
    "code": ["Write a Python class LRUCache with get and put in O(1), plus pytest tests. Code only.",
             "Write a CSV parser in Rust that handles quoted fields. Code only.",
             "Write a TypeScript function that merges overlapping date ranges, with tests. Code only.",
             "Write a thread-safe ring buffer in C++17 with unit tests. Code only."],
    "prose": ["Explain in detail how a heat pump works in winter and what to consider when installing one.",
              "Explain how a refrigerator works, for a curious twelve-year-old.",
              "Describe an autumn day on the coast in a calm, detailed style.",
              "Describe how a medieval town organised its water supply."],
}

p = parser(__doc__)
p.add_argument("--parallel", default="1,2", help="comma-separated list, up to 4")
p.add_argument("--max-tokens", type=int, default=600)
a = p.parse_args()
levels = [int(n) for n in a.parallel.split(",")]
if not all(1 <= n <= 4 for n in levels):
    p.error("--parallel accepts 1 to 4")

chat(a, [{"role": "user", "content": "Say hello."}], 50)   # warm-up
for kind, tasks in TASKS.items():
    for n in levels:
        res, errors = [None] * n, []

        def work(i):
            try:
                res[i] = chat(a, [{"role": "user", "content": tasks[i]}], a.max_tokens, seed=i + 1)
            except Exception as e:
                errors.append(f"request {i + 1}: {e}")

        with Gpu() as gpu:
            threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
            t0 = time.time()
            [t.start() for t in threads]
            [t.join() for t in threads]
            wall = time.time() - t0
        if errors:
            raise SystemExit("\n".join(errors))
        speeds = [r["timings"].get("predicted_per_second") or r["usage"]["completion_tokens"] / r["wall"] for r in res]
        drafted = sum(r["timings"].get("draft_n") or 0 for r in res)
        accepted = sum(r["timings"].get("draft_n_accepted") or 0 for r in res)
        total = sum(r["usage"]["completion_tokens"] for r in res) / wall
        print(f"{kind:5} x{n}: " + " / ".join(f"{s:.1f}" for s in speeds) + f" t/s | output per wall-clock second {total:.1f}"
              + (f" | drafts accepted {accepted / drafted:.0%}" if drafted else "") + f" | {gpu}", flush=True)
