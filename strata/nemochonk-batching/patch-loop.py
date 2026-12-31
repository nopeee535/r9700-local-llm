"""Close repeated thinking instead of ending the reply: patch-loop.py <Strata source folder>. Changes only terminal/serve/server.py, no new engine build. Fits v0.2.47 and v0.2.48, with or without the batching patch.
Contains excerpts from Strata, MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.

For NemoChonk, Strata turns "reasoning_loop_recovery": "recover" into "stop", which ends the reply without an answer. The server can already close the thinking the way
the thinking budget does and let the model answer. This removes the lock. Switch it on in the run config: "reasoning_loop_recovery": "recover"."""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / "terminal/serve/server.py"; s = p.read_text()
a = """    if recovery == "recover" and svc.nemochonk:
        print("[strata] reasoning_loop_recovery \\"recover\\" is not supported for nemochonk; using \\"stop\\" instead",
              flush=True)
        recovery = "stop"
"""
assert s.count(a) == 1, s.count(a)
p.write_text(s.replace(a, "")); print("ok")
