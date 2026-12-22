"""Shared helpers: HTTP request, GPU readout, filler text."""
import argparse, glob, json, random, re, threading, time, urllib.request

WORDS = ("system value table engine memory window record signal bridge garden market river winter summer paper stone "
         "light number letter result simple common public second early final open heavy narrow quiet modern local "
         "carry build change follow measure return select create update remove connect describe compare").split()


def parser(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--url", default="http://127.0.0.1:8081")
    p.add_argument("--model", default="default")
    p.add_argument("--key", default="", help="API key, if the server needs one")
    p.add_argument("--effort", default="low", help="reasoning_effort; empty string to leave it out")
    return p


def chat(a, messages, max_tokens, seed=1, cache=False):
    body = {"model": a.model, "messages": messages, "max_tokens": max_tokens, "seed": seed, "cache_prompt": cache}
    if a.effort:
        body["reasoning_effort"] = a.effort
    head = {"Content-Type": "application/json"}
    if a.key:
        head["Authorization"] = "Bearer " + a.key
    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), head)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    d["wall"] = time.time() - t0
    d.setdefault("timings", {})
    return d


def filler(tokens, seed):
    """Random common words, a little more than one token each."""
    rnd = random.Random(seed)
    return " ".join(rnd.choice(WORDS) for _ in range(int(tokens * 0.95)))


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def _card():
    """The AMD card with the most VRAM, or None."""
    cards = [c for c in glob.glob("/sys/class/drm/card[0-9]*/device") if _read(c + "/vendor").strip() == "0x1002"]
    return max(cards, key=lambda c: int(_read(c + "/mem_info_vram_total") or 0), default=None)


class Gpu:
    """Samples clock, power, VRAM and GTT twice per second while the block runs."""

    def __enter__(self):
        self.card, self.rows, self.stop = _card(), [], threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        while self.card and not self.stop.is_set():
            clock = re.search(r"(\d+)Mhz \*", _read(self.card + "/pp_dpm_sclk"))
            hwmon = glob.glob(self.card + "/hwmon/hwmon*/power1_average")
            power = _read(hwmon[0]).strip() if hwmon else ""
            vram, gtt = (_read(f"{self.card}/mem_info_{n}_used").strip() for n in ("vram", "gtt"))
            self.rows.append((int(clock[1]) if clock else 0, int(power or 0) / 1e6, int(vram or 0) >> 20, int(gtt or 0) >> 20))
            self.stop.wait(0.5)

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def __str__(self):
        if not self.rows:
            return "GPU: no local AMD card"
        mid = lambda i: sorted(r[i] for r in self.rows)[len(self.rows) // 2]
        top = lambda i: max(r[i] for r in self.rows)
        return f"GPU: median {mid(0)} MHz, {mid(1):.0f} W | peak VRAM {top(2)} MiB, GTT {top(3)} MiB"
