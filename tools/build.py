"""Renders a picture in short parallel pieces and packs it.   python tools/build.py header|skills|sheet"""
import importlib
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import encode
from engine import ROOT

_mod = None


def _start(name):
    global _mod
    _mod = importlib.import_module(name)


def _shot(i):
    return _mod.shot(i)


def main():
    name = sys.argv[1]
    mod = importlib.import_module(name)
    t0 = time.time()
    (ROOT / "build").mkdir(exist_ok=True)
    if "--pack" not in sys.argv:
        with Pool(min(12, os.cpu_count() or 4), _start, (name,)) as pool:
            frames = np.stack(pool.map(_shot, range(mod.N), chunksize=6))
        np.save(ROOT / "build" / f"{name}.npy", frames)
        print("drawn", frames.shape, round(time.time() - t0, 1), "s", flush=True)
    frames = np.load(ROOT / "build" / f"{name}.npy")
    pal, idx = encode.index(frames, 256)
    idx = encode.settle(pal, idx, getattr(mod, "LEAST", 40))
    out = ROOT / "assets" / f"{name}.webp"
    encode.write(out, pal, idx, round(1000 / mod.FPS))
    encode.still(ROOT / "assets" / f"{name}-still.png", pal, idx[mod.STILL])
    print(out.name, round(out.stat().st_size / 1e6, 2), "MB", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
