"""Inspect a recording or a render at every barline, including section joins."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def db(power):
    return 10 * np.log10(np.maximum(1e-12, power))


def read_score(path):
    # Parse inert JSON only. Never execute embedded player code.
    text = path.read_text(encoding="utf-8-sig")
    data = json.JSONDecoder().raw_decode(text.split("const data=", 1)[1].lstrip())[0]
    offsets = data["offsets"]
    assert len(offsets) == len(data["bars"]) + 1
    assert offsets[0] == 0 and offsets[-1] + 1 == len(data["ts"])
    assert all(b - a == len(s) for a, b, s in zip(offsets, offsets[1:], data["bars"]))
    return data


def inspect(file, score=None):
    with file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    x, rate = sf.read(file, dtype="float32", always_2d=True)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Empty or non-finite audio")
    print(f"sha256 {digest}\n{rate} Hz, {x.shape[1]} ch, {len(x)} frames, {len(x)/rate:.3f} s")
    step = round(.01 * rate)
    frames = x[:len(x)//step*step].reshape(-1, step, x.shape[1])
    levels = db(np.mean(frames**2, axis=(1, 2)))
    peak = np.max(np.abs(x))
    print(f"sample peak {peak:.5f}, clipped samples {(np.abs(x) >= 1).sum()}")
    if score is None:
        return
    data = read_score(score)
    times = np.array(data["ts"])
    assert np.all(np.diff(times) > 0) and 0 <= times[0] < times[-1] <= len(x)/rate
    active = levels[int(np.ceil(times[0]*100))+4:int(times[-1]*100)-3]
    print(f"interior 10 ms floor {active.min():.2f} dBFS, frames under -48 dBFS {(active < -48).sum()}")
    starts = {e["u"] for e in data["eps"][1:]}
    grid = "".join(data["bars"])
    cuts = data["offsets"][1:-1]
    print(f"{len(cuts)} joins, {len(starts)} section changes")
    print("to_bar  start_s   kind    floor_dBFS  dip_dB  state")
    for bar, u in enumerate(cuts, 2):
        t = times[u]
        j = round(t * 100)
        before = np.median(levels[j-21:j-6])
        after = np.median(levels[j+6:j+21])
        trough = min(levels[j-6:j+6])
        drop = min(before, after) - trough
        rest = any(a <= u <= a + d for a, d in data["rests"])
        state = "rest" if rest else "tie" if grid[u] == "-" else "attack"
        mark = "review" if drop > 10 or trough < -48 else ""
        kind = "section" if u in starts else "bar"
        print(f"{bar:6} {t:8.3f} {kind:>8} {trough:11.1f} {drop:7.1f}  {state} {mark}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "humm/001-wind.wav")
    parser.add_argument("--score", type=Path, help="Matching local HTML score for a timed render")
    args = parser.parse_args()
    inspect(args.file, args.score)
