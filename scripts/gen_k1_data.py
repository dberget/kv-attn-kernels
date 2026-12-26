#!/usr/bin/env python3
"""Generate 3 diverse realistic test inputs for the 4-bit GQA block scorer kernel.

Layout:
  packed (bytes): N * 32 bytes  (N blocks, d_L = 64 dims packed 2 nibbles/byte)
  scale  (real):  N f64 values  (delta_b > 0)
  xmin   (real):  N f64 values  (x_{-,b})
  q      (real):  4 * 64 = 256 f64 values (G = 4 query heads, d_L = 64 low-freq dims)
"""
import math
import os
import random
import struct

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

G = 4
D = 64
BYTES_PER_BLOCK = D // 2  # 32


def write_case(name: str, n_blocks: int, seed: int, mode: str):
    rng = random.Random(seed)
    packed = bytearray(n_blocks * BYTES_PER_BLOCK)
    scales = []
    xmins = []

    # Generate G=4 low-frequency query vectors
    qs = []
    for g in range(G):
        # Slightly correlated across GQA heads, realistic unit-ish norm
        base = [rng.gauss(0.0, 0.35) for _ in range(D)]
        qs.append(base)

    # Pick a few "needle" blocks that align strongly with one of the query heads
    n_needles = max(8, min(48, n_blocks // 40))
    needles = set(rng.sample(range(n_blocks), n_needles))

    for b in range(n_blocks):
        if mode == "spiky" and b in needles:
            g_hit = rng.randrange(G)
            vals = [qs[g_hit][i] * 1.5 + rng.gauss(0.0, 0.25) for i in range(D)]
        elif mode == "clustered":
            # Blocks cluster into 8 topics, one topic aligns with head 0
            topic = b % 8
            if topic == 0:
                vals = [qs[0][i] * 0.9 + rng.gauss(0.0, 0.35) for i in range(D)]
            else:
                vals = [math.sin(0.3 * topic + 0.1 * i) * 0.5 + rng.gauss(0.0, 0.3) for i in range(D)]
        else:  # "gaussian" (uniform random background + mild needles)
            if b in needles:
                g_hit = rng.randrange(G)
                vals = [qs[g_hit][i] * 0.8 + rng.gauss(0.0, 0.4) for i in range(D)]
            else:
                vals = [rng.gauss(0.0, 0.45) for _ in range(D)]

        lo = min(vals)
        hi = max(vals)
        delta = (hi - lo) / 15.0 if hi > lo else 1e-6
        scales.append(delta)
        xmins.append(lo)

        # Quantize to 4-bit [0..15] and pack 2 per byte
        base_off = b * BYTES_PER_BLOCK
        for j in range(BYTES_PER_BLOCK):
            c0 = max(0, min(15, int(math.floor((vals[2 * j] - lo) / delta + 0.5))))
            c1 = max(0, min(15, int(math.floor((vals[2 * j + 1] - lo) / delta + 0.5))))
            packed[base_off + j] = (c1 << 4) | c0

    prefix = os.path.join(OUT_DIR, name)
    with open(f"{prefix}_packed.bin", "wb") as f:
        f.write(packed)
    with open(f"{prefix}_scale.bin", "wb") as f:
        f.write(struct.pack(f"<{n_blocks}d", *scales))
    with open(f"{prefix}_xmin.bin", "wb") as f:
        f.write(struct.pack(f"<{n_blocks}d", *xmins))
    with open(f"{prefix}_q.bin", "wb") as f:
        flat_q = [x for row in qs for x in row]
        f.write(struct.pack(f"<{G * D}d", *flat_q))
    print(f"wrote {name}: N={n_blocks} blocks ({len(packed)} packed bytes, mode={mode})")


if __name__ == "__main__":
    # 3 diverse datasets: 4K blocks (~128K tokens @ B=32), 8K blocks (~256K tokens), 4K clustered
    write_case("gauss4k", 4096, 101, "gaussian")
    write_case("spiky8k", 8192, 202, "spiky")
    write_case("clust4k", 4096, 303, "clustered")
