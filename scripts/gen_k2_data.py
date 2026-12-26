#!/usr/bin/env python3
r"""Generate 3 diverse datasets for Kernel 2 (fused 3-bit U_t + FP16 H_t + dyadic M_t\U_t attention).

Head dim d = 128 (64 RoPE pairs). Sinks S = 16.
3-bit packing: 8 codes (0..7) packed LSB-first into 3 bytes (24 bits), 16 groups = 48 bytes per 128-dim vector.
"""
import math
import os
import random
import struct

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

D = 128
HALF = D // 2
S = 16


def pack_3bit(vec):
    """Uniformly quantize 128 floats to 3-bit [0..7] and pack 8 codes into 3 bytes (48 bytes total)."""
    lo = min(vec)
    hi = max(vec)
    delta = (hi - lo) / 7.0 if hi > lo else 1e-6
    codes = [max(0, min(7, int(math.floor((x - lo) / delta + 0.5)))) for x in vec]
    out = bytearray(48)
    for grp in range(16):
        bits = 0
        for t in range(8):
            bits |= codes[grp * 8 + t] << (3 * t)
        out[grp * 3] = bits & 0xFF
        out[grp * 3 + 1] = (bits >> 8) & 0xFF
        out[grp * 3 + 2] = (bits >> 16) & 0xFF
    return bytes(out), delta, lo


def make_rope_cs(positions, thetas):
    arr = []
    for p in positions:
        for th in thetas:
            ang = p * th
            arr.append(math.cos(ang))
            arr.append(math.sin(ang))
    return arr


def write_case(name: str, nu: int, w_rec: int, nm: int, seed: int, peaky: bool = False):
    rng = random.Random(seed)
    nh = S + w_rec
    p_max = S + nu + w_rec  # max remapped distance + 1
    thetas = [10000.0 ** (-2.0 * m / D) for m in range(HALF)]

    q = [rng.gauss(0.0, 0.35) for _ in range(D)]

    # U_t: nu retrieved 3-bit tokens
    ku_bytes = bytearray()
    vu_bytes = bytearray()
    umeta = []
    for j in range(nu):
        scale_boost = 2.2 if (peaky and j % 128 == 7) else 1.0
        kvec = [rng.gauss(0.0, 0.4 * scale_boost) for _ in range(D)]
        vvec = [rng.gauss(0.0, 0.5) for _ in range(D)]
        kb, ks, kx = pack_3bit(kvec)
        vb, vs, vx = pack_3bit(vvec)
        ku_bytes.extend(kb)
        vu_bytes.extend(vb)
        umeta.extend([ks, kx, vs, vx])

    # H_t: S sinks + w_rec recent tokens
    kh = [rng.gauss(0.0, 0.45) for _ in range(nh * D)]
    vh = [rng.gauss(0.0, 0.5) for _ in range(nh * D)]
    t_tilde = S + nu + w_rec - 1
    hrel = []
    for j in range(S):
        hrel.append(t_tilde - j)
    for j in range(w_rec):
        hrel.append(w_rec - 1 - j)

    # M_t \ U_t: nm dyadic background buckets
    mk = [rng.gauss(0.0, 0.2) for _ in range(nm * D)]
    mv = [rng.gauss(0.0, 0.3) for _ in range(nm * D)]
    mvar = [abs(rng.gauss(0.0, 0.08)) for _ in range(nm * D)]
    mmeta = []
    m_dists = []
    for b in range(nm):
        mb = float(1 << (b + 5))  # 32, 64, 128, ...
        gb = 1.0 if b < 6 else 0.0  # gate Delta_b on smaller buckets
        mmeta.extend([mb, gb, 0.0])
        m_dists.append(float(w_rec + (1 << (b + 5)) + rng.randint(0, 100)))

    ropecs = make_rope_cs(range(p_max), thetas)
    mcs = make_rope_cs(m_dists, thetas)

    prefix = os.path.join(OUT_DIR, name)
    with open(f"{prefix}_ku.bin", "wb") as f:
        f.write(ku_bytes)
    with open(f"{prefix}_vu.bin", "wb") as f:
        f.write(vu_bytes)
    with open(f"{prefix}_umeta.bin", "wb") as f:
        f.write(struct.pack(f"<{len(umeta)}d", *umeta))
    with open(f"{prefix}_kh.bin", "wb") as f:
        f.write(struct.pack(f"<{len(kh)}d", *kh))
    with open(f"{prefix}_vh.bin", "wb") as f:
        f.write(struct.pack(f"<{len(vh)}d", *vh))
    with open(f"{prefix}_hrel.bin", "wb") as f:
        f.write(struct.pack(f"<{len(hrel)}I", *hrel))
    with open(f"{prefix}_mk.bin", "wb") as f:
        f.write(struct.pack(f"<{len(mk)}d", *mk))
    with open(f"{prefix}_mv.bin", "wb") as f:
        f.write(struct.pack(f"<{len(mv)}d", *mv))
    with open(f"{prefix}_mvar.bin", "wb") as f:
        f.write(struct.pack(f"<{len(mvar)}d", *mvar))
    with open(f"{prefix}_mmeta.bin", "wb") as f:
        f.write(struct.pack(f"<{len(mmeta)}d", *mmeta))
    with open(f"{prefix}_mcs.bin", "wb") as f:
        f.write(struct.pack(f"<{len(mcs)}d", *mcs))
    with open(f"{prefix}_ropecs.bin", "wb") as f:
        f.write(struct.pack(f"<{len(ropecs)}d", *ropecs))
    with open(f"{prefix}_q.bin", "wb") as f:
        f.write(struct.pack(f"<{D}d", *q))
    print(f"wrote {name}: nu={nu}, nh={nh}, nm={nm}, p_max={p_max}")


if __name__ == "__main__":
    write_case("k2_1k", nu=1024, w_rec=256, nm=10, seed=401)
    write_case("k2_2k", nu=2048, w_rec=256, nm=12, seed=402)
    write_case("k2_peaky", nu=1024, w_rec=512, nm=14, seed=403, peaky=True)
