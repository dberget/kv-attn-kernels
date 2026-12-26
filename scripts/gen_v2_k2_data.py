#!/usr/bin/env python3
"""Generate 3 diverse datasets for v2 Kernel 2:
  - 5-bit K (80 bytes/token, 16 groups of 5 bytes = 8 codes of 5 bits)
  - 4-bit V (64 bytes/token, 2 nibbles/byte)
  - Hadamard transform U = (I_8 x (1/4) H_16) diag(s), r = 16
  - Key mean-centering U * mu_K
  - Exact Chan-Welford downdate (m1, kbar1, vbar1, M1) diamond^-1 (m2, kbar2, vbar2, M2)
  - Base-2 softmax + final U^T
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
R = 16


def fwht16(vec):
    """Apply block-diagonal (1/4) H_16 to a 128-dim vector."""
    out = list(vec)
    for blk in range(0, D, R):
        h = 1
        while h < R:
            for i in range(blk, blk + R, h * 2):
                for j in range(i, i + h):
                    x, y = out[j], out[j + h]
                    out[j] = x + y
                    out[j + h] = x - y
            h *= 2
        for j in range(blk, blk + R):
            out[j] *= 0.25
    return out


def apply_u(vec, signs):
    return fwht16([vec[i] * signs[i] for i in range(D)])


def pack_5bit(vec):
    lo, hi = min(vec), max(vec)
    delta = (hi - lo) / 31.0 if hi > lo else 1e-6
    codes = [max(0, min(31, int(math.floor((x - lo) / delta + 0.5)))) for x in vec]
    out = bytearray(80)
    for grp in range(16):
        bits = 0
        for t in range(8):
            bits |= codes[grp * 8 + t] << (5 * t)
        for b in range(5):
            out[grp * 5 + b] = (bits >> (8 * b)) & 0xFF
    return bytes(out), delta, lo


def pack_4bit(vec):
    lo, hi = min(vec), max(vec)
    delta = (hi - lo) / 15.0 if hi > lo else 1e-6
    codes = [max(0, min(15, int(math.floor((x - lo) / delta + 0.5)))) for x in vec]
    out = bytearray(64)
    for j in range(64):
        out[j] = (codes[2 * j + 1] << 4) | codes[2 * j]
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
    p_max = S + nu + w_rec
    thetas = [10000.0 ** (-2.0 * m / D) for m in range(HALF)]

    hsign = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(D)]
    mu_k = [rng.gauss(0.0, 0.2) for _ in range(D)]
    umuk = apply_u(mu_k, hsign)
    q = [rng.gauss(0.0, 0.35) for _ in range(D)]

    # U_t: nu retrieved tokens (5-bit U*k, 4-bit U*v)
    ku5 = bytearray()
    vu4 = bytearray()
    umeta = []
    for j in range(nu):
        boost = 2.0 if (peaky and j % 128 == 7) else 1.0
        uk = apply_u([rng.gauss(0.0, 0.4 * boost) - mu_k[i] for i in range(D)], hsign)
        uv = apply_u([rng.gauss(0.0, 0.5) for _ in range(D)], hsign)
        kb, ks, kx = pack_5bit(uk)
        vb, vs, vx = pack_4bit(uv)
        ku5.extend(kb)
        vu4.extend(vb)
        umeta.extend([ks, kx, vs, vx])

    # H_t: hot full-precision tokens in Hadamard space
    kh = []
    vh = []
    for _ in range(nh):
        kh.extend(apply_u([rng.gauss(0.0, 0.45) - mu_k[i] for i in range(D)], hsign))
        vh.extend(apply_u([rng.gauss(0.0, 0.5) for i in range(D)], hsign))
    t_tilde = S + nu + w_rec - 1
    hrel = [t_tilde - j for j in range(S)] + [w_rec - 1 - j for j in range(w_rec)]

    # M_t buckets + retrieved-overlap sub-buckets for exact Chan-Welford downdate
    mk1, mv1, mM1 = [], [], []
    mk2, mv2, mM2 = [], [], []
    mmeta = []  # (m1, m2, gb)
    m_dists = []
    for b in range(nm):
        m1 = float(1 << (b + 6))  # 64, 128, 256, ...
        m2 = 32.0 if (b % 2 == 0 and m1 > 32.0) else 0.0
        gb = 1.0 if b < 6 else 0.0
        mmeta.extend([m1, m2, gb])
        m_dists.append(float(w_rec + int(m1) + rng.randint(0, 100)))
        for i in range(D):
            k1 = rng.gauss(0.0, 0.2)
            v1 = rng.gauss(0.0, 0.3)
            M1 = abs(rng.gauss(0.0, 0.12)) * m1
            mk1.append(k1)
            mv1.append(v1)
            mM1.append(M1)
            if m2 > 0.0:
                mk2.append(k1 + rng.gauss(0.0, 0.05))
                mv2.append(v1 + rng.gauss(0.0, 0.05))
                mM2.append(abs(rng.gauss(0.0, 0.08)) * m2)
            else:
                mk2.append(0.0)
                mv2.append(0.0)
                mM2.append(0.0)

    ropecs = make_rope_cs(range(p_max), thetas)
    mcs = make_rope_cs(m_dists, thetas)

    prefix = os.path.join(OUT_DIR, name)
    for suf, data in [("ku5", ku5), ("vu4", vu4)]:
        with open(f"{prefix}_{suf}.bin", "wb") as f:
            f.write(data)
    for suf, arr in [
        ("umeta", umeta), ("kh", kh), ("vh", vh),
        ("mk1", mk1), ("mv1", mv1), ("mM1", mM1),
        ("mk2", mk2), ("mv2", mv2), ("mM2", mM2),
        ("mmeta", mmeta), ("mcs", mcs), ("ropecs", ropecs),
        ("q", q), ("umuk", umuk), ("hsign", hsign),
    ]:
        with open(f"{prefix}_{suf}.bin", "wb") as f:
            f.write(struct.pack(f"<{len(arr)}d", *arr))
    with open(f"{prefix}_hrel.bin", "wb") as f:
        f.write(struct.pack(f"<{len(hrel)}I", *hrel))
    print(f"wrote {name}: nu={nu}, nh={nh}, nm={nm}, p_max={p_max}")


if __name__ == "__main__":
    write_case("v2_k2_1k", nu=1024, w_rec=256, nm=10, seed=601)
    write_case("v2_k2_2k", nu=2048, w_rec=256, nm=12, seed=602)
    write_case("v2_k2_peaky", nu=1024, w_rec=512, nm=14, seed=603, peaky=True)
