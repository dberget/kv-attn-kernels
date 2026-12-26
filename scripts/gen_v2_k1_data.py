#!/usr/bin/env python3
"""Generate 3 diverse datasets for v2 Kernel 1 (1-bit Hadamard sign XNOR+popcount + LRU bonus).

Layout:
  sign_u (whole):   N * 2 i64 words (128 sign bits per block)
  q_sign (whole):   4 * 2 = 8 i64 words (G = 4 GQA heads, 128 sign bits each)
  lru_bits (whole): ceil(N / 64) i64 bitset words (bit b%64 of word b//64 is 1 iff b in R_t)
  lambda (real):    1 f64 scalar (lambda_t >= 0 cache-stickiness bonus)
"""
import os
import random
import struct

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)


def rand_u64(rng):
    return rng.getrandbits(64)


def flip_bits(rng, w, n_flips):
    for pos in rng.sample(range(64), n_flips):
        w ^= 1 << pos
    return w


def write_case(name: str, n_blocks: int, seed: int, n_lru: int, lam: float):
    rng = random.Random(seed)
    q_words = [rand_u64(rng) for _ in range(8)]  # 4 heads x 2 words

    # Pick needles (high sign agreement with one of the 4 heads)
    n_needles = max(12, min(48, n_blocks // 50))
    needles = set(rng.sample(range(n_blocks), n_needles))

    sign_u = []
    for b in range(n_blocks):
        if b in needles:
            g = rng.randrange(4)
            w0 = flip_bits(rng, q_words[g * 2], rng.randint(4, 18))
            w1 = flip_bits(rng, q_words[g * 2 + 1], rng.randint(4, 18))
            sign_u.extend([w0, w1])
        else:
            sign_u.extend([rand_u64(rng), rand_u64(rng)])

    n_lru_words = (n_blocks + 63) // 64
    lru_bits = [0] * n_lru_words
    for b in rng.sample(range(n_blocks), min(n_lru, n_blocks)):
        lru_bits[b >> 6] |= 1 << (b & 63)

    prefix = os.path.join(OUT_DIR, name)
    with open(f"{prefix}_sign_u.bin", "wb") as f:
        f.write(struct.pack(f"<{len(sign_u)}Q", *sign_u))
    with open(f"{prefix}_q_sign.bin", "wb") as f:
        f.write(struct.pack("<8Q", *q_words))
    with open(f"{prefix}_lru_bits.bin", "wb") as f:
        f.write(struct.pack(f"<{len(lru_bits)}Q", *lru_bits))
    with open(f"{prefix}_lambda.bin", "wb") as f:
        f.write(struct.pack("<d", lam))
    print(f"wrote {name}: N={n_blocks}, n_lru={n_lru}, lambda={lam}")


if __name__ == "__main__":
    write_case("v2_gauss4k", 4096, 501, n_lru=128, lam=6.5)
    write_case("v2_spiky8k", 8192, 502, n_lru=256, lam=8.0)
    write_case("v2_clust4k", 4096, 503, n_lru=512, lam=12.0)
