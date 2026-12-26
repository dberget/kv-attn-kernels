#!/usr/bin/env python3
"""Python ctypes wrapper + benchmark + cross-check for c/kv_attn.h (no Rust or pip packages required).

Automatically compiles c/kv_attn.h into a native shared library using `cc -O3` if not already built,
exposes all 4 kernels via ctypes, and verifies exact agreement with the Rust binaries when present.
"""
import ctypes
import os
import platform
import struct
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_HEADER = os.path.join(ROOT, "c", "kv_attn.h")
LIB_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
LIB_PATH = os.path.join(ROOT, "c", f"libkv_attn{LIB_EXT}")


def load_lib():
    if not os.path.exists(LIB_PATH) or os.path.getmtime(C_HEADER) > os.path.getmtime(LIB_PATH):
        cmd = [
            "cc", "-O3", "-shared", "-fPIC",
            "-DKV_ATTN_IMPLEMENTATION", "-x", "c", C_HEADER,
            "-lm", "-o", LIB_PATH,
        ]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(LIB_PATH)

    u8p = ctypes.POINTER(ctypes.c_uint8)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    f64p = ctypes.POINTER(ctypes.c_double)
    sz = ctypes.c_size_t

    lib.kv_k1_v1_score_4bit.argtypes = [u8p, f64p, f64p, f64p, sz, u32p]
    lib.kv_k1_v2_score_1bit_lru.argtypes = [u64p, u64p, u64p, ctypes.c_double, sz, u32p]
    lib.kv_k2_v1_attention.argtypes = [
        u8p, u8p, f64p, sz,
        f64p, f64p, u32p, sz,
        f64p, f64p, f64p, f64p, f64p, sz,
        f64p, f64p, f64p,
    ]
    lib.kv_k2_v2_attention.argtypes = [
        u8p, u8p, f64p, sz,
        f64p, f64p, u32p, sz,
        f64p, f64p, f64p, f64p, f64p, f64p, f64p, f64p, sz,
        f64p, f64p, f64p, f64p, f64p,
    ]
    return lib


def _buf(path, ctype):
    raw = open(path, "rb").read()
    n = len(raw) // ctypes.sizeof(ctype)
    return (ctype * n).from_buffer_copy(raw), n


def _bench(fn, iters=30):
    fn()  # warmup
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        dt = (time.perf_counter() - t0) * 1000.0
        if dt < best:
            best = dt
    return best


def main():
    lib = load_lib()
    data = os.path.join(ROOT, "data")
    if not os.path.exists(os.path.join(data, "spiky8k_packed.bin")):
        subprocess.check_call(["python3", os.path.join(ROOT, "scripts", "gen_k1_data.py")])
        subprocess.check_call(["python3", os.path.join(ROOT, "scripts", "gen_k2_data.py")])
        subprocess.check_call(["python3", os.path.join(ROOT, "scripts", "gen_v2_k1_data.py")])
        subprocess.check_call(["python3", os.path.join(ROOT, "scripts", "gen_v2_k2_data.py")])

    # --- [v1] Kernel 1 ---
    packed, n_p = _buf(os.path.join(data, "spiky8k_packed.bin"), ctypes.c_uint8)
    scale, nb = _buf(os.path.join(data, "spiky8k_scale.bin"), ctypes.c_double)
    xmin, _ = _buf(os.path.join(data, "spiky8k_xmin.bin"), ctypes.c_double)
    q1, _ = _buf(os.path.join(data, "spiky8k_q.bin"), ctypes.c_double)
    out_k1v1 = (ctypes.c_uint32 * 32)()
    ms = _bench(lambda: lib.kv_k1_v1_score_4bit(packed, scale, xmin, q1, nb, out_k1v1), iters=50)
    print(f"[C99/Python] v1 Kernel 1 (4-bit GQA, 8192 blocks):      {ms:.4f} ms  top-5={list(out_k1v1)[:5]}")

    # --- [v2] Kernel 1 ---
    sign_u, n_su = _buf(os.path.join(data, "v2_spiky8k_sign_u.bin"), ctypes.c_uint64)
    q_sign, _ = _buf(os.path.join(data, "v2_spiky8k_q_sign.bin"), ctypes.c_uint64)
    lru, _ = _buf(os.path.join(data, "v2_spiky8k_lru_bits.bin"), ctypes.c_uint64)
    lam_buf, _ = _buf(os.path.join(data, "v2_spiky8k_lambda.bin"), ctypes.c_double)
    out_k1v2 = (ctypes.c_uint32 * 32)()
    ms = _bench(lambda: lib.kv_k1_v2_score_1bit_lru(sign_u, q_sign, lru, lam_buf[0], n_su // 2, out_k1v2), iters=200)
    print(f"[C99/Python] v2 Kernel 1 (1-bit+LRU, 8192 blocks):      {ms:.4f} ms  top-5={list(out_k1v2)[:5]}")

    # --- [v1] Kernel 2 ---
    ku, n_ku = _buf(os.path.join(data, "k2_2k_ku.bin"), ctypes.c_uint8)
    vu, _ = _buf(os.path.join(data, "k2_2k_vu.bin"), ctypes.c_uint8)
    umeta, _ = _buf(os.path.join(data, "k2_2k_umeta.bin"), ctypes.c_double)
    kh, n_kh = _buf(os.path.join(data, "k2_2k_kh.bin"), ctypes.c_double)
    vh, _ = _buf(os.path.join(data, "k2_2k_vh.bin"), ctypes.c_double)
    hrel, nh = _buf(os.path.join(data, "k2_2k_hrel.bin"), ctypes.c_uint32)
    mk, n_mk = _buf(os.path.join(data, "k2_2k_mk.bin"), ctypes.c_double)
    mv, _ = _buf(os.path.join(data, "k2_2k_mv.bin"), ctypes.c_double)
    mvar, _ = _buf(os.path.join(data, "k2_2k_mvar.bin"), ctypes.c_double)
    mmeta, _ = _buf(os.path.join(data, "k2_2k_mmeta.bin"), ctypes.c_double)
    mcs, _ = _buf(os.path.join(data, "k2_2k_mcs.bin"), ctypes.c_double)
    ropecs, _ = _buf(os.path.join(data, "k2_2k_ropecs.bin"), ctypes.c_double)
    q2, _ = _buf(os.path.join(data, "k2_2k_q.bin"), ctypes.c_double)
    out_k2v1 = (ctypes.c_double * 128)()
    ms = _bench(lambda: lib.kv_k2_v1_attention(
        ku, vu, umeta, n_ku // 48, kh, vh, hrel, nh,
        mk, mv, mvar, mmeta, mcs, n_mk // 128, ropecs, q2, out_k2v1), iters=30)
    print(f"[C99/Python] v1 Kernel 2 (3-bit+dyadic, 2048+272+12):   {ms:.4f} ms  out[0]={out_k2v1[0]:.6f}")

    # --- [v2] Kernel 2 ---
    ku5, n_ku5 = _buf(os.path.join(data, "v2_k2_2k_ku5.bin"), ctypes.c_uint8)
    vu4, _ = _buf(os.path.join(data, "v2_k2_2k_vu4.bin"), ctypes.c_uint8)
    umeta2, _ = _buf(os.path.join(data, "v2_k2_2k_umeta.bin"), ctypes.c_double)
    kh2, _ = _buf(os.path.join(data, "v2_k2_2k_kh.bin"), ctypes.c_double)
    vh2, _ = _buf(os.path.join(data, "v2_k2_2k_vh.bin"), ctypes.c_double)
    hrel2, nh2 = _buf(os.path.join(data, "v2_k2_2k_hrel.bin"), ctypes.c_uint32)
    mk1, n_mk1 = _buf(os.path.join(data, "v2_k2_2k_mk1.bin"), ctypes.c_double)
    mv1, _ = _buf(os.path.join(data, "v2_k2_2k_mv1.bin"), ctypes.c_double)
    mM1, _ = _buf(os.path.join(data, "v2_k2_2k_mM1.bin"), ctypes.c_double)
    mk2, _ = _buf(os.path.join(data, "v2_k2_2k_mk2.bin"), ctypes.c_double)
    mv2, _ = _buf(os.path.join(data, "v2_k2_2k_mv2.bin"), ctypes.c_double)
    mM2, _ = _buf(os.path.join(data, "v2_k2_2k_mM2.bin"), ctypes.c_double)
    mmeta2, _ = _buf(os.path.join(data, "v2_k2_2k_mmeta.bin"), ctypes.c_double)
    mcs2, _ = _buf(os.path.join(data, "v2_k2_2k_mcs.bin"), ctypes.c_double)
    ropecs2, _ = _buf(os.path.join(data, "v2_k2_2k_ropecs.bin"), ctypes.c_double)
    q2v2, _ = _buf(os.path.join(data, "v2_k2_2k_q.bin"), ctypes.c_double)
    umuk, _ = _buf(os.path.join(data, "v2_k2_2k_umuk.bin"), ctypes.c_double)
    hsign, _ = _buf(os.path.join(data, "v2_k2_2k_hsign.bin"), ctypes.c_double)
    out_k2v2 = (ctypes.c_double * 128)()
    ms = _bench(lambda: lib.kv_k2_v2_attention(
        ku5, vu4, umeta2, n_ku5 // 80, kh2, vh2, hrel2, nh2,
        mk1, mv1, mM1, mk2, mv2, mM2, mmeta2, mcs2, n_mk1 // 128,
        ropecs2, q2v2, umuk, hsign, out_k2v2), iters=30)
    print(f"[C99/Python] v2 Kernel 2 (FWHT+Q5/Q4+Welford, 2k+272):  {ms:.4f} ms  out[0]={out_k2v2[0]:.6f}")

    # Cross-check against Rust binaries if built
    rust_dir = os.path.join(ROOT, "target", "release")
    if os.path.exists(os.path.join(rust_dir, "k1_block_scorer")):
        print("\n==> Cross-checking C99 vs Rust outputs...")
        subprocess.check_call([
            os.path.join(rust_dir, "k1_block_scorer"),
            f"packed={data}/spiky8k_packed.bin", f"scale={data}/spiky8k_scale.bin",
            f"xmin={data}/spiky8k_xmin.bin", f"q={data}/spiky8k_q.bin",
            f"out={data}/_r_k1v1.bin",
        ], stdout=subprocess.DEVNULL)
        r1 = list(struct.unpack("<32I", open(f"{data}/_r_k1v1.bin", "rb").read()))
        assert r1 == list(out_k1v1), f"k1v1 mismatch: {r1[:5]} vs {list(out_k1v1)[:5]}"

        subprocess.check_call([
            os.path.join(rust_dir, "k1_v2_1bit_lru"),
            f"sign_u={data}/v2_spiky8k_sign_u.bin", f"q_sign={data}/v2_spiky8k_q_sign.bin",
            f"lru_bits={data}/v2_spiky8k_lru_bits.bin", f"lambda={data}/v2_spiky8k_lambda.bin",
            f"out={data}/_r_k1v2.bin",
        ], stdout=subprocess.DEVNULL)
        r2 = list(struct.unpack("<32I", open(f"{data}/_r_k1v2.bin", "rb").read()))
        assert r2 == list(out_k1v2), f"k1v2 mismatch: {r2[:5]} vs {list(out_k1v2)[:5]}"

        subprocess.check_call([
            os.path.join(rust_dir, "k2_attention"),
            f"ku={data}/k2_2k_ku.bin", f"vu={data}/k2_2k_vu.bin", f"umeta={data}/k2_2k_umeta.bin",
            f"kh={data}/k2_2k_kh.bin", f"vh={data}/k2_2k_vh.bin", f"hrel={data}/k2_2k_hrel.bin",
            f"mk={data}/k2_2k_mk.bin", f"mv={data}/k2_2k_mv.bin", f"mvar={data}/k2_2k_mvar.bin",
            f"mmeta={data}/k2_2k_mmeta.bin", f"mcs={data}/k2_2k_mcs.bin", f"ropecs={data}/k2_2k_ropecs.bin",
            f"q={data}/k2_2k_q.bin", f"out={data}/_r_k2v1.bin",
        ], stdout=subprocess.DEVNULL)
        r3 = struct.unpack("<128d", open(f"{data}/_r_k2v1.bin", "rb").read())
        err3 = max(abs(a - b) for a, b in zip(r3, out_k2v1))
        assert err3 < 1e-12, f"k2v1 max_err={err3}"

        subprocess.check_call([
            os.path.join(rust_dir, "k2_v2_hadamard_welford"),
            f"ku5={data}/v2_k2_2k_ku5.bin", f"vu4={data}/v2_k2_2k_vu4.bin", f"umeta={data}/v2_k2_2k_umeta.bin",
            f"kh={data}/v2_k2_2k_kh.bin", f"vh={data}/v2_k2_2k_vh.bin", f"hrel={data}/v2_k2_2k_hrel.bin",
            f"mk1={data}/v2_k2_2k_mk1.bin", f"mv1={data}/v2_k2_2k_mv1.bin", f"mM1={data}/v2_k2_2k_mM1.bin",
            f"mk2={data}/v2_k2_2k_mk2.bin", f"mv2={data}/v2_k2_2k_mv2.bin", f"mM2={data}/v2_k2_2k_mM2.bin",
            f"mmeta={data}/v2_k2_2k_mmeta.bin", f"mcs={data}/v2_k2_2k_mcs.bin", f"ropecs={data}/v2_k2_2k_ropecs.bin",
            f"q={data}/v2_k2_2k_q.bin", f"umuk={data}/v2_k2_2k_umuk.bin", f"hsign={data}/v2_k2_2k_hsign.bin",
            f"out={data}/_r_k2v2.bin",
        ], stdout=subprocess.DEVNULL)
        r4 = struct.unpack("<128d", open(f"{data}/_r_k2v2.bin", "rb").read())
        err4 = max(abs(a - b) for a, b in zip(r4, out_k2v2))
        assert err4 < 1e-12, f"k2v2 max_err={err4}"

        print(f"ALL 4 KERNELS VERIFIED: k1v1=EXACT, k1v2=EXACT, k2v1 max_err={err3:.2e}, k2v2 max_err={err4:.2e}")


if __name__ == "__main__":
    main()
