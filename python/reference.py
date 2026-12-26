#!/usr/bin/env python3
"""Readable pure-Python reference implementation of the Hybrid Sparse + Dyadic KV-Cache
Attention formulation (v1 & v2) — zero external dependencies (Python 3 stdlib only).

Designed to map 1-to-1 to the mathematical equations so anyone can inspect, modify,
or sanity-check the formulation (including the Pi_B fix on q in v2 and exact Chan-Welford
merge/downdate) without compiling C or Rust.

Run directly to verify exact agreement against c/kv_attn.h (if `cc` is available):
    python3 python/reference.py
"""
import math
import os
import struct


# =============================================================================
# Core Math Primitives (RoPE, Hadamard U, Uniform Quantization, Chan-Welford)
# =============================================================================

def rope_rotate(vec, cos_sin):
    """Apply block-diagonal 2D RoPE R(p) in SO(d) using interleaved (cos, sin) pairs."""
    out = [0.0] * len(vec)
    for m in range(len(vec) // 2):
        cs, sn = cos_sin[2 * m], cos_sin[2 * m + 1]
        x0, x1 = vec[2 * m], vec[2 * m + 1]
        out[2 * m]     = cs * x0 - sn * x1
        out[2 * m + 1] = sn * x0 + cs * x1
    return out


def fwht_block(vec, r=16):
    """Apply block-diagonal normalized Walsh-Hadamard (I_{d/r} x r^{-1/2} H_r)."""
    out = list(vec)
    scale = 1.0 / math.sqrt(r)
    for blk in range(0, len(out), r):
        h = 1
        while h < r:
            for i in range(blk, blk + r, 2 * h):
                for j in range(i, i + h):
                    a, b = out[j], out[j + h]
                    out[j], out[j + h] = a + b, a - b
            h *= 2
        for j in range(blk, blk + r):
            out[j] *= scale
    return out


def apply_u(vec, signs, r=16):
    """U = (I_{d/r} x r^{-1/2} H_r) diag(s) in O(d)."""
    return fwht_block([v * s for v, s in zip(vec, signs)], r=r)


def apply_u_transpose(vec, signs, r=16):
    """U^T = diag(s) (I_{d/r} x r^{-1/2} H_r)."""
    return [v * s for v, s in zip(fwht_block(vec, r=r), signs)]


def welford_merge(m1, k1, v1, M1, m2, k2, v2, M2):
    """Chan's parallel Welford merge: mu_1 diamond mu_2."""
    m = m1 + m2
    k_new = [a + (b - a) * (m2 / m) for a, b in zip(k1, k2)]
    v_new = [a + (b - a) * (m2 / m) for a, b in zip(v1, v2)]
    coef = (m1 * m2) / m
    M_new = [a + b + coef * (kb - ka) ** 2 for a, b, ka, kb in zip(M1, M2, k1, k2)]
    return m, k_new, v_new, M_new


def welford_downdate(m1, k1, v1, M1, m2, k2, v2, M2):
    """Exact inverse-Welford downdate: mu_1 diamond^{-1} mu_2 (for 0 < m2 < m1)."""
    if m2 == 0.0:
        return m1, list(k1), list(v1), list(M1)
    mp = m1 - m2
    k_new = [(m1 * a - m2 * b) / mp for a, b in zip(k1, k2)]
    v_new = [(m1 * a - m2 * b) / mp for a, b in zip(v1, v2)]
    coef = (m1 * m2) / mp
    M_new = [a - b - coef * (kb - ka) ** 2 for a, b, ka, kb in zip(M1, M2, k1, k2)]
    return mp, k_new, v_new, M_new


# =============================================================================
# Kernel 1 (v1 & v2): GQA Block Retrieval B_t
# =============================================================================

def k1_v1_score_4bit_ref(packed, scale, xmin, q, nb, top_k=32):
    """v1 Kernel 1: argmax_{|B|=k} sum_{b in B} max_{g in G_h} <q_{t,g}^{(0)}, Pi_B Q_4(centroid_b)>."""
    scores = []
    for b in range(nb):
        sc, xm = scale[b], xmin[b]
        # Unpack 64 4-bit codes from 32 bytes
        vals = [0.0] * 64
        base = b * 32
        for j in range(32):
            byte = packed[base + j]
            vals[2 * j]     = sc * (byte & 15) + xm
            vals[2 * j + 1] = sc * (byte >> 4) + xm
        best = max(sum(q[g * 64 + i] * vals[i] for i in range(64)) for g in range(4))
        scores.append((-best, b))
    scores.sort()
    return [b for _, b in scores[:top_k]]


def k1_v2_score_1bit_lru_ref(sign_u, q_sign, lru_bits, lambda_t, nb, top_k=32):
    """v2 Kernel 1: max_{g in G_h} <sgn(U Pi_B q_{t,g}^{(0)}), sgn(u_bar_b)> + lambda_t * 1[b in R_t]."""
    scores = []
    for b in range(nb):
        b0, b1 = sign_u[2 * b], sign_u[2 * b + 1]
        best_dot = -128
        for g in range(4):
            ham = (b0 ^ q_sign[2 * g]).bit_count() + (b1 ^ q_sign[2 * g + 1]).bit_count()
            dot = 128 - 2 * ham
            if dot > best_dot:
                best_dot = dot
        in_lru = (lru_bits[b >> 6] >> (b & 63)) & 1
        score = float(best_dot) + (lambda_t if in_lru else 0.0)
        scores.append((-score, b))
    scores.sort()
    return [b for _, b in scores[:top_k]]


# =============================================================================
# Kernel 2 (v2): Hadamard U + U*mu_K + Q5/Q4 + Chan-Welford + exp2 + U^T
# =============================================================================

def k2_v2_attention_ref(
    ku5, vu4, umeta, nu,
    kh, vh, hrel, nh,
    mk1, mv1, mM1, mk2, mv2, mM2, mmeta, mcs, nm,
    ropecs, q, umuk, hsign,
):
    """v2 Kernel 2: exact reference matching the v2 top equation."""
    d = 128
    alpha_d = math.log2(math.e) / math.sqrt(d)
    inv_2d_log2e = math.log2(math.e) / (2.0 * d)
    w_rec = nh - 16
    dp0 = w_rec + nu - 1

    logits = []
    weights_mult = []
    values = []

    # 1. Retrieved 5-bit K / 4-bit V tokens U_t
    for j in range(nu):
        rp = ropecs[(dp0 - j) * d : (dp0 - j + 1) * d]
        qt = apply_u(rope_rotate(q, rp), hsign)
        ksc, kxm, vsc, vxm = umeta[4 * j : 4 * j + 4]

        kvec = [0.0] * d
        for grp in range(16):
            off = j * 80 + grp * 5
            bits = int.from_bytes(ku5[off : off + 5], "little")
            for t in range(8):
                kvec[grp * 8 + t] = ksc * ((bits >> (5 * t)) & 31) + kxm

        vvec = [0.0] * d
        for i in range(64):
            byte = vu4[j * 64 + i]
            vvec[2 * i]     = vsc * (byte & 15) + vxm
            vvec[2 * i + 1] = vsc * (byte >> 4) + vxm

        dot = sum(qt[i] * (kvec[i] + umuk[i]) for i in range(d))
        logits.append(alpha_d * dot)
        weights_mult.append(1.0)
        values.append(vvec)

    # 2. Hot full-precision tokens H_t (already in Hadamard space)
    for j in range(nh):
        rp = ropecs[hrel[j] * d : (hrel[j] + 1) * d]
        qt = apply_u(rope_rotate(q, rp), hsign)
        kvec = kh[j * d : (j + 1) * d]
        vvec = vh[j * d : (j + 1) * d]
        dot = sum(qt[i] * (kvec[i] + umuk[i]) for i in range(d))
        logits.append(alpha_d * dot)
        weights_mult.append(1.0)
        values.append(vvec)

    # 3. Dyadic background summaries M_t \ U_t via exact Chan-Welford downdate
    for b in range(nm):
        rp = mcs[b * d : (b + 1) * d]
        qt = apply_u(rope_rotate(q, rp), hsign)
        m1, m2, gb = mmeta[3 * b : 3 * b + 3]
        sl = slice(b * d, (b + 1) * d)
        mp, kp, vp, Mp = welford_downdate(
            m1, mk1[sl], mv1[sl], mM1[sl],
            m2, mk2[sl], mv2[sl], mM2[sl],
        )
        dot = sum(qt[i] * (kp[i] + umuk[i]) for i in range(d))
        var_q = sum(qt[i] * qt[i] * max(0.0, Mp[i] / mp) for i in range(d))
        delta = gb * inv_2d_log2e * var_q
        logits.append(alpha_d * dot + delta)
        weights_mult.append(mp)
        values.append(vp)

    # Base-2 softmax + final U^T
    m_t = max(logits)
    z = 0.0
    acc = [0.0] * d
    for lg, mult, vvec in zip(logits, weights_mult, values):
        w = mult * (2.0 ** (lg - m_t))
        z += w
        for i in range(d):
            acc[i] += w * vvec[i]

    y_u = [x / z for x in acc]
    return apply_u_transpose(y_u, hsign)


# =============================================================================
# Self-Test: Verify Chan-Welford identity & Cross-Check against C99 Library
# =============================================================================

def _verify_welford_identity():
    """Verify (mu_a diamond mu_b) diamond^{-1} mu_b == mu_a to machine precision."""
    k_a, v_a, M_a = [0.3, -0.5, 1.2], [0.1, 0.2, -0.4], [2.4, 1.8, 3.1]
    k_b, v_b, M_b = [-0.2, 0.7, 0.4], [0.5, -0.1, 0.3], [1.1, 0.9, 1.7]
    m12, k12, v12, M12 = welford_merge(40.0, k_a, v_a, M_a, 16.0, k_b, v_b, M_b)
    ma, ka, va, Ma = welford_downdate(m12, k12, v12, M12, 16.0, k_b, v_b, M_b)
    err = max(
        abs(ma - 40.0),
        *(abs(a - b) for a, b in zip(ka, k_a)),
        *(abs(a - b) for a, b in zip(va, v_a)),
        *(abs(a - b) for a, b in zip(Ma, M_a)),
    )
    assert err < 1e-13, f"Welford round-trip error {err}"
    print(f"[PASS] Chan-Welford merge -> downdate round-trip max_err = {err:.2e}")


def main():
    _verify_welford_identity()

    # Cross-check pure-Python reference against compiled C99 library
    import ctypes
    import kv_attn as c_mod

    lib = c_mod.load_lib()
    data = os.path.join(c_mod.ROOT, "data")
    if not os.path.exists(os.path.join(data, "gauss4k_packed.bin")):
        c_mod.main()

    # 1. v1 Kernel 1 (4,096 blocks)
    packed = open(f"{data}/gauss4k_packed.bin", "rb").read()
    nb = len(packed) // 32
    scale = struct.unpack(f"<{nb}d", open(f"{data}/gauss4k_scale.bin", "rb").read())
    xmin = struct.unpack(f"<{nb}d", open(f"{data}/gauss4k_xmin.bin", "rb").read())
    q = struct.unpack("<256d", open(f"{data}/gauss4k_q.bin", "rb").read())
    py_k1v1 = k1_v1_score_4bit_ref(packed, scale, xmin, q, nb)

    c_out = (ctypes.c_uint32 * 32)()
    p_c, _ = c_mod._buf(f"{data}/gauss4k_packed.bin", ctypes.c_uint8)
    s_c, _ = c_mod._buf(f"{data}/gauss4k_scale.bin", ctypes.c_double)
    x_c, _ = c_mod._buf(f"{data}/gauss4k_xmin.bin", ctypes.c_double)
    q_c, _ = c_mod._buf(f"{data}/gauss4k_q.bin", ctypes.c_double)
    lib.kv_k1_v1_score_4bit(p_c, s_c, x_c, q_c, nb, c_out)
    assert py_k1v1 == list(c_out), "v1 Kernel 1 mismatch"
    print(f"[PASS] Python ref vs C99 v1 Kernel 1 (4096 blocks): EXACT match, top-5={py_k1v1[:5]}")

    # 2. v2 Kernel 1 (4,096 blocks)
    raw_su = open(f"{data}/v2_gauss4k_sign_u.bin", "rb").read()
    nb2 = len(raw_su) // 16
    sign_u = struct.unpack(f"<{2 * nb2}Q", raw_su)
    q_sign = struct.unpack("<8Q", open(f"{data}/v2_gauss4k_q_sign.bin", "rb").read())
    raw_lru = open(f"{data}/v2_gauss4k_lru_bits.bin", "rb").read()
    lru = struct.unpack(f"<{len(raw_lru) // 8}Q", raw_lru)
    lam = struct.unpack("<d", open(f"{data}/v2_gauss4k_lambda.bin", "rb").read())[0]
    py_k1v2 = k1_v2_score_1bit_lru_ref(sign_u, q_sign, lru, lam, nb2)

    su_c, _ = c_mod._buf(f"{data}/v2_gauss4k_sign_u.bin", ctypes.c_uint64)
    qs_c, _ = c_mod._buf(f"{data}/v2_gauss4k_q_sign.bin", ctypes.c_uint64)
    lr_c, _ = c_mod._buf(f"{data}/v2_gauss4k_lru_bits.bin", ctypes.c_uint64)
    lib.kv_k1_v2_score_1bit_lru(su_c, qs_c, lr_c, lam, nb2, c_out)
    assert py_k1v2 == list(c_out), "v2 Kernel 1 mismatch"
    print(f"[PASS] Python ref vs C99 v2 Kernel 1 (4096 blocks): EXACT match, top-5={py_k1v2[:5]}")

    # 3. v2 Kernel 2 (1,024 + 272 + 10 tokens)
    def rd(name, fmt_ch="d"):
        raw = open(f"{data}/v2_k2_1k_{name}.bin", "rb").read()
        sz = 4 if fmt_ch == "I" else 8
        return struct.unpack(f"<{len(raw) // sz}{fmt_ch}", raw)

    ku5 = open(f"{data}/v2_k2_1k_ku5.bin", "rb").read()
    vu4 = open(f"{data}/v2_k2_1k_vu4.bin", "rb").read()
    nu = len(ku5) // 80
    hrel = rd("hrel", "I")
    nh = len(hrel)
    mk1 = rd("mk1")
    nm = len(mk1) // 128
    py_k2v2 = k2_v2_attention_ref(
        ku5, vu4, rd("umeta"), nu,
        rd("kh"), rd("vh"), hrel, nh,
        mk1, rd("mv1"), rd("mM1"), rd("mk2"), rd("mv2"), rd("mM2"),
        rd("mmeta"), rd("mcs"), nm,
        rd("ropecs"), rd("q"), rd("umuk"), rd("hsign"),
    )

    c_y = (ctypes.c_double * 128)()
    ku5_c, _ = c_mod._buf(f"{data}/v2_k2_1k_ku5.bin", ctypes.c_uint8)
    vu4_c, _ = c_mod._buf(f"{data}/v2_k2_1k_vu4.bin", ctypes.c_uint8)
    um_c, _ = c_mod._buf(f"{data}/v2_k2_1k_umeta.bin", ctypes.c_double)
    kh_c, _ = c_mod._buf(f"{data}/v2_k2_1k_kh.bin", ctypes.c_double)
    vh_c, _ = c_mod._buf(f"{data}/v2_k2_1k_vh.bin", ctypes.c_double)
    hr_c, _ = c_mod._buf(f"{data}/v2_k2_1k_hrel.bin", ctypes.c_uint32)
    mk1_c, _ = c_mod._buf(f"{data}/v2_k2_1k_mk1.bin", ctypes.c_double)
    mv1_c, _ = c_mod._buf(f"{data}/v2_k2_1k_mv1.bin", ctypes.c_double)
    mM1_c, _ = c_mod._buf(f"{data}/v2_k2_1k_mM1.bin", ctypes.c_double)
    mk2_c, _ = c_mod._buf(f"{data}/v2_k2_1k_mk2.bin", ctypes.c_double)
    mv2_c, _ = c_mod._buf(f"{data}/v2_k2_1k_mv2.bin", ctypes.c_double)
    mM2_c, _ = c_mod._buf(f"{data}/v2_k2_1k_mM2.bin", ctypes.c_double)
    mm_c, _ = c_mod._buf(f"{data}/v2_k2_1k_mmeta.bin", ctypes.c_double)
    mcs_c, _ = c_mod._buf(f"{data}/v2_k2_1k_mcs.bin", ctypes.c_double)
    rp_c, _ = c_mod._buf(f"{data}/v2_k2_1k_ropecs.bin", ctypes.c_double)
    q_c2, _ = c_mod._buf(f"{data}/v2_k2_1k_q.bin", ctypes.c_double)
    umuk_c, _ = c_mod._buf(f"{data}/v2_k2_1k_umuk.bin", ctypes.c_double)
    hs_c, _ = c_mod._buf(f"{data}/v2_k2_1k_hsign.bin", ctypes.c_double)
    lib.kv_k2_v2_attention(
        ku5_c, vu4_c, um_c, nu, kh_c, vh_c, hr_c, nh,
        mk1_c, mv1_c, mM1_c, mk2_c, mv2_c, mM2_c, mm_c, mcs_c, nm,
        rp_c, q_c2, umuk_c, hs_c, c_y,
    )
    err = max(abs(a - b) for a, b in zip(py_k2v2, c_y))
    assert err < 1e-12, f"v2 Kernel 2 max_err={err}"
    print(f"[PASS] Python ref vs C99 v2 Kernel 2 (1024+272+10): max_err = {err:.2e}")


if __name__ == "__main__":
    main()
