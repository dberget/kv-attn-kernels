/*
 * kv_attn.h — Single-header C99 implementation of Hybrid Sparse + Dyadic KV-Cache Attention Kernels (v1 & v2)
 *
 * Zero dependencies (standard C99 + <math.h>; optional ARM64 NEON acceleration when __ARM_NEON is defined).
 *
 * Usage:
 *   In ONE .c file:
 *     #define KV_ATTN_IMPLEMENTATION
 *     #include "kv_attn.h"
 *
 *   Or compile as a shared library for Python ctypes / FFI:
 *     cc -O3 -shared -fPIC -DKV_ATTN_IMPLEMENTATION -x c kv_attn.h -lm -o libkv_attn.dylib
 *
 * Functions:
 *   1. kv_k1_v1_score_4bit(...)      — v1 Kernel 1: 4-bit GQA block scorer + exact top-32 (NEON SIMD upper-bound pruning)
 *   2. kv_k1_v2_score_1bit_lru(...)  — v2 Kernel 1: 1-bit Hadamard XNOR+popcount + LRU bonus + exact top-32
 *   3. kv_k2_v1_attention(...)       — v1 Kernel 2: Fused 3-bit U_t + hot H_t + dyadic M_t\U_t attention (d=128)
 *   4. kv_k2_v2_attention(...)       — v2 Kernel 2: FWHT U + U*mu_K + Q5/Q4 + Chan-Welford downdate + exp2 + U^T (d=128)
 */
#ifndef KV_ATTN_H
#define KV_ATTN_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* v1 Kernel 1: 4-bit GQA low-frequency block scorer + exact top-32 (G=4, d_L=64 -> 32 packed bytes/block) */
void kv_k1_v1_score_4bit(
    const uint8_t *packed,   /* nb * 32 bytes */
    const double  *scale,    /* nb doubles (delta_b) */
    const double  *xmin,     /* nb doubles (x_{-,b}) */
    const double  *q,        /* 4 * 64 = 256 doubles */
    size_t         nb,       /* number of cold blocks */
    uint32_t      *out_idx   /* output: 32 block indices (descending score, ties by smaller index) */
);

/* v2 Kernel 1: 1-bit Hadamard sign XNOR+popcount + LRU bonus + exact top-32 (G=4, d=128 -> 2 u64 words/block) */
void kv_k1_v2_score_1bit_lru(
    const uint64_t *sign_u,   /* nb * 2 u64 words */
    const uint64_t *q_sign,   /* 4 * 2 = 8 u64 words (sgn(U Pi_B q_{t,g}^{(0)})) */
    const uint64_t *lru_bits, /* ceil(nb/64) u64 bitset words */
    double          lambda_t, /* cache-stickiness bonus >= 0 */
    size_t          nb,       /* number of cold blocks */
    uint32_t       *out_idx   /* output: 32 block indices */
);

/* v1 Kernel 2: Fused 3-bit U_t + full-precision H_t + dyadic M_t\U_t attention (d=128, S=16) */
void kv_k2_v1_attention(
    const uint8_t  *ku,       /* nu * 48 bytes (3-bit packed keys) */
    const uint8_t  *vu,       /* nu * 48 bytes (3-bit packed values) */
    const double   *umeta,    /* nu * 4 doubles: (k_sc, k_xm, v_sc, v_xm) */
    size_t          nu,
    const double   *kh,       /* nh * 128 doubles */
    const double   *vh,       /* nh * 128 doubles */
    const uint32_t *hrel,     /* nh u32 relative distances */
    size_t          nh,       /* >= 16 */
    const double   *mk,       /* nm * 128 doubles */
    const double   *mv,       /* nm * 128 doubles */
    const double   *mvar,     /* nm * 128 doubles */
    const double   *mmeta,    /* nm * 3 doubles: (m_b, g_b, unused) */
    const double   *mcs,      /* nm * 128 doubles: RoPE (cos, sin) pairs */
    size_t          nm,
    const double   *ropecs,   /* p_max * 128 doubles */
    const double   *q,        /* 128 doubles */
    double         *out       /* output: 128 doubles */
);

/* v2 Kernel 2: Block-16 FWHT U + U*mu_K + 5-bit K / 4-bit V + Chan-Welford downdate + exp2 + final U^T (d=128, S=16) */
void kv_k2_v2_attention(
    const uint8_t  *ku5,      /* nu * 80 bytes (5-bit packed keys) */
    const uint8_t  *vu4,      /* nu * 64 bytes (4-bit packed values) */
    const double   *umeta,    /* nu * 4 doubles: (k_sc, k_xm, v_sc, v_xm) */
    size_t          nu,
    const double   *kh,       /* nh * 128 doubles (Hadamard space) */
    const double   *vh,       /* nh * 128 doubles (Hadamard space) */
    const uint32_t *hrel,     /* nh u32 relative distances */
    size_t          nh,       /* >= 16 */
    const double   *mk1,      /* nm * 128 doubles */
    const double   *mv1,      /* nm * 128 doubles */
    const double   *mM1,      /* nm * 128 doubles */
    const double   *mk2,      /* nm * 128 doubles */
    const double   *mv2,      /* nm * 128 doubles */
    const double   *mM2,      /* nm * 128 doubles */
    const double   *mmeta,    /* nm * 3 doubles: (m1, m2, g_b) */
    const double   *mcs,      /* nm * 128 doubles */
    size_t          nm,
    const double   *ropecs,   /* p_max * 128 doubles */
    const double   *q,        /* 128 doubles */
    const double   *umuk,     /* 128 doubles (U * mu_K) */
    const double   *hsign,    /* 128 doubles (+1 / -1) */
    double         *out       /* output: 128 doubles */
);

#ifdef __cplusplus
}
#endif

#ifdef KV_ATTN_IMPLEMENTATION

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define KV_HAS_NEON 1
#else
#define KV_HAS_NEON 0
#endif

static inline int kv_popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (int)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

static inline uint8_t kv_quant_ceil_u8(double v, double lo, double alpha) {
    double f = (v - lo) / alpha;
    long long fi = (long long)floor(f);
    if (f > (double)fi) fi += 1;
    if (fi < 0) fi = 0;
    if (fi > 255) fi = 255;
    return (uint8_t)fi;
}

static inline void kv_top32_insert(double *top_s, uint32_t *out_idx, int *count, double score, uint32_t idx) {
    int pos = (*count < 32) ? *count : 31;
    if (*count < 32) (*count)++;
    while (pos > 0 && score > top_s[pos - 1]) {
        top_s[pos] = top_s[pos - 1];
        out_idx[pos] = out_idx[pos - 1];
        pos--;
    }
    top_s[pos] = score;
    out_idx[pos] = idx;
}

/* ============================================================================
 * 1. v1 Kernel 1: 4-bit GQA block scorer + exact SIMD upper-bound pruning
 * ============================================================================ */
void kv_k1_v1_score_4bit(
    const uint8_t *packed,
    const double  *scale,
    const double  *xmin,
    const double  *q,
    size_t         nb,
    uint32_t      *out_idx
) {
    double top_s[32];
    for (int i = 0; i < 32; i++) { top_s[i] = -1e300; out_idx[i] = 0; }

    uint8_t q_lo0[4][16], q_hi0[4][16], q_lo1[4][16], q_hi1[4][16];
    double qmin[4], qalpha[4], qsum[4];

    for (int g = 0; g < 4; g++) {
        const double *qg = q + g * 64;
        double lo = qg[0], hi = qg[0], qs = 0.0;
        for (int i = 0; i < 64; i++) {
            if (qg[i] < lo) lo = qg[i];
            if (qg[i] > hi) hi = qg[i];
            qs += qg[i];
        }
        qmin[g] = lo;
        qsum[g] = qs;
        double alpha = (hi - lo) / 255.0;
        qalpha[g] = alpha;
        if (alpha > 0.0) {
            for (int j = 0; j < 16; j++) {
                q_lo0[g][j] = kv_quant_ceil_u8(qg[2 * j],      lo, alpha);
                q_hi0[g][j] = kv_quant_ceil_u8(qg[2 * j + 1],  lo, alpha);
                q_lo1[g][j] = kv_quant_ceil_u8(qg[32 + 2 * j], lo, alpha);
                q_hi1[g][j] = kv_quant_ceil_u8(qg[33 + 2 * j], lo, alpha);
            }
        } else {
            memset(q_lo0[g], 0, 16);
            memset(q_hi0[g], 0, 16);
            memset(q_lo1[g], 0, 16);
            memset(q_hi1[g], 0, 16);
        }
    }

#if KV_HAS_NEON
    uint8x16_t ulo0[4], uhi0[4], ulo1[4], uhi1[4];
    for (int g = 0; g < 4; g++) {
        ulo0[g] = vld1q_u8(q_lo0[g]);
        uhi0[g] = vld1q_u8(q_hi0[g]);
        ulo1[g] = vld1q_u8(q_lo1[g]);
        uhi1[g] = vld1q_u8(q_hi1[g]);
    }
    uint8x16_t mask15 = vdupq_n_u8(15);
#endif

    int count = 0;
    double thresh = -1e300;
    double thresh_prune = -1e300;

    for (size_t b = 0; b < nb; b++) {
        const uint8_t *bp = packed + b * 32;
        double sc = scale[b];
        double xm = xmin[b];
        int do_exact = 1;

        if (count >= 32 && sc >= 0.0) {
            double ub_best = -1e300;
#if KV_HAS_NEON
            uint8x16_t raw0 = vld1q_u8(bp);
            uint8x16_t raw1 = vld1q_u8(bp + 16);
            uint8x16_t lo0 = vandq_u8(raw0, mask15);
            uint8x16_t hi0 = vshrq_n_u8(raw0, 4);
            uint8x16_t lo1 = vandq_u8(raw1, mask15);
            uint8x16_t hi1 = vshrq_n_u8(raw1, 4);
            double cb = (double)vaddlvq_u8(vaddq_u8(vaddq_u8(lo0, hi0), vaddq_u8(lo1, hi1)));

            uint16x8_t p[4];
            for (int g = 0; g < 4; g++) {
                uint16x8_t plo = vaddq_u16(
                    vaddq_u16(vmull_u8(vget_low_u8(lo0), vget_low_u8(ulo0[g])),
                              vmull_u8(vget_low_u8(hi0), vget_low_u8(uhi0[g]))),
                    vaddq_u16(vmull_u8(vget_low_u8(lo1), vget_low_u8(ulo1[g])),
                              vmull_u8(vget_low_u8(hi1), vget_low_u8(uhi1[g]))));
                uint16x8_t phi = vaddq_u16(
                    vaddq_u16(vmull_high_u8(lo0, ulo0[g]), vmull_high_u8(hi0, uhi0[g])),
                    vaddq_u16(vmull_high_u8(lo1, ulo1[g]), vmull_high_u8(hi1, uhi1[g])));
                p[g] = vaddq_u16(plo, phi);
            }
            for (int g = 0; g < 4; g++) {
                double du = (double)vaddlvq_u16(p[g]);
                double ub = sc * (qmin[g] * cb + qalpha[g] * du) + xm * qsum[g];
                if (ub > ub_best) ub_best = ub;
            }
#else
            uint32_t csum = 0;
            uint32_t du[4] = {0, 0, 0, 0};
            for (int j = 0; j < 16; j++) {
                uint8_t b0 = bp[j], b1 = bp[j + 16];
                uint32_t l0 = b0 & 15, h0 = b0 >> 4, l1 = b1 & 15, h1 = b1 >> 4;
                csum += l0 + h0 + l1 + h1;
                for (int g = 0; g < 4; g++) {
                    du[g] += l0 * q_lo0[g][j] + h0 * q_hi0[g][j]
                           + l1 * q_lo1[g][j] + h1 * q_hi1[g][j];
                }
            }
            double cb = (double)csum;
            for (int g = 0; g < 4; g++) {
                double ub = sc * (qmin[g] * cb + qalpha[g] * (double)du[g]) + xm * qsum[g];
                if (ub > ub_best) ub_best = ub;
            }
#endif
            if (ub_best <= thresh_prune) do_exact = 0;
        }

        if (do_exact) {
            double d[4] = {0.0, 0.0, 0.0, 0.0};
            for (int j = 0; j < 32; j++) {
                uint8_t byte = bp[j];
                double c0 = (double)(byte & 15);
                double c1 = (double)(byte >> 4);
                int i0 = 2 * j;
                for (int g = 0; g < 4; g++) {
                    const double *qg = q + g * 64;
                    d[g] += qg[i0] * c0 + qg[i0 + 1] * c1;
                }
            }
            double best = -1e300;
            for (int g = 0; g < 4; g++) {
                double s = sc * d[g] + xm * qsum[g];
                if (s > best) best = s;
            }
            if (count < 32 || best > thresh) {
                kv_top32_insert(top_s, out_idx, &count, best, (uint32_t)b);
                if (count == 32) {
                    thresh = top_s[31];
                    thresh_prune = thresh - (fabs(thresh) + 1.0) * 1e-11;
                }
            }
        }
    }
}

/* ============================================================================
 * 2. v2 Kernel 1: 1-bit Hadamard XNOR+popcount + LRU bonus + exact top-32
 * ============================================================================ */
static inline int kv_update_hcut(double th, double bonus) {
    double rhs = (128.0 + bonus - th) * 0.5;
    int fl = (int)floor(rhs);
    return (rhs > (double)fl) ? fl : (fl - 1);
}

void kv_k1_v2_score_1bit_lru(
    const uint64_t *sign_u,
    const uint64_t *q_sign,
    const uint64_t *lru_bits,
    double          lambda_t,
    size_t          nb,
    uint32_t       *out_idx
) {
    double top_s[32];
    for (int i = 0; i < 32; i++) { top_s[i] = -1e300; out_idx[i] = 0; }

    uint64_t q0_0 = q_sign[0], q1_0 = q_sign[1];
    uint64_t q0_1 = q_sign[2], q1_1 = q_sign[3];
    uint64_t q0_2 = q_sign[4], q1_2 = q_sign[5];
    uint64_t q0_3 = q_sign[6], q1_3 = q_sign[7];

    double lam_pos = (lambda_t > 0.0) ? lambda_t : 0.0;
    int count = 0;
    double thresh = -1e300;
    int hcut_miss = 128, hcut_hit = 128;

    size_t nwords = (nb + 63) / 64;
    for (size_t w = 0; w < nwords; w++) {
        size_t b_start = w << 6;
        size_t b_end = b_start + 64;
        if (b_end > nb) b_end = nb;
        uint64_t lword = lru_bits[w];

        if (lword == 0 && count >= 32) {
            for (size_t b = b_start; b < b_end; b++) {
                uint64_t b0 = sign_u[b * 2], b1 = sign_u[b * 2 + 1];
                int h0 = kv_popcnt64(b0 ^ q0_0) + kv_popcnt64(b1 ^ q1_0);
                int h1 = kv_popcnt64(b0 ^ q0_1) + kv_popcnt64(b1 ^ q1_1);
                int h2 = kv_popcnt64(b0 ^ q0_2) + kv_popcnt64(b1 ^ q1_2);
                int h3 = kv_popcnt64(b0 ^ q0_3) + kv_popcnt64(b1 ^ q1_3);
                int hmin = h0 < h1 ? h0 : h1;
                int h23  = h2 < h3 ? h2 : h3;
                if (h23 < hmin) hmin = h23;
                if (hmin <= hcut_miss) {
                    double score = (double)(128 - (hmin << 1));
                    if (score > thresh) {
                        kv_top32_insert(top_s, out_idx, &count, score, (uint32_t)b);
                        thresh = top_s[31];
                        hcut_miss = kv_update_hcut(thresh, 0.0);
                        hcut_hit  = kv_update_hcut(thresh, lam_pos);
                    }
                }
            }
        } else {
            for (size_t b = b_start; b < b_end; b++) {
                uint64_t b0 = sign_u[b * 2], b1 = sign_u[b * 2 + 1];
                int h0 = kv_popcnt64(b0 ^ q0_0) + kv_popcnt64(b1 ^ q1_0);
                int h1 = kv_popcnt64(b0 ^ q0_1) + kv_popcnt64(b1 ^ q1_1);
                int h2 = kv_popcnt64(b0 ^ q0_2) + kv_popcnt64(b1 ^ q1_2);
                int h3 = kv_popcnt64(b0 ^ q0_3) + kv_popcnt64(b1 ^ q1_3);
                int hmin = h0 < h1 ? h0 : h1;
                int h23  = h2 < h3 ? h2 : h3;
                if (h23 < hmin) hmin = h23;
                if (count < 32 || hmin <= hcut_hit) {
                    int in_lru = (int)((lword >> (b & 63)) & 1ULL);
                    double score = (double)(128 - (hmin << 1)) + (in_lru ? lambda_t : 0.0);
                    if (count < 32 || score > thresh) {
                        kv_top32_insert(top_s, out_idx, &count, score, (uint32_t)b);
                        if (count == 32) {
                            thresh = top_s[31];
                            hcut_miss = kv_update_hcut(thresh, 0.0);
                            hcut_hit  = kv_update_hcut(thresh, lam_pos);
                        }
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * 3. v1 Kernel 2: Fused 3-bit U_t + hot H_t + dyadic M_t\U_t attention (d=128)
 * ============================================================================ */
void kv_k2_v1_attention(
    const uint8_t  *ku,
    const uint8_t  *vu,
    const double   *umeta,
    size_t          nu,
    const double   *kh,
    const double   *vh,
    const uint32_t *hrel,
    size_t          nh,
    const double   *mk,
    const double   *mv,
    const double   *mvar,
    const double   *mmeta,
    const double   *mcs,
    size_t          nm,
    const double   *ropecs,
    const double   *q,
    double         *out
) {
    const double inv_sqrt_d = 0.08838834764831845;
    const double inv_2d = 0.00390625;
    size_t w_rec = nh - 16;
    size_t dp0 = w_rec + nu - 1;

    double *u_logits = (double *)malloc((nu + 1) * sizeof(double));
    double *u_wv     = (double *)malloc((nu + 1) * sizeof(double));
    double *h_logits = (double *)malloc((nh + 1) * sizeof(double));
    double *m_logits = (double *)malloc((nm + 1) * sizeof(double));

    double max_s = -1e300;

    /* Pass 1a: 3-bit K scoring for U_t */
    for (size_t j = 0; j < nu; j++) {
        const uint8_t *kp = ku + j * 48;
        const double *rp = ropecs + (dp0 - j) * 128;
        double ksc = umeta[j * 4], kxm = umeta[j * 4 + 1];
        double dot = 0.0, rsum = 0.0;
        for (int grp = 0; grp < 16; grp++) {
            uint32_t bits = (uint32_t)kp[grp * 3]
                          | ((uint32_t)kp[grp * 3 + 1] << 8)
                          | ((uint32_t)kp[grp * 3 + 2] << 16);
            for (int p = 0; p < 4; p++) {
                int idx = (grp * 4 + p) * 2;
                double cs = rp[idx], sn = rp[idx + 1];
                double q0 = q[idx], q1 = q[idx + 1];
                double rq0 = cs * q0 - sn * q1;
                double rq1 = sn * q0 + cs * q1;
                double c0 = (double)((bits >> (p * 6)) & 7u);
                double c1 = (double)((bits >> (p * 6 + 3)) & 7u);
                dot += rq0 * c0 + rq1 * c1;
                rsum += rq0 + rq1;
            }
        }
        double logit = (ksc * dot + kxm * rsum) * inv_sqrt_d;
        u_logits[j] = logit;
        if (logit > max_s) max_s = logit;
    }

    /* Pass 1b: Hot full-precision H_t */
    for (size_t j = 0; j < nh; j++) {
        const double *kp = kh + j * 128;
        const double *rp = ropecs + (size_t)hrel[j] * 128;
        double dot = 0.0;
        for (int m = 0; m < 64; m++) {
            int idx = m * 2;
            double cs = rp[idx], sn = rp[idx + 1];
            double q0 = q[idx], q1 = q[idx + 1];
            double rq0 = cs * q0 - sn * q1;
            double rq1 = sn * q0 + cs * q1;
            dot += rq0 * kp[idx] + rq1 * kp[idx + 1];
        }
        double logit = dot * inv_sqrt_d;
        h_logits[j] = logit;
        if (logit > max_s) max_s = logit;
    }

    /* Pass 1c: Dyadic background M_t \ U_t */
    for (size_t b = 0; b < nm; b++) {
        const double *kp = mk + b * 128;
        const double *vp = mvar + b * 128;
        const double *rp = mcs + b * 128;
        double gb = mmeta[b * 3 + 1];
        double dot = 0.0, var_q = 0.0;
        for (int m = 0; m < 64; m++) {
            int idx = m * 2;
            double cs = rp[idx], sn = rp[idx + 1];
            double q0 = q[idx], q1 = q[idx + 1];
            double rq0 = cs * q0 - sn * q1;
            double rq1 = sn * q0 + cs * q1;
            dot += rq0 * kp[idx] + rq1 * kp[idx + 1];
            var_q += rq0 * rq0 * vp[idx] + rq1 * rq1 * vp[idx + 1];
        }
        double logit = dot * inv_sqrt_d + gb * inv_2d * var_q;
        m_logits[b] = logit;
        if (logit > max_s) max_s = logit;
    }

    /* Pass 2a: Register-resident 3-bit V accumulation */
    double z_sum = 0.0, vxm_acc = 0.0;
    for (size_t j = 0; j < nu; j++) {
        double w = exp(u_logits[j] - max_s);
        z_sum += w;
        vxm_acc += w * umeta[j * 4 + 3];
        u_wv[j] = w * umeta[j * 4 + 2];
    }
    for (int grp = 0; grp < 16; grp++) {
        double a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (size_t j = 0; j < nu; j++) {
            const uint8_t *vp = vu + j * 48 + grp * 3;
            uint32_t bits = (uint32_t)vp[0] | ((uint32_t)vp[1] << 8) | ((uint32_t)vp[2] << 16);
            double wv = u_wv[j];
            for (int t = 0; t < 8; t++) a[t] += wv * (double)((bits >> (t * 3)) & 7u);
        }
        for (int t = 0; t < 8; t++) out[grp * 8 + t] = a[t];
    }

    /* Pass 2b: Hot V */
    for (size_t j = 0; j < nh; j++) {
        double w = exp(h_logits[j] - max_s);
        z_sum += w;
        const double *vp = vh + j * 128;
        for (int d = 0; d < 128; d++) out[d] += w * vp[d];
    }

    /* Pass 2c: Dyadic V */
    for (size_t b = 0; b < nm; b++) {
        double mb = mmeta[b * 3];
        double w = mb * exp(m_logits[b] - max_s);
        z_sum += w;
        const double *vp = mv + b * 128;
        for (int d = 0; d < 128; d++) out[d] += w * vp[d];
    }

    double inv_z = 1.0 / z_sum;
    for (int d = 0; d < 128; d++) out[d] = (out[d] + vxm_acc) * inv_z;

    free(u_logits);
    free(u_wv);
    free(h_logits);
    free(m_logits);
}

/* ============================================================================
 * 4. v2 Kernel 2: Block-16 FWHT U + U*mu_K + Q5/Q4 + Chan-Welford + exp2 + U^T
 * ============================================================================ */
static inline void kv_fwht16(double *x) {
    for (int i = 0; i < 16; i += 2) { double a = x[i], b = x[i + 1]; x[i] = a + b; x[i + 1] = a - b; }
    for (int i = 0; i < 16; i += 4)
        for (int j = 0; j < 2; j++) { double a = x[i + j], b = x[i + j + 2]; x[i + j] = a + b; x[i + j + 2] = a - b; }
    for (int i = 0; i < 16; i += 8)
        for (int j = 0; j < 4; j++) { double a = x[i + j], b = x[i + j + 4]; x[i + j] = a + b; x[i + j + 4] = a - b; }
    for (int j = 0; j < 8; j++) { double a = x[j], b = x[j + 8]; x[j] = 0.25 * (a + b); x[j + 8] = 0.25 * (a - b); }
}

static inline void kv_make_uq(const double *rp, const double *q, const double *hsign, double *qt) {
    for (int blk = 0; blk < 128; blk += 16) {
        for (int p = 0; p < 8; p++) {
            int idx = blk + 2 * p;
            double cs = rp[idx], sn = rp[idx + 1];
            double q0 = q[idx], q1 = q[idx + 1];
            qt[idx]     = hsign[idx]     * (cs * q0 - sn * q1);
            qt[idx + 1] = hsign[idx + 1] * (sn * q0 + cs * q1);
        }
        kv_fwht16(qt + blk);
    }
}

void kv_k2_v2_attention(
    const uint8_t  *ku5,
    const uint8_t  *vu4,
    const double   *umeta,
    size_t          nu,
    const double   *kh,
    const double   *vh,
    const uint32_t *hrel,
    size_t          nh,
    const double   *mk1,
    const double   *mv1,
    const double   *mM1,
    const double   *mk2,
    const double   *mv2,
    const double   *mM2,
    const double   *mmeta,
    const double   *mcs,
    size_t          nm,
    const double   *ropecs,
    const double   *q,
    const double   *umuk,
    const double   *hsign,
    double         *out
) {
    const double alpha_d = 0.12751743082459868;       /* log2(e) / sqrt(128) */
    const double inv_2d_log2e = 0.005635527503472513; /* log2(e) / (2 * 128) */
    size_t w_rec = nh - 16;
    size_t dp0 = w_rec + nu - 1;

    double *u_logits = (double *)malloc((nu + 1) * sizeof(double));
    double *u_wv     = (double *)malloc((nu + 1) * sizeof(double));
    double *h_logits = (double *)malloc((nh + 1) * sizeof(double));
    double *m_logits = (double *)malloc((nm + 1) * sizeof(double));
    double qt[128];
    double max_s = -1e300;

    /* Pass 1a: 5-bit K scoring in Hadamard space + U*mu_K */
    for (size_t j = 0; j < nu; j++) {
        kv_make_uq(ropecs + (dp0 - j) * 128, q, hsign, qt);
        const uint8_t *kp = ku5 + j * 80;
        double ksc = umeta[j * 4], kxm = umeta[j * 4 + 1];
        double dot = 0.0, qsum = 0.0, cmuk = 0.0;
        for (int grp = 0; grp < 16; grp++) {
            const uint8_t *gp = kp + grp * 5;
            uint64_t bits = (uint64_t)gp[0]
                          | ((uint64_t)gp[1] << 8)
                          | ((uint64_t)gp[2] << 16)
                          | ((uint64_t)gp[3] << 24)
                          | ((uint64_t)gp[4] << 32);
            int dbase = grp * 8;
            for (int t = 0; t < 8; t++) {
                double qv = qt[dbase + t];
                dot  += qv * (double)((bits >> (t * 5)) & 31ULL);
                qsum += qv;
                cmuk += qv * umuk[dbase + t];
            }
        }
        double logit = alpha_d * (ksc * dot + kxm * qsum + cmuk);
        u_logits[j] = logit;
        if (logit > max_s) max_s = logit;
    }

    /* Pass 1b: Hot H_t */
    for (size_t j = 0; j < nh; j++) {
        kv_make_uq(ropecs + (size_t)hrel[j] * 128, q, hsign, qt);
        const double *kp = kh + j * 128;
        double dot = 0.0;
        for (int i = 0; i < 128; i++) dot += qt[i] * (kp[i] + umuk[i]);
        double logit = alpha_d * dot;
        h_logits[j] = logit;
        if (logit > max_s) max_s = logit;
    }

    /* Pass 1c: Dyadic M_t \ U_t with exact Chan-Welford downdate */
    for (size_t b = 0; b < nm; b++) {
        kv_make_uq(mcs + b * 128, q, hsign, qt);
        double m1 = mmeta[b * 3], m2 = mmeta[b * 3 + 1], gb = mmeta[b * 3 + 2];
        double mp = m1 - m2;
        double inv_mp = 1.0 / mp;
        double coef = (m2 > 0.0) ? (m1 * m2 * inv_mp) : 0.0;
        const double *k1p = mk1 + b * 128, *M1p = mM1 + b * 128;
        const double *k2p = mk2 + b * 128, *M2p = mM2 + b * 128;
        double dot = 0.0, var_q = 0.0;
        for (int i = 0; i < 128; i++) {
            double qv = qt[i];
            if (m2 > 0.0) {
                double dk = k2p[i] - k1p[i];
                double kp = (m1 * k1p[i] - m2 * k2p[i]) * inv_mp;
                double Mp = (M1p[i] - M2p[i]) - coef * dk * dk;
                double vp = (Mp > 0.0) ? (Mp * inv_mp) : 0.0;
                dot += qv * (kp + umuk[i]);
                var_q += qv * qv * vp;
            } else {
                double vp = (M1p[i] > 0.0) ? (M1p[i] * inv_mp) : 0.0;
                dot += qv * (k1p[i] + umuk[i]);
                var_q += qv * qv * vp;
            }
        }
        double logit = alpha_d * dot + gb * inv_2d_log2e * var_q;
        m_logits[b] = logit;
        if (logit > max_s) max_s = logit;
    }

    /* Pass 2a: Base-2 exp2 + register-resident 4-bit V */
    double z_sum = 0.0, vxm_acc = 0.0;
    for (size_t j = 0; j < nu; j++) {
        double w = exp2(u_logits[j] - max_s);
        z_sum += w;
        vxm_acc += w * umeta[j * 4 + 3];
        u_wv[j] = w * umeta[j * 4 + 2];
    }
    for (int grp = 0; grp < 16; grp++) {
        double a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (size_t j = 0; j < nu; j++) {
            const uint8_t *vp = vu4 + j * 64 + grp * 4;
            double wv = u_wv[j];
            for (int k = 0; k < 4; k++) {
                uint8_t byte = vp[k];
                a[2 * k]     += wv * (double)(byte & 15);
                a[2 * k + 1] += wv * (double)(byte >> 4);
            }
        }
        for (int t = 0; t < 8; t++) out[grp * 8 + t] = a[t];
    }

    /* Pass 2b: Hot V */
    for (size_t j = 0; j < nh; j++) {
        double w = exp2(h_logits[j] - max_s);
        z_sum += w;
        const double *vp = vh + j * 128;
        for (int d = 0; d < 128; d++) out[d] += w * vp[d];
    }

    /* Pass 2c: Downdated dyadic V */
    for (size_t b = 0; b < nm; b++) {
        double m1 = mmeta[b * 3], m2 = mmeta[b * 3 + 1];
        double mp = m1 - m2;
        double w = mp * exp2(m_logits[b] - max_s);
        z_sum += w;
        const double *v1p = mv1 + b * 128, *v2p = mv2 + b * 128;
        if (m2 > 0.0) {
            double inv_mp = 1.0 / mp;
            for (int d = 0; d < 128; d++) out[d] += w * ((m1 * v1p[d] - m2 * v2p[d]) * inv_mp);
        } else {
            for (int d = 0; d < 128; d++) out[d] += w * v1p[d];
        }
    }

    /* Normalize by Z_t and apply final inverse Hadamard U^T = diag(s) (I_8 x (1/4) H_16) */
    double inv_z = 1.0 / z_sum;
    for (int d = 0; d < 128; d++) qt[d] = (out[d] + vxm_acc) * inv_z;
    for (int blk = 0; blk < 128; blk += 16) {
        kv_fwht16(qt + blk);
        for (int j = 0; j < 16; j++) out[blk + j] = hsign[blk + j] * qt[blk + j];
    }

    free(u_logits);
    free(u_wv);
    free(h_logits);
    free(m_logits);
}

#endif /* KV_ATTN_IMPLEMENTATION */
#endif /* KV_ATTN_H */
