# Hybrid Sparse + Dyadic KV-Cache Attention Kernels (C99, Python & Rust)

Zero-dependency CPU decode kernels for both **v1** and **v2** of a **hybrid sparse-retrieval + $O(\log t)$ dyadic-summary KV-cache attention mechanism** (RoPE + GQA), available as:
- **Single-header C99** ([`c/kv_attn.h`](c/kv_attn.h)) — drop-in for C/C++/`llama.cpp`, with ARM64 NEON + portable C99 fallback
- **Readable pure-Python reference** ([`python/reference.py`](python/reference.py)) — zero dependencies (Python 3 stdlib only), 1-to-1 with the math + Chan-Welford round-trip & C99 cross-check
- **Python `ctypes` wrapper** ([`python/kv_attn.py`](python/kv_attn.py)) — auto-compiles `c/kv_attn.h` with `cc -O3` (no Rust or `pip` packages required)
- **Standalone Rust workspace** (`crates/`) — zero external crates

> **Attribution & Upstream Projects:** v1 is based on the `FoldKV` / `MonoidFoldCache` formulation shared by [@whyarethis](https://x.com/whyarethis/status/2136571946267799797) ([launch thread](https://x.com/whyarethis/status/2136639054125089134)); v2 implements a community revision from the thread (Hadamard rotation $U$, 1-bit LRU-aware retrieval, Q5/Q4, and Chan-Welford downdates).
> - Full PyTorch / HuggingFace implementation & model benchmarks: **[`project-89/coherence-llm`](https://github.com/project-89/coherence-llm)**
> - Compiled `llama.cpp` runtime fork (`--fold-kv` / `--fold-unfold`): **[`project-89/llama.cpp-fold`](https://github.com/project-89/llama.cpp-fold)**
>
> **Scope:** Standalone CPU decode kernels (`f64` for non-quantized paths, matching the mathematical specification directly) with reproducible benchmarks and cross-language verification — focused on the quantized block-retrieval and fused-attention hot loops rather than a full model runtime.

---

## Formulation Overview (v1 → v2)

At decode step $t$, past tokens $[0, t]$ are partitioned into three **disjoint** regions (zero double-counting, exact probability-mass conservation):

1. **Hot set ($\mathcal{H}_t$):** $S$ attention sinks + $W_B$ recent blocks in full precision, with contiguous remapped RoPE positions $\tilde{p}_t(j) < S + (k + W_B)B$.
2. **Retrieved cold blocks ($\mathcal{U}_t = \bigcup_{b \in \mathcal{B}_t} b$):** Top-$k$ cold blocks selected by GQA max-pooled low-frequency ($\theta_m(B-1) < \pi/2$) block scoring:
   - **v1:** 4-bit centroid scoring ($Q_4$), retrieved KV at $(Q_3(k), Q_3(v))$.
   - **v2:** **1-bit Hadamard sign scoring** (XNOR + popcount) with **primal-dual LRU cache bonus** $\lambda_t \mathbf{1}[b \in \mathcal{R}_t]$, retrieved KV in Hadamard-rotated space at $(Q_5(Uk), Q_4(Uv))$ with key mean-centering $U\mu_K$.
3. **Background dyadic summaries ($\mathcal{M}_t \ominus \mathcal{U}_t$):** At most $\lfloor \log_2(s_t - S) \rfloor + 1$ binary-counter merged buckets with retrieved blocks' sufficient statistics subtracted out, plus a 2nd-order Gaussian MGF variance correction $\Delta_b$:
   - **v1:** Raw additive sufficient statistics $(m_b, S^k, S^v, S^p, S^{k2})$.
   - **v2:** Numerically stable **Chan's parallel Welford merge ($\diamond$) & exact inverse-Welford downdate ($\diamond^{-1}$)**, base-2 softmax, and a single final inverse Walsh-Hadamard transform $U^\top$ on $y_t$.

### Implementation Notes & Technical Caveats
- **$\Pi_B$ fix in v2 retrieval:** The v2 equation applies the low-frequency RoPE mask $\Pi_B$ before Hadamard rotation on keys ($\bar{u}_b = \frac{1}{|b|}\sum U \Pi_B k_j^{(0)}$) but omits $\Pi_B$ on $q_{t,g}^{(0)}$. Since $U$ mixes all coordinates within each $r$-block, our v2 Kernel 1 assumes $\operatorname{sgn}(U \Pi_B q_{t,g}^{(0)})$ so masked high-frequency channels don't pollute the sign bits.
- **RoPE frame note:** Both v1 and v2 compact positions on Branch 1 ($\tilde{p}_t(j) < S + (k + W_B)B$) while evaluating Branch 2 ($\mathcal{M}_t \ominus \mathcal{U}_t$) at the raw distance $t - \bar{p}_b$ without modeling RoPE phase dispersion across large dyadic buckets.

---

## Benchmarks (Apple M3 Pro)

### Kernel 1: GQA Block Scorer + Top-32 ($N = 8{,}192$ blocks = 262,144 tokens @ $B=32$, $G=4$)

| Version | Method | C99 / Python `ctypes` | Rust (`--release`) | Notes |
|---|---|---:|---:|---|
| **v1** | 4-bit exact SIMD upper-bound pruning | **0.0650 ms** | **0.0806 ms** | **7.9 ns/block**, NEON `vmull_u8` (~97% pruned), bit-exact top-32 |
| **v2** | **1-bit XNOR+popcount + LRU bonus** | **0.0181 ms** | **0.0165 ms** | **2.0 ns/block**, zero external deps |

### Kernel 2: Fused $\mathcal{U}_t$ + Hot $\mathcal{H}_t$ + Dyadic $\mathcal{M}_t \ominus \mathcal{U}_t$ Attention ($2{,}048 + 272 + 12$ tokens, $d=128$)

| Version | Method | C99 / Python `ctypes` | Rust (`--release`) | Notes |
|---|---|---:|---:|---|
| **v1** | 3-bit K/V factoring + reg-resident V | **0.1782 ms** | **0.281–0.333 ms** | C99 vs Rust max error `1.67e-16` |
| **v2** | Block-16 FWHT $U$ + $U\mu_K$ + 5-bit K / 4-bit V + Chan-Welford $\diamond^{-1}$ + `exp2` + $U^\top$ | **0.9642 ms** | **0.783 ms** | C99 vs Rust max error `1.11e-16` |

---

## Quick Start

### Python / C99 (No Rust required — just `python3` + `cc`)
```bash
python3 python/reference.py   # pure-Python math reference + Welford & C99 verification
python3 python/kv_attn.py     # compiles c/kv_attn.h (-O3) and benchmarks all 4 kernels via ctypes
```

### C / C++ Single-Header Integration
```c
#define KV_ATTN_IMPLEMENTATION
#include "c/kv_attn.h"
```

### Rust Workspace
```bash
chmod +x bench.sh
./bench.sh
```

## Layout

```text
├── c/
│   └── kv_attn.h                        # Single-header C99 implementation (v1 & v2, NEON + portable)
├── python/
│   ├── reference.py                     # Pure-Python stdlib reference (1-to-1 with equations + tests)
│   └── kv_attn.py                       # Auto-compiling Python ctypes wrapper, benchmark & cross-check
├── Cargo.toml                           # Rust workspace (4 crates, zero external dependencies)
├── bench.sh                             # Rust benchmark runner
├── crates/
│   ├── k1_block_scorer/                 # v1 Kernel 1: 4-bit GQA block scorer (NEON)
│   ├── k2_attention/                    # v1 Kernel 2: 3-bit U_t + hot H_t + dyadic M_t\U_t
│   ├── k1_v2_1bit_lru/                  # v2 Kernel 1: 1-bit Hadamard XNOR+popcount + LRU bonus
│   └── k2_v2_hadamard_welford/          # v2 Kernel 2: FWHT U + U*mu_K + Q5/Q4 + Welford diamond^-1 + U^T
└── scripts/                             # Synthetic v1 & v2 dataset generators (Python 3 stdlib only)
```
