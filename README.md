# Hybrid Sparse + Dyadic KV-Cache Attention Kernels (Rust)

Zero-dependency CPU decode kernels for both **v1** and **v2** of a **hybrid sparse-retrieval + $O(\log t)$ dyadic-summary KV-cache attention mechanism** (RoPE + GQA), implemented in standalone Rust.

> **Attribution:** Based on the KV-cache attention formulation shared by [@whyarethis](https://x.com/whyarethis/status/2136571946267799797) and its v2 revision (Hadamard rotation $U$, 1-bit LRU-aware retrieval, and Chan-Welford downdates).
>
> **Scope:** Standalone CPU decode kernels (`f64` for non-quantized paths, matching the mathematical specification directly) with reproducible benchmarks — not a full `llama.cpp` / `candle` / `vLLM` integration or GPU/Metal kernel.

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
- **$\Pi_B$ fix in v2 retrieval:** The v2 equation applies the low-frequency RoPE mask $\Pi_B$ before Hadamard rotation on keys ($\bar{u}_b = \frac{1}{|b|}\sum U \Pi_B k_j^{(0)}$) but omits $\Pi_B$ on $q_{t,g}^{(0)}$. Since $U$ mixes all coordinates within each $r$-block, `k1_v2_1bit_lru` assumes $\operatorname{sgn}(U \Pi_B q_{t,g}^{(0)})$ so masked high-frequency channels don't pollute the sign bits.
- **RoPE frame note:** Both v1 and v2 compact positions on Branch 1 ($\tilde{p}_t(j) < S + (k + W_B)B$) while evaluating Branch 2 ($\mathcal{M}_t \ominus \mathcal{U}_t$) at the raw distance $t - \bar{p}_b$ without modeling RoPE phase dispersion across large dyadic buckets.

---

## Benchmarks (Apple M3 Pro)

### Kernel 1: GQA Block Scorer + Top-32 ($N = 8{,}192$ blocks = 262,144 tokens @ $B=32$, $G=4$)

| Version & Crate | Method | Pure Rust (`--release`) | Notes |
|---|---|---:|---|
| **v1** (`crates/k1_block_scorer`) | 4-bit exact SIMD upper-bound pruning | **0.0806 ms** | 9.8 ns/block, NEON `vmull_u8` (~97% blocks pruned), bit-exact top-32 |
| **v2** (`crates/k1_v2_1bit_lru`) | **1-bit XNOR+popcount + LRU bonus** | **0.0165 ms** | **4.9× faster than v1 NEON, 2.0 ns/block**, zero external crates |

### Kernel 2: Fused $\mathcal{U}_t$ + Hot $\mathcal{H}_t$ + Dyadic $\mathcal{M}_t \ominus \mathcal{U}_t$ Attention ($2{,}048 + 272 + 12$ tokens, $d=128$)

| Version & Crate | Method | Pure Rust (`--release`) | Notes |
|---|---|---:|---|
| **v1** (`crates/k2_attention`) | 4-way parallel + $Q_3$ factoring + reg-resident V | **0.281–0.333 ms** | Exact `< 1e-10` vs reference |
| **v2** (`crates/k2_v2_hadamard_welford`) | Block-16 FWHT $U$ + $U\mu_K$ + 5-bit K / 4-bit V + Chan-Welford $\diamond^{-1}$ + `exp2` + $U^\top$ | **0.783 ms** | Full v2 pipeline including per-token FWHT & exact Welford downdates |

---

## Quick Start

```bash
chmod +x bench.sh
./bench.sh
```

Or build all 4 zero-dependency Rust crates directly:

```bash
cargo build --release
```

## Layout

```text
├── Cargo.toml                           # Workspace (4 crates, zero external dependencies)
├── bench.sh                             # Generates v1 & v2 data, builds release, runs all 4 benchmarks
├── crates/
│   ├── k1_block_scorer/                 # v1 Kernel 1: 4-bit GQA block scorer (NEON on aarch64)
│   ├── k2_attention/                    # v1 Kernel 2: 3-bit U_t + hot H_t + dyadic M_t\U_t
│   ├── k1_v2_1bit_lru/                  # v2 Kernel 1: 1-bit Hadamard XNOR+popcount + LRU bonus
│   └── k2_v2_hadamard_welford/          # v2 Kernel 2: FWHT U + U*mu_K + Q5/Q4 + Welford diamond^-1 + U^T
└── scripts/                             # Synthetic v1 & v2 dataset generators (Python 3 stdlib only)
```
