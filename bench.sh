#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "==> Generating synthetic v1 & v2 test datasets..."
python3 scripts/gen_k1_data.py
python3 scripts/gen_k2_data.py
python3 scripts/gen_v2_k1_data.py
python3 scripts/gen_v2_k2_data.py

echo "==> Building all 4 release binaries (zero external dependencies)..."
cargo build --release

echo ""
echo "==> [v1] Kernel 1: 4-bit GQA block scorer + top-32 (8,192 blocks = 262K tokens @ B=32, NEON)"
./target/release/k1_block_scorer \
  packed=data/spiky8k_packed.bin \
  scale=data/spiky8k_scale.bin \
  xmin=data/spiky8k_xmin.bin \
  q=data/spiky8k_q.bin \
  --clock

echo ""
echo "==> [v2] Kernel 1: 1-bit Hadamard XNOR+popcount + LRU bonus + top-32 (8,192 blocks = 262K tokens @ B=32)"
./target/release/k1_v2_1bit_lru \
  sign_u=data/v2_spiky8k_sign_u.bin \
  q_sign=data/v2_spiky8k_q_sign.bin \
  lru_bits=data/v2_spiky8k_lru_bits.bin \
  lambda=data/v2_spiky8k_lambda.bin \
  --clock

echo ""
echo "==> [v1] Kernel 2: Fused 3-bit U_t (2,048) + hot H_t (272) + dyadic M_t\\U_t (12) attention (d=128)"
./target/release/k2_attention \
  ku=data/k2_2k_ku.bin \
  vu=data/k2_2k_vu.bin \
  umeta=data/k2_2k_umeta.bin \
  kh=data/k2_2k_kh.bin \
  vh=data/k2_2k_vh.bin \
  hrel=data/k2_2k_hrel.bin \
  mk=data/k2_2k_mk.bin \
  mv=data/k2_2k_mv.bin \
  mvar=data/k2_2k_mvar.bin \
  mmeta=data/k2_2k_mmeta.bin \
  mcs=data/k2_2k_mcs.bin \
  ropecs=data/k2_2k_ropecs.bin \
  q=data/k2_2k_q.bin \
  --clock

echo ""
echo "==> [v2] Kernel 2: Hadamard U + U*mu_K + 5-bit K / 4-bit V + Chan-Welford downdate + exp2 + U^T (2,048+272+12, d=128)"
./target/release/k2_v2_hadamard_welford \
  ku5=data/v2_k2_2k_ku5.bin \
  vu4=data/v2_k2_2k_vu4.bin \
  umeta=data/v2_k2_2k_umeta.bin \
  kh=data/v2_k2_2k_kh.bin \
  vh=data/v2_k2_2k_vh.bin \
  hrel=data/v2_k2_2k_hrel.bin \
  mk1=data/v2_k2_2k_mk1.bin \
  mv1=data/v2_k2_2k_mv1.bin \
  mM1=data/v2_k2_2k_mM1.bin \
  mk2=data/v2_k2_2k_mk2.bin \
  mv2=data/v2_k2_2k_mv2.bin \
  mM2=data/v2_k2_2k_mM2.bin \
  mmeta=data/v2_k2_2k_mmeta.bin \
  mcs=data/v2_k2_2k_mcs.bin \
  ropecs=data/v2_k2_2k_ropecs.bin \
  q=data/v2_k2_2k_q.bin \
  umuk=data/v2_k2_2k_umuk.bin \
  hsign=data/v2_k2_2k_hsign.bin \
  --clock
