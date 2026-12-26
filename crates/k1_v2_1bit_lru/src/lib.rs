//! Written by `ouro build` from k1_v2_opt.ouro.
//! It says the same as `ouro run`, also where it looks outside of an array: the nearest element is read, nothing is written.
//! Whole numbers have 64 bits and wrap.
//! Decimals are plain f64, as in Ouro. Which bits a value has that is no number (NaN) is not promised.
#![allow(non_snake_case, unused_variables, unused_assignments, unused_mut, unreachable_code, arithmetic_overflow, dead_code, clippy::all)]

pub mod words;
use words::*;

/// The arrays that it works on.
pub struct K1V2Opt {
    pub sign_u: Vec<i64>,
    pub q_sign: Vec<i64>,
    pub lru_bits: Vec<i64>,
    pub lambda: Vec<f64>,
    pub top_s: Box<[f64; 32]>,
    pub out: Box<[u32; 32]>,
}
impl K1V2Opt {
    /// With what it is given; all else is 0.
    pub fn new(sign_u: Vec<i64>, q_sign: Vec<i64>, lru_bits: Vec<i64>, lambda: Vec<f64>) -> K1V2Opt {
        K1V2Opt {
            top_s: zeros(),
            out: zeros(),
            sign_u,
            q_sign,
            lru_bits,
            lambda,
        }
    }
    /// Runs it once.
    pub fn run(&mut self) {
        self::k1_v2_opt(&self.sign_u, &self.q_sign, &self.lru_bits, &self.lambda, &mut self.top_s, &mut self.out);
    }
}

#[inline]
fn update_cut(th: f64, bonus: f64) -> i64 {
    // Need: 128 - 2*h + bonus > th  <=>  2*h < 128 + bonus - th
    let rhs: f64 = (128.0 + bonus - th) / 2.0;
    let fl: i64 = whole(rhs);
    if rhs > real(fl) { fl } else { fl - 1 }
}

/// It needs (= 0 (% n 2)); nothing asks for that here.
/// It needs (= (len q_sign) 8); nothing asks for that here.
/// It needs (= (len lru_bits) (/ (+ (/ n 2) 63) 64)); nothing asks for that here.
/// It needs (= (len lambda) 1); nothing asks for that here.
/// - Hoists all 8 query sign words (4 GQA heads x 2 u64) into registers
/// - Pure integer Hamming distance minimization (min_g ham_g) -> ZERO FP ops in the hot loop!
/// - Maintains integer cutoff hcut_miss / hcut_hit updated only when top-32 threshold changes (~40 times)
/// - Processes 64-block chunks so lru_word is loaded once per 64 blocks (branch-free fast path when lru_word == 0)
pub fn k1_v2_opt(sign_u: &[i64], q_sign: &[i64], lru_bits: &[i64], lambda: &[f64], top_s: &mut [f64; 32], out: &mut [u32; 32]) {
    let q0_0: i64 = q_sign.at(0 * 2);
    let q1_0: i64 = q_sign.at(0 * 2 + 1);
    // It needs (= 0 (% n 2)); nothing asks for that here.
    // It needs (= (len q_sign) 8); nothing asks for that here.
    // It needs (= (len lru_bits) (/ (+ (/ n 2) 63) 64)); nothing asks for that here.
    // It needs (= (len lambda) 1); nothing asks for that here.
    // - Hoists all 8 query sign words (4 GQA heads x 2 u64) into registers
    // - Pure integer Hamming distance minimization (min_g ham_g) -> ZERO FP ops in the hot loop!
    // - Maintains integer cutoff hcut_miss / hcut_hit updated only when top-32 threshold changes (~40 times)
    // - Processes 64-block chunks so lru_word is loaded once per 64 blocks (branch-free fast path when lru_word == 0)
    let q0_1: i64 = q_sign.at(1 * 2);
    let q1_1: i64 = q_sign.at(1 * 2 + 1);
    // It needs (= 0 (% n 2)); nothing asks for that here.
    // It needs (= (len q_sign) 8); nothing asks for that here.
    // It needs (= (len lru_bits) (/ (+ (/ n 2) 63) 64)); nothing asks for that here.
    // It needs (= (len lambda) 1); nothing asks for that here.
    // - Hoists all 8 query sign words (4 GQA heads x 2 u64) into registers
    // - Pure integer Hamming distance minimization (min_g ham_g) -> ZERO FP ops in the hot loop!
    // - Maintains integer cutoff hcut_miss / hcut_hit updated only when top-32 threshold changes (~40 times)
    // - Processes 64-block chunks so lru_word is loaded once per 64 blocks (branch-free fast path when lru_word == 0)
    let q0_2: i64 = q_sign.at(2 * 2);
    let q1_2: i64 = q_sign.at(2 * 2 + 1);
    // It needs (= 0 (% n 2)); nothing asks for that here.
    // It needs (= (len q_sign) 8); nothing asks for that here.
    // It needs (= (len lru_bits) (/ (+ (/ n 2) 63) 64)); nothing asks for that here.
    // It needs (= (len lambda) 1); nothing asks for that here.
    // - Hoists all 8 query sign words (4 GQA heads x 2 u64) into registers
    // - Pure integer Hamming distance minimization (min_g ham_g) -> ZERO FP ops in the hot loop!
    // - Maintains integer cutoff hcut_miss / hcut_hit updated only when top-32 threshold changes (~40 times)
    // - Processes 64-block chunks so lru_word is loaded once per 64 blocks (branch-free fast path when lru_word == 0)
    let q0_3: i64 = q_sign.at(3 * 2);
    let q1_3: i64 = q_sign.at(3 * 2 + 1);
    let nb: i64 = (sign_u.len() as i64) >> 1;
    let lam: f64 = lambda.at(0);
    let lam_pos: f64 = if lam > 0.0 { lam } else { 0.0 };
    let mut count: i64 = 0;
    let mut thresh: f64 = -1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.0;
    // Integer cutoff: block can beat thresh only if hmin <= hcut
    let mut hcut_miss: i64 = 128;
    let mut hcut_hit: i64 = 128;
    let nwords: i64 = (nb + 63) >> 6;
    for w in 0..nwords {
        let b_start: i64 = w << 6;
        let b_end: i64 = nb.min(b_start + 64);
        let lword: i64 = lru_bits.at(w);
        if lword == 0 && count >= 32 {
            // Fast path: no LRU hits in this 64-block chunk -> pure integer check against hcut_miss
            for b in b_start..b_end {
                let b0: i64 = sign_u.at(b << 1);
                let b1: i64 = sign_u.at((b << 1) + 1);
                let h0: i64 = i64::from((b0 ^ q0_0).count_ones()) + i64::from((b1 ^ q1_0).count_ones());
                let h1: i64 = i64::from((b0 ^ q0_1).count_ones()) + i64::from((b1 ^ q1_1).count_ones());
                let h2: i64 = i64::from((b0 ^ q0_2).count_ones()) + i64::from((b1 ^ q1_2).count_ones());
                let h3: i64 = i64::from((b0 ^ q0_3).count_ones()) + i64::from((b1 ^ q1_3).count_ones());
                let hmin: i64 = h0.min(h1).min(h2.min(h3));
                if hmin <= hcut_miss {
                    let score: f64 = real(128 - (hmin << 1));
                    if score > thresh {
                        let mut pos: i64 = 31;
                        while pos > 0 && score > top_s.at(pos - 1) {
                            top_s.put(pos, top_s.at(pos - 1));
                            out.put(pos, out.at(pos - 1));
                            pos -= 1;
                        }
                        top_s.put(pos, score);
                        out.put(pos, b);
                        thresh = top_s[31];
                        hcut_miss = update_cut(thresh, 0.0);
                        hcut_hit = update_cut(thresh, lam_pos);
                    }
                }
            }
        } else {
            // General path: chunk has LRU bits set (or warmup count < 32)
            for b in b_start..b_end {
                let b0: i64 = sign_u.at(b << 1);
                let b1: i64 = sign_u.at((b << 1) + 1);
                let h0: i64 = i64::from((b0 ^ q0_0).count_ones()) + i64::from((b1 ^ q1_0).count_ones());
                let h1: i64 = i64::from((b0 ^ q0_1).count_ones()) + i64::from((b1 ^ q1_1).count_ones());
                let h2: i64 = i64::from((b0 ^ q0_2).count_ones()) + i64::from((b1 ^ q1_2).count_ones());
                let h3: i64 = i64::from((b0 ^ q0_3).count_ones()) + i64::from((b1 ^ q1_3).count_ones());
                let hmin: i64 = h0.min(h1).min(h2.min(h3));
                if count < 32 || hmin <= hcut_hit {
                    let in_lru: i64 = ((lword as u64 >> ((b & 63) & 63)) as i64) & 1;
                    let score: f64 = real(128 - (hmin << 1)) + (if in_lru != 0 { lam } else { 0.0 });
                    if count < 32 || score > thresh {
                        let mut pos: i64 = if count < 32 { count } else { 31 };
                        if count < 32 {
                            count += 1;
                        }
                        while pos > 0 && score > top_s.at(pos - 1) {
                            top_s.put(pos, top_s.at(pos - 1));
                            out.put(pos, out.at(pos - 1));
                            pos -= 1;
                        }
                        top_s.put(pos, score);
                        out.put(pos, b);
                        if count == 32 {
                            thresh = top_s[31];
                            hcut_miss = update_cut(thresh, 0.0);
                            hcut_hit = update_cut(thresh, lam_pos);
                        }
                    }
                }
            }
        }
    }
}

pub fn k1_v2_opt_needs(sign_u: &[i64], q_sign: &[i64], lru_bits: &[i64], lambda: &[f64]) -> f64 {
    real(if 0 == ((sign_u.len() as i64) & 1) { if (q_sign.len() as i64) == 8 { if (lru_bits.len() as i64) == ((((sign_u.len() as i64) >> 1) + 63) >> 6) { if (lambda.len() as i64) == 1 { 0 } else { 4 } } else { 3 } } else { 2 } } else { 1 })
}
