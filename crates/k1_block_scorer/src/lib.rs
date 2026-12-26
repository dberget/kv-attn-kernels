//! Written by `ouro build` from v5_simd_opt.ouro.
//! It says the same as `ouro run`, also where it looks outside of an array: the nearest element is read, nothing is written.
//! Whole numbers have 64 bits and wrap.
//! Decimals are plain f64, as in Ouro. Which bits a value has that is no number (NaN) is not promised.
#![allow(non_snake_case, unused_variables, unused_assignments, unused_mut, unreachable_code, arithmetic_overflow, dead_code, clippy::all)]

pub mod words;
pub mod sixteen;
use sixteen::*;
use words::*;

static F16: [f64; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
];

/// The arrays that it works on.
pub struct V5SimdOpt {
    pub packed: Vec<u8>,
    pub scale: Vec<f64>,
    pub xmin: Vec<f64>,
    pub q: Vec<f64>,
    pub top_s: Box<[f64; 32]>,
    pub out: Box<[u32; 32]>,
    pub q_lo0: Box<[u8; 64]>,
    pub q_hi0: Box<[u8; 64]>,
    pub q_lo1: Box<[u8; 64]>,
    pub q_hi1: Box<[u8; 64]>,
    pub qmin: Box<[f64; 4]>,
    pub qalpha: Box<[f64; 4]>,
    pub qsum: Box<[f64; 4]>,
}
impl V5SimdOpt {
    /// With what it is given; all else is 0.
    pub fn new(packed: Vec<u8>, scale: Vec<f64>, xmin: Vec<f64>, q: Vec<f64>) -> V5SimdOpt {
        V5SimdOpt {
            top_s: zeros(),
            out: zeros(),
            q_lo0: zeros(),
            q_hi0: zeros(),
            q_lo1: zeros(),
            q_hi1: zeros(),
            qmin: zeros(),
            qalpha: zeros(),
            qsum: zeros(),
            packed,
            scale,
            xmin,
            q,
        }
    }
    /// Runs it once.
    pub fn run(&mut self) {
        self::v5_simd_opt(&self.packed, &self.scale, &self.xmin, &self.q, &mut self.top_s, &mut self.out, &mut self.q_lo0, &mut self.q_hi0, &mut self.q_lo1, &mut self.q_hi1, &mut self.qmin, &mut self.qalpha, &mut self.qsum);
    }
}

#[inline]
fn quant_ceil(v: f64, lo: f64, alpha: f64) -> i64 {
    let f: f64 = (v - lo) / alpha;
    let fi: i64 = whole(f);
    (if f > real(fi) { fi + 1 } else { fi }).max(0).min(255)
}

#[inline]
fn sum4_u16(w: i64) -> i64 {
    (w & 65535) + (((w as u64 >> 16) as i64) & 65535) + (((w as u64 >> 32) as i64) & 65535) + ((w as u64 >> 48) as i64)
}

pub fn v5_simd_opt(packed: &[u8], scale: &[f64], xmin: &[f64], q: &[f64], top_s: &mut [f64; 32], out: &mut [u32; 32], q_lo0: &mut [u8; 64], q_hi0: &mut [u8; 64], q_lo1: &mut [u8; 64], q_hi1: &mut [u8; 64], qmin: &mut [f64; 4], qalpha: &mut [f64; 4], qsum: &mut [f64; 4]) {
    // It needs (= 0 (% n 32)); nothing asks for that here.
    // It needs (= (len scale) (/ n 32)); nothing asks for that here.
    // It needs (= (len xmin) (/ n 32)); nothing asks for that here.
    // It needs (= (len q) 256); nothing asks for that here.
    // Improvements over v1b_simd_fast:
    // 1. Hoist the 16 query SIMD vectors into registers, keep qmin/qalpha/qsum in rooms -> zero L1 loads & zero spills
    // 2. Reduce p0..p3 in pairs via evenx8/oddx8 (halves horizontal SIMD ops, removes slide:8)
    // 3. Pre-compute thresh_prune once per top-32 update instead of per-block abs/mul safety margin
    // 4. 2-way unrolled factored 4-head exact fallback
    for g in 0..4 {
        let qb: i64 = g * 64;
        let mut lo: f64 = q.at(qb);
        let mut hi: f64 = lo;
        let mut qs: f64 = 0.0;
        for i in 0i64..64 {
            let v: f64 = q.at(qb + i);
            lo = least(lo, v);
            hi = most(hi, v);
            qs = qs + v;
        }
        qmin.put(g, lo);
        qsum.put(g, qs);
        let alpha: f64 = (hi - lo) / 255.0;
        qalpha.put(g, alpha);
        let ob: i64 = g * 16;
        if alpha > 0.0 {
            for j in 0i64..16 {
                q_lo0.put(ob + j, quant_ceil(q.at(qb + j * 2), lo, alpha));
                q_hi0.put(ob + j, quant_ceil(q.at(qb + (j * 2 + 1)), lo, alpha));
                q_lo1.put(ob + j, quant_ceil(q.at(qb + (32 + j * 2)), lo, alpha));
                q_hi1.put(ob + j, quant_ceil(q.at(qb + (33 + j * 2)), lo, alpha));
            }
        } else {
            for j in 0i64..16 {
                q_lo0.put(ob + j, 0);
                q_hi0.put(ob + j, 0);
                q_lo1.put(ob + j, 0);
                q_hi1.put(ob + j, 0);
            }
        }
    }
    // Hoist 16 query SIMD vectors into registers (keep qmin/qalpha/qsum in rooms to stay under 32 FP regs)
    let ulo0: Sixteen = q_lo0.at_x16(0 * 16);
    let uhi0: Sixteen = q_hi0.at_x16(0 * 16);
    let ulo1: Sixteen = q_lo1.at_x16(0 * 16);
    let uhi1: Sixteen = q_hi1.at_x16(0 * 16);
    // Hoist 16 query SIMD vectors into registers (keep qmin/qalpha/qsum in rooms to stay under 32 FP regs)
    let ulo0_2: Sixteen = q_lo0.at_x16(1 * 16);
    let uhi0_2: Sixteen = q_hi0.at_x16(1 * 16);
    let ulo1_2: Sixteen = q_lo1.at_x16(1 * 16);
    let uhi1_2: Sixteen = q_hi1.at_x16(1 * 16);
    // Hoist 16 query SIMD vectors into registers (keep qmin/qalpha/qsum in rooms to stay under 32 FP regs)
    let ulo0_3: Sixteen = q_lo0.at_x16(2 * 16);
    let uhi0_3: Sixteen = q_hi0.at_x16(2 * 16);
    let ulo1_3: Sixteen = q_lo1.at_x16(2 * 16);
    let uhi1_3: Sixteen = q_hi1.at_x16(2 * 16);
    // Hoist 16 query SIMD vectors into registers (keep qmin/qalpha/qsum in rooms to stay under 32 FP regs)
    let ulo0_4: Sixteen = q_lo0.at_x16(3 * 16);
    let uhi0_4: Sixteen = q_hi0.at_x16(3 * 16);
    let ulo1_4: Sixteen = q_lo1.at_x16(3 * 16);
    let uhi1_4: Sixteen = q_hi1.at_x16(3 * 16);
    let nb: i64 = (packed.len() as i64) >> 5;
    let mut count: i64 = 0;
    let mut thresh: f64 = -1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.0;
    let mut thresh_prune: f64 = -1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.0;
    let mask15: Sixteen = all_x16(15);
    // Turns in which `b` lies between these two look only inside, and ask nothing more.
    let (first, last): (i64, i64) = (0, ((scale.len() as i64) - 1).min((xmin.len() as i64) - 1));
    for b in 0..nb {
        let base: i64 = b * 32;
        if first <= b && b <= last {
            let sc: f64 = scale[b as usize];
            let xm: f64 = xmin[b as usize];
            let mut do_exact: u8 = 1;
            if count >= 32 && sc >= 0.0 {
                let raw0: Sixteen = packed.at_x16(base);
                let raw1: Sixteen = packed.at_x16(base + 16);
                let lo0: Sixteen = raw0 & mask15;
                let hi0: Sixteen = shr_x16(raw0, 4);
                let lo1: Sixteen = raw1 & mask15;
                let hi1: Sixteen = shr_x16(raw1, 4);
                let cb: f64 = real(sum_x16(add_x16(add_x16(lo0, hi0), add_x16(lo1, hi1))));
                let p_0: Sixteen = add_x8(add_x8(add_x8(mul_low_x16(lo0, ulo0), mul_low_x16(hi0, uhi0)), add_x8(mul_low_x16(lo1, ulo1), mul_low_x16(hi1, uhi1))), add_x8(add_x8(mul_high_x16(lo0, ulo0), mul_high_x16(hi0, uhi0)), add_x8(mul_high_x16(lo1, ulo1), mul_high_x16(hi1, uhi1))));
                let p_1: Sixteen = add_x8(add_x8(add_x8(mul_low_x16(lo0, ulo0_2), mul_low_x16(hi0, uhi0_2)), add_x8(mul_low_x16(lo1, ulo1_2), mul_low_x16(hi1, uhi1_2))), add_x8(add_x8(mul_high_x16(lo0, ulo0_2), mul_high_x16(hi0, uhi0_2)), add_x8(mul_high_x16(lo1, ulo1_2), mul_high_x16(hi1, uhi1_2))));
                let p_2: Sixteen = add_x8(add_x8(add_x8(mul_low_x16(lo0, ulo0_3), mul_low_x16(hi0, uhi0_3)), add_x8(mul_low_x16(lo1, ulo1_3), mul_low_x16(hi1, uhi1_3))), add_x8(add_x8(mul_high_x16(lo0, ulo0_3), mul_high_x16(hi0, uhi0_3)), add_x8(mul_high_x16(lo1, ulo1_3), mul_high_x16(hi1, uhi1_3))));
                let p_3: Sixteen = add_x8(add_x8(add_x8(mul_low_x16(lo0, ulo0_4), mul_low_x16(hi0, uhi0_4)), add_x8(mul_low_x16(lo1, ulo1_4), mul_low_x16(hi1, uhi1_4))), add_x8(add_x8(mul_high_x16(lo0, ulo0_4), mul_high_x16(hi0, uhi0_4)), add_x8(mul_high_x16(lo1, ulo1_4), mul_high_x16(hi1, uhi1_4))));
                let s01: Sixteen = add_x8(even_x8(p_0, p_1), odd_x8(p_0, p_1));
                let s23: Sixteen = add_x8(even_x8(p_2, p_3), odd_x8(p_2, p_3));
                let du0: f64 = real(sum4_u16(low_half(s01)));
                let du1: f64 = real(sum4_u16(high_half(s01)));
                let du2: f64 = real(sum4_u16(low_half(s23)));
                let du3: f64 = real(sum4_u16(high_half(s23)));
                let ub0: f64 = sc * (qmin[0] * cb + qalpha[0] * du0) + xm * qsum[0];
                let ub1: f64 = sc * (qmin[1] * cb + qalpha[1] * du1) + xm * qsum[1];
                let ub2: f64 = sc * (qmin[2] * cb + qalpha[2] * du2) + xm * qsum[2];
                let ub3: f64 = sc * (qmin[3] * cb + qalpha[3] * du3) + xm * qsum[3];
                let ub_best: f64 = most(most(ub0, ub1), most(ub2, ub3));
                if ub_best <= thresh_prune {
                    do_exact = 0;
                }
            }
            if (do_exact as i64) != 0 {
                let mut d: f64 = 0.0;
                let mut e: f64 = 0.0;
                let mut d_2: f64 = 0.0;
                let mut e_2: f64 = 0.0;
                let mut d_3: f64 = 0.0;
                let mut e_3: f64 = 0.0;
                let mut d_4: f64 = 0.0;
                let mut e_4: f64 = 0.0;
                for j in steps(0, 32, 2) {
                    let b0: i64 = packed.at(base + j);
                    let b1: i64 = packed.at(base + (j + 1));
                    let c0: f64 = F16[(b0 & 15) as usize];
                    let c1: f64 = F16.at(b0 >> 4);
                    let c2: f64 = F16[(b1 & 15) as usize];
                    let c3: f64 = F16.at(b1 >> 4);
                    let i0: i64 = j * 2;
                    let qb: i64 = 0 * 64 + i0;
                    d = d + q.at(qb) * c0 + q.at(qb + 1) * c1;
                    e = e + q.at(qb + 2) * c2 + q.at(qb + 3) * c3;
                    let qb_2: i64 = 1 * 64 + i0;
                    d_2 = d_2 + q.at(qb_2) * c0 + q.at(qb_2 + 1) * c1;
                    e_2 = e_2 + q.at(qb_2 + 2) * c2 + q.at(qb_2 + 3) * c3;
                    let qb_3: i64 = 2 * 64 + i0;
                    d_3 = d_3 + q.at(qb_3) * c0 + q.at(qb_3 + 1) * c1;
                    e_3 = e_3 + q.at(qb_3 + 2) * c2 + q.at(qb_3 + 3) * c3;
                    let qb_4: i64 = 3 * 64 + i0;
                    d_4 = d_4 + q.at(qb_4) * c0 + q.at(qb_4 + 1) * c1;
                    e_4 = e_4 + q.at(qb_4 + 2) * c2 + q.at(qb_4 + 3) * c3;
                }
                let mut best: f64 = -1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.0;
                best = most(best, sc * (d + e) + xm * qsum[0]);
                best = most(best, sc * (d_2 + e_2) + xm * qsum[1]);
                best = most(best, sc * (d_3 + e_3) + xm * qsum[2]);
                best = most(best, sc * (d_4 + e_4) + xm * qsum[3]);
                if count < 32 || best > thresh {
                    let mut pos: i64 = if count < 32 { count } else { 31 };
                    if count < 32 {
                        count += 1;
                    }
                    while pos > 0 && best > top_s.at(pos - 1) {
                        top_s.put(pos, top_s.at(pos - 1));
                        out.put(pos, out.at(pos - 1));
                        pos -= 1;
                    }
                    top_s.put(pos, best);
                    out.put(pos, b);
                    if count == 32 {
                        thresh = top_s[31];
                        thresh_prune = thresh - (f64::abs(thresh) + 1.0) * 0.00000000001;
                    }
                }
            }
        } else {
            let sc: f64 = scale.at(b);
            let xm: f64 = xmin.at(b);
            let mut do_exact: u8 = 1;
            if count >= 32 && sc >= 0.0 {
                let raw0: Sixteen = packed.at_x16(base);
                let raw1: Sixteen = packed.at_x16(base + 16);
                let lo0: Sixteen = raw0 & mask15;
                let hi0: Sixteen = shr_x16(raw0, 4);
                let lo1: Sixteen = raw1 & mask15;
                let hi1: Sixteen = shr_x16(raw1, 4);
                let cb: f64 = real(sum_x16(add_x16(add_x16(lo0, hi0), add_x16(lo1, hi1))));
                let p_0: Sixteen = add_x8(add_x8(add_x8(mul_low_x16(lo0, ulo0), mul_low_x16(hi0, uhi0)), add_x8(mul_low_x16(lo1, ulo1), mul_low_x16(hi1, uhi1))), add_x8(add_x8(mul_high_x16(lo0, ulo0), mul_high_x16(hi0, uhi0)), add_x8(mul_high_x16(lo1, ulo1), mul_high_x16(hi1, uhi1))));
                let p_1: Sixteen = add_x8(add_x8(add_x8(mul_low_x16(lo0, ulo0_2), mul_low_x16(hi0, uhi0_2)), add_x8(mul_low_x16(lo1, ulo1_2), mul_low_x16(hi1, uhi1_2))), add_x8(add_x8(mul_high_x16(lo0, ulo0_2), mul_high_x16(hi0, uhi0_2)), add_x8(mul_high_x16(lo1, ulo1_2), mul_high_x16(hi1, uhi1_2))));
                let p_2: Sixteen = add_x8(add_x8(add_x8(mul_low_x16(lo0, ulo0_3), mul_low_x16(hi0, uhi0_3)), add_x8(mul_low_x16(lo1, ulo1_3), mul_low_x16(hi1, uhi1_3))), add_x8(add_x8(mul_high_x16(lo0, ulo0_3), mul_high_x16(hi0, uhi0_3)), add_x8(mul_high_x16(lo1, ulo1_3), mul_high_x16(hi1, uhi1_3))));
                let p_3: Sixteen = add_x8(add_x8(add_x8(mul_low_x16(lo0, ulo0_4), mul_low_x16(hi0, uhi0_4)), add_x8(mul_low_x16(lo1, ulo1_4), mul_low_x16(hi1, uhi1_4))), add_x8(add_x8(mul_high_x16(lo0, ulo0_4), mul_high_x16(hi0, uhi0_4)), add_x8(mul_high_x16(lo1, ulo1_4), mul_high_x16(hi1, uhi1_4))));
                let s01: Sixteen = add_x8(even_x8(p_0, p_1), odd_x8(p_0, p_1));
                let s23: Sixteen = add_x8(even_x8(p_2, p_3), odd_x8(p_2, p_3));
                let du0: f64 = real(sum4_u16(low_half(s01)));
                let du1: f64 = real(sum4_u16(high_half(s01)));
                let du2: f64 = real(sum4_u16(low_half(s23)));
                let du3: f64 = real(sum4_u16(high_half(s23)));
                let ub0: f64 = sc * (qmin[0] * cb + qalpha[0] * du0) + xm * qsum[0];
                let ub1: f64 = sc * (qmin[1] * cb + qalpha[1] * du1) + xm * qsum[1];
                let ub2: f64 = sc * (qmin[2] * cb + qalpha[2] * du2) + xm * qsum[2];
                let ub3: f64 = sc * (qmin[3] * cb + qalpha[3] * du3) + xm * qsum[3];
                let ub_best: f64 = most(most(ub0, ub1), most(ub2, ub3));
                if ub_best <= thresh_prune {
                    do_exact = 0;
                }
            }
            if (do_exact as i64) != 0 {
                let mut d: f64 = 0.0;
                let mut e: f64 = 0.0;
                let mut d_2: f64 = 0.0;
                let mut e_2: f64 = 0.0;
                let mut d_3: f64 = 0.0;
                let mut e_3: f64 = 0.0;
                let mut d_4: f64 = 0.0;
                let mut e_4: f64 = 0.0;
                for j in steps(0, 32, 2) {
                    let b0: i64 = packed.at(base + j);
                    let b1: i64 = packed.at(base + (j + 1));
                    let c0: f64 = F16[(b0 & 15) as usize];
                    let c1: f64 = F16.at(b0 >> 4);
                    let c2: f64 = F16[(b1 & 15) as usize];
                    let c3: f64 = F16.at(b1 >> 4);
                    let i0: i64 = j * 2;
                    let qb: i64 = 0 * 64 + i0;
                    d = d + q.at(qb) * c0 + q.at(qb + 1) * c1;
                    e = e + q.at(qb + 2) * c2 + q.at(qb + 3) * c3;
                    let qb_2: i64 = 1 * 64 + i0;
                    d_2 = d_2 + q.at(qb_2) * c0 + q.at(qb_2 + 1) * c1;
                    e_2 = e_2 + q.at(qb_2 + 2) * c2 + q.at(qb_2 + 3) * c3;
                    let qb_3: i64 = 2 * 64 + i0;
                    d_3 = d_3 + q.at(qb_3) * c0 + q.at(qb_3 + 1) * c1;
                    e_3 = e_3 + q.at(qb_3 + 2) * c2 + q.at(qb_3 + 3) * c3;
                    let qb_4: i64 = 3 * 64 + i0;
                    d_4 = d_4 + q.at(qb_4) * c0 + q.at(qb_4 + 1) * c1;
                    e_4 = e_4 + q.at(qb_4 + 2) * c2 + q.at(qb_4 + 3) * c3;
                }
                let mut best: f64 = -1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.0;
                best = most(best, sc * (d + e) + xm * qsum[0]);
                best = most(best, sc * (d_2 + e_2) + xm * qsum[1]);
                best = most(best, sc * (d_3 + e_3) + xm * qsum[2]);
                best = most(best, sc * (d_4 + e_4) + xm * qsum[3]);
                if count < 32 || best > thresh {
                    let mut pos: i64 = if count < 32 { count } else { 31 };
                    if count < 32 {
                        count += 1;
                    }
                    while pos > 0 && best > top_s.at(pos - 1) {
                        top_s.put(pos, top_s.at(pos - 1));
                        out.put(pos, out.at(pos - 1));
                        pos -= 1;
                    }
                    top_s.put(pos, best);
                    out.put(pos, b);
                    if count == 32 {
                        thresh = top_s[31];
                        thresh_prune = thresh - (f64::abs(thresh) + 1.0) * 0.00000000001;
                    }
                }
            }
        }
    }
}

pub fn v5_simd_opt_needs(packed: &[u8], scale: &[f64], xmin: &[f64], q: &[f64]) -> f64 {
    real(if 0 == ((packed.len() as i64) & 31) { if (scale.len() as i64) == ((packed.len() as i64) >> 5) { if (xmin.len() as i64) == ((packed.len() as i64) >> 5) { if (q.len() as i64) == 256 { 0 } else { 4 } } else { 3 } } else { 2 } } else { 1 })
}
