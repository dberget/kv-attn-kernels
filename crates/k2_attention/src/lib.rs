//! Written by `ouro build` from k2_v4_each_parallel.ouro.
//! It says the same as `ouro run`, also where it looks outside of an array: the nearest element is read, nothing is written.
//! Whole numbers have 64 bits and wrap.
//! Decimals are plain f64, as in Ouro. Which bits a value has that is no number (NaN) is not promised.
#![allow(non_snake_case, unused_variables, unused_assignments, unused_mut, unreachable_code, arithmetic_overflow, dead_code, clippy::all)]

pub mod words;
pub mod turns;
use turns::*;
use words::*;

static F8: [f64; 8] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
];

/// The arrays that it works on.
pub struct K2V4EachParallel {
    pub ku: Vec<u8>,
    pub vu: Vec<u8>,
    pub umeta: Vec<f64>,
    pub kh: Vec<f64>,
    pub vh: Vec<f64>,
    pub hrel: Vec<u32>,
    pub mk: Vec<f64>,
    pub mv: Vec<f64>,
    pub mvar: Vec<f64>,
    pub mmeta: Vec<f64>,
    pub mcs: Vec<f64>,
    pub ropecs: Vec<f64>,
    pub q: Vec<f64>,
    pub out: Box<[f64; 128]>,
    pub u_logits: Vec<f64>,
    pub u_wv: Vec<f64>,
    pub h_logits: Vec<f64>,
    pub m_logits: Vec<f64>,
    pub c_out: Box<[f64; 512]>,
    pub c_max: Box<[f64; 4]>,
    pub c_z: Box<[f64; 4]>,
    pub c_vxm: Box<[f64; 4]>,
}
impl K2V4EachParallel {
    /// With what it is given; all else is 0.
    pub fn new(ku: Vec<u8>, vu: Vec<u8>, umeta: Vec<f64>, kh: Vec<f64>, vh: Vec<f64>, hrel: Vec<u32>, mk: Vec<f64>, mv: Vec<f64>, mvar: Vec<f64>, mmeta: Vec<f64>, mcs: Vec<f64>, ropecs: Vec<f64>, q: Vec<f64>) -> K2V4EachParallel {
        let n = ku.len();
        K2V4EachParallel {
            out: zeros(),
            u_logits: vec![Default::default(); n / 48],
            u_wv: vec![Default::default(); n / 48],
            h_logits: vec![Default::default(); hrel.len()],
            m_logits: vec![Default::default(); mmeta.len() / 3],
            c_out: zeros(),
            c_max: zeros(),
            c_z: zeros(),
            c_vxm: zeros(),
            ku,
            vu,
            umeta,
            kh,
            vh,
            hrel,
            mk,
            mv,
            mvar,
            mmeta,
            mcs,
            ropecs,
            q,
        }
    }
    /// Runs it once.
    pub fn run(&mut self) {
        self::k2_v4_each_parallel(&self.ku, &self.vu, &self.umeta, &self.kh, &self.vh, &self.hrel, &self.mk, &self.mv, &self.mvar, &self.mmeta, &self.mcs, &self.ropecs, &self.q, &mut self.out, &mut self.u_logits, &mut self.u_wv, &mut self.h_logits, &mut self.m_logits, &mut self.c_out, &mut self.c_max, &mut self.c_z, &mut self.c_vxm);
    }
}

/// It needs (= 0 (% n 48)); nothing asks for that here.
/// It needs (= (len vu) n); nothing asks for that here.
/// It needs (= (len umeta) (* (/ n 48) 4)); nothing asks for that here.
/// It needs (= 0 (% (len kh) 128)); nothing asks for that here.
/// It needs (= (len vh) (len kh)); nothing asks for that here.
/// It needs (= (len hrel) (/ (len kh) 128)); nothing asks for that here.
/// It needs (>= (len hrel) 16); nothing asks for that here.
/// It needs (= 0 (% (len mk) 128)); nothing asks for that here.
/// It needs (= (len mv) (len mk)); nothing asks for that here.
/// It needs (= (len mvar) (len mk)); nothing asks for that here.
/// It needs (= (len mmeta) (* (/ (len mk) 128) 3)); nothing asks for that here.
/// It needs (= (len mcs) (len mk)); nothing asks for that here.
/// It needs (= (len q) 128); nothing asks for that here.
/// - Splits U_t across 4 parallel cores (zero warmup loss, exact log-sum-exp merge)
/// - Pass 1a: sequential token scan per chunk (cache-friendly ropecs & ku streaming)
/// - Pass 2a: grp-outer register-resident V accumulation per chunk
pub fn k2_v4_each_parallel(ku: &[u8], vu: &[u8], umeta: &[f64], kh: &[f64], vh: &[f64], hrel: &[u32], mk: &[f64], mv: &[f64], mvar: &[f64], mmeta: &[f64], mcs: &[f64], ropecs: &[f64], q: &[f64], out: &mut [f64; 128], u_logits: &mut [f64], u_wv: &mut [f64], h_logits: &mut [f64], m_logits: &mut [f64], c_out: &mut [f64; 512], c_max: &mut [f64; 4], c_z: &mut [f64; 4], c_vxm: &mut [f64; 4]) {
    let nu: i64 = (ku.len() as i64).div_euclid(48);
    let nh: i64 = hrel.len() as i64;
    let nm: i64 = (mk.len() as i64) >> 7;
    let w_rec: i64 = nh - 16;
    let dp0: i64 = w_rec + nu - 1;
    let inv_sqrt_d: f64 = 0.08838834764831845;
    let inv_2d: f64 = 0.00390625;
    let mut max_s: f64 = -1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.0;
    // Pass 1a: Parallel 4-chunk K scoring (cache-friendly sequential ropecs & ku)
    let step: i64 = (nu + 3) >> 2;
    {
        // None of its turns touches a place that another one writes: so the program says. They may go at the same time.
        static COST: Cost = Cost::new();
        let turns = 0..4;
        let u_logits = Shared::of(u_logits);
        let c_max = Shared::of(c_max);
        share(&COST, turns, |mut turns| {
            let u_logits = unsafe { u_logits.all() };
            let c_max = unsafe { c_max.all() };
            while let Some(part) = turns.next() {
                for c in part {
                    let j_start: i64 = c * step;
                    let j_end: i64 = nu.min(j_start + step);
                    let mut lmax: f64 = -1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.0;
                    for j in j_start..j_end {
                        let kbase: i64 = j * 48;
                        let mbase: i64 = j * 4;
                        let ksc: f64 = umeta.at(mbase);
                        let kxm: f64 = umeta.at(mbase + 1);
                        let rbase: i64 = (dp0 - j) * 128;
                        let mut d0: f64 = 0.0;
                        let mut d1: f64 = 0.0;
                        let mut d2: f64 = 0.0;
                        let mut d3: f64 = 0.0;
                        let mut s0: f64 = 0.0;
                        let mut s1: f64 = 0.0;
                        let mut s2: f64 = 0.0;
                        let mut s3: f64 = 0.0;
                        for grp in 0i64..16 {
                            let bits: i64 = ku.at64(kbase + grp * 3);
                            let m0: i64 = grp * 4;
                            let idx_: i64 = (m0 + 0) * 2;
                            let c0: f64 = F8[(((bits as u64 >> ((0i64 * 6i64) & 63)) as i64) & 7) as usize];
                            let c1: f64 = F8[(((bits as u64 >> ((0i64 * 6i64 + 3i64) & 63)) as i64) & 7) as usize];
                            let cs: f64 = ropecs.at(rbase + idx_);
                            let sn: f64 = ropecs.at(rbase + (idx_ + 1));
                            let q0: f64 = q.at(idx_);
                            let q1: f64 = q.at(idx_ + 1);
                            let rq0: f64 = cs * q0 - sn * q1;
                            let rq1: f64 = sn * q0 + cs * q1;
                            d0 = d0 + rq0 * c0 + rq1 * c1;
                            s0 = s0 + rq0 + rq1;
                            let idx__2: i64 = (m0 + 1) * 2;
                            let c0_2: f64 = F8[(((bits as u64 >> ((1i64 * 6i64) & 63)) as i64) & 7) as usize];
                            let c1_2: f64 = F8[(((bits as u64 >> ((1i64 * 6i64 + 3i64) & 63)) as i64) & 7) as usize];
                            let cs_2: f64 = ropecs.at(rbase + idx__2);
                            let sn_2: f64 = ropecs.at(rbase + (idx__2 + 1));
                            let q0_2: f64 = q.at(idx__2);
                            let q1_2: f64 = q.at(idx__2 + 1);
                            let rq0_2: f64 = cs_2 * q0_2 - sn_2 * q1_2;
                            let rq1_2: f64 = sn_2 * q0_2 + cs_2 * q1_2;
                            d1 = d1 + rq0_2 * c0_2 + rq1_2 * c1_2;
                            s1 = s1 + rq0_2 + rq1_2;
                            let idx__3: i64 = (m0 + 2) * 2;
                            let c0_3: f64 = F8[(((bits as u64 >> ((2i64 * 6i64) & 63)) as i64) & 7) as usize];
                            let c1_3: f64 = F8[(((bits as u64 >> ((2i64 * 6i64 + 3i64) & 63)) as i64) & 7) as usize];
                            let cs_3: f64 = ropecs.at(rbase + idx__3);
                            let sn_3: f64 = ropecs.at(rbase + (idx__3 + 1));
                            let q0_3: f64 = q.at(idx__3);
                            let q1_3: f64 = q.at(idx__3 + 1);
                            let rq0_3: f64 = cs_3 * q0_3 - sn_3 * q1_3;
                            let rq1_3: f64 = sn_3 * q0_3 + cs_3 * q1_3;
                            d2 = d2 + rq0_3 * c0_3 + rq1_3 * c1_3;
                            s2 = s2 + rq0_3 + rq1_3;
                            let idx__4: i64 = (m0 + 3) * 2;
                            let c0_4: f64 = F8[(((bits as u64 >> ((3i64 * 6i64) & 63)) as i64) & 7) as usize];
                            let c1_4: f64 = F8[(((bits as u64 >> ((3i64 * 6i64 + 3i64) & 63)) as i64) & 7) as usize];
                            let cs_4: f64 = ropecs.at(rbase + idx__4);
                            let sn_4: f64 = ropecs.at(rbase + (idx__4 + 1));
                            let q0_4: f64 = q.at(idx__4);
                            let q1_4: f64 = q.at(idx__4 + 1);
                            let rq0_4: f64 = cs_4 * q0_4 - sn_4 * q1_4;
                            let rq1_4: f64 = sn_4 * q0_4 + cs_4 * q1_4;
                            d3 = d3 + rq0_4 * c0_4 + rq1_4 * c1_4;
                            s3 = s3 + rq0_4 + rq1_4;
                        }
                        let dot: f64 = ksc * (d0 + d1 + (d2 + d3)) + kxm * (s0 + s1 + (s2 + s3));
                        let logit: f64 = dot * inv_sqrt_d;
                        u_logits.put(j, logit);
                        lmax = most(lmax, logit);
                    }
                    c_max.put(c, lmax);
                }
            }
        });
    }
    for c in 0..4 {
        max_s = most(max_s, c_max.at(c));
    }
    // Pass 1b: Score hot full-precision tokens H_t
    for j in 0..nh {
        let hbase: i64 = j * 128;
        let rbase: i64 = hrel.at(j) * 128;
        let mut d0: f64 = 0.0;
        let mut d1: f64 = 0.0;
        let mut d2: f64 = 0.0;
        let mut d3: f64 = 0.0;
        for m in steps(0, 64, 4) {
            let idx_: i64 = (m + 0) * 2;
            let cs: f64 = ropecs.at(rbase + idx_);
            let sn: f64 = ropecs.at(rbase + (idx_ + 1));
            let q0: f64 = q.at(idx_);
            let q1: f64 = q.at(idx_ + 1);
            let rq0: f64 = cs * q0 - sn * q1;
            let rq1: f64 = sn * q0 + cs * q1;
            d0 = d0 + rq0 * kh.at(hbase + idx_) + rq1 * kh.at(hbase + (idx_ + 1));
            let idx__2: i64 = (m + 1) * 2;
            let cs_2: f64 = ropecs.at(rbase + idx__2);
            let sn_2: f64 = ropecs.at(rbase + (idx__2 + 1));
            let q0_2: f64 = q.at(idx__2);
            let q1_2: f64 = q.at(idx__2 + 1);
            let rq0_2: f64 = cs_2 * q0_2 - sn_2 * q1_2;
            let rq1_2: f64 = sn_2 * q0_2 + cs_2 * q1_2;
            d1 = d1 + rq0_2 * kh.at(hbase + idx__2) + rq1_2 * kh.at(hbase + (idx__2 + 1));
            let idx__3: i64 = (m + 2) * 2;
            let cs_3: f64 = ropecs.at(rbase + idx__3);
            let sn_3: f64 = ropecs.at(rbase + (idx__3 + 1));
            let q0_3: f64 = q.at(idx__3);
            let q1_3: f64 = q.at(idx__3 + 1);
            let rq0_3: f64 = cs_3 * q0_3 - sn_3 * q1_3;
            let rq1_3: f64 = sn_3 * q0_3 + cs_3 * q1_3;
            d2 = d2 + rq0_3 * kh.at(hbase + idx__3) + rq1_3 * kh.at(hbase + (idx__3 + 1));
            let idx__4: i64 = (m + 3) * 2;
            let cs_4: f64 = ropecs.at(rbase + idx__4);
            let sn_4: f64 = ropecs.at(rbase + (idx__4 + 1));
            let q0_4: f64 = q.at(idx__4);
            let q1_4: f64 = q.at(idx__4 + 1);
            let rq0_4: f64 = cs_4 * q0_4 - sn_4 * q1_4;
            let rq1_4: f64 = sn_4 * q0_4 + cs_4 * q1_4;
            d3 = d3 + rq0_4 * kh.at(hbase + idx__4) + rq1_4 * kh.at(hbase + (idx__4 + 1));
        }
        let logit: f64 = (d0 + d1 + (d2 + d3)) * inv_sqrt_d;
        h_logits.put(j, logit);
        max_s = most(max_s, logit);
    }
    // Pass 1c: Score dyadic background buckets M_t \ U_t
    for b in 0..nm {
        let mbase: i64 = b * 128;
        let gb: f64 = mmeta.at(b * 3 + 1);
        let mut d0: f64 = 0.0;
        let mut d1: f64 = 0.0;
        let mut v: f64 = 0.0;
        let mut v_2: f64 = 0.0;
        for m in steps(0, 64, 2) {
            let idx_: i64 = (m + 0) * 2;
            let cs: f64 = mcs.at(mbase + idx_);
            let sn: f64 = mcs.at(mbase + (idx_ + 1));
            let q0: f64 = q.at(idx_);
            let q1: f64 = q.at(idx_ + 1);
            let rq0: f64 = cs * q0 - sn * q1;
            let rq1: f64 = sn * q0 + cs * q1;
            d0 = d0 + rq0 * mk.at(mbase + idx_) + rq1 * mk.at(mbase + (idx_ + 1));
            v = v + rq0 * rq0 * mvar.at(mbase + idx_) + rq1 * rq1 * mvar.at(mbase + (idx_ + 1));
            let idx__2: i64 = (m + 1) * 2;
            let cs_2: f64 = mcs.at(mbase + idx__2);
            let sn_2: f64 = mcs.at(mbase + (idx__2 + 1));
            let q0_2: f64 = q.at(idx__2);
            let q1_2: f64 = q.at(idx__2 + 1);
            let rq0_2: f64 = cs_2 * q0_2 - sn_2 * q1_2;
            let rq1_2: f64 = sn_2 * q0_2 + cs_2 * q1_2;
            d1 = d1 + rq0_2 * mk.at(mbase + idx__2) + rq1_2 * mk.at(mbase + (idx__2 + 1));
            v_2 = v_2 + rq0_2 * rq0_2 * mvar.at(mbase + idx__2) + rq1_2 * rq1_2 * mvar.at(mbase + (idx__2 + 1));
        }
        let logit: f64 = (d0 + d1) * inv_sqrt_d + gb * inv_2d * (v + v_2);
        m_logits.put(b, logit);
        max_s = most(max_s, logit);
    }
    // Pass 2a: Parallel 4-chunk exp + register-resident V accumulation
    {
        // None of its turns touches a place that another one writes: so the program says. They may go at the same time.
        static COST: Cost = Cost::new();
        let turns = 0..4;
        let u_wv = Shared::of(u_wv);
        let c_z = Shared::of(c_z);
        let c_vxm = Shared::of(c_vxm);
        let c_out = Shared::of(c_out);
        share(&COST, turns, |mut turns| {
            let u_wv = unsafe { u_wv.all() };
            let c_z = unsafe { c_z.all() };
            let c_vxm = unsafe { c_vxm.all() };
            let c_out = unsafe { c_out.all() };
            while let Some(part) = turns.next() {
                for c in part {
                    let j_start: i64 = c * step;
                    let j_end: i64 = nu.min(j_start + step);
                    let obase: i64 = c * 128;
                    let mut lz: f64 = 0.0;
                    let mut lvxm: f64 = 0.0;
                    for j in j_start..j_end {
                        let w: f64 = exp(u_logits.at(j) - max_s);
                        let mbase: i64 = j * 4;
                        lz = lz + w;
                        lvxm = lvxm + w * umeta.at(mbase + 3);
                        u_wv.put(j, w * umeta.at(mbase + 2));
                    }
                    c_z.put(c, lz);
                    c_vxm.put(c, lvxm);
                    for grp in 0i64..16 {
                        let goff: i64 = grp * 3;
                        let dbase: i64 = obase + grp * 8;
                        let mut a: f64 = 0.0;
                        let mut a_2: f64 = 0.0;
                        let mut a_3: f64 = 0.0;
                        let mut a_4: f64 = 0.0;
                        let mut a_5: f64 = 0.0;
                        let mut a_6: f64 = 0.0;
                        let mut a_7: f64 = 0.0;
                        let mut a_8: f64 = 0.0;
                        for j in j_start..j_end {
                            let wv: f64 = u_wv.at(j);
                            let bits: i64 = vu.at64(j * 48 + goff);
                            a = a + wv * F8[(((bits as u64 >> ((0i64 * 3i64) & 63)) as i64) & 7) as usize];
                            a_2 = a_2 + wv * F8[(((bits as u64 >> ((1i64 * 3i64) & 63)) as i64) & 7) as usize];
                            a_3 = a_3 + wv * F8[(((bits as u64 >> ((2i64 * 3i64) & 63)) as i64) & 7) as usize];
                            a_4 = a_4 + wv * F8[(((bits as u64 >> ((3i64 * 3i64) & 63)) as i64) & 7) as usize];
                            a_5 = a_5 + wv * F8[(((bits as u64 >> ((4i64 * 3i64) & 63)) as i64) & 7) as usize];
                            a_6 = a_6 + wv * F8[(((bits as u64 >> ((5i64 * 3i64) & 63)) as i64) & 7) as usize];
                            a_7 = a_7 + wv * F8[(((bits as u64 >> ((6i64 * 3i64) & 63)) as i64) & 7) as usize];
                            a_8 = a_8 + wv * F8[(((bits as u64 >> ((7i64 * 3i64) & 63)) as i64) & 7) as usize];
                        }
                        c_out.put(dbase + 0, a);
                        c_out.put(dbase + 1, a_2);
                        c_out.put(dbase + 2, a_3);
                        c_out.put(dbase + 3, a_4);
                        c_out.put(dbase + 4, a_5);
                        c_out.put(dbase + 5, a_6);
                        c_out.put(dbase + 6, a_7);
                        c_out.put(dbase + 7, a_8);
                    }
                }
            }
        });
    }
    let mut z_sum: f64 = 0.0;
    let mut vxm_acc: f64 = 0.0;
    for c in 0..4 {
        z_sum = z_sum + c_z.at(c);
        vxm_acc = vxm_acc + c_vxm.at(c);
    }
    for d in 0..128 {
        out.put(d, c_out.at(d) + c_out.at(128 + d) + c_out.at(256 + d) + c_out.at(384 + d));
    }
    // Pass 2b: Accumulate FP16 V for H_t
    for j in 0..nh {
        let w: f64 = exp(h_logits.at(j) - max_s);
        let hbase: i64 = j * 128;
        z_sum = z_sum + w;
        for d in 0..128 {
            out.put(d, out.at(d) + w * vh.at(hbase + d));
        }
    }
    // Pass 2c: Accumulate dyadic V for M_t \ U_t
    for b in 0..nm {
        let mb: f64 = mmeta.at(b * 3);
        let w: f64 = mb * exp(m_logits.at(b) - max_s);
        let mbase: i64 = b * 128;
        z_sum = z_sum + w;
        for d in 0..128 {
            out.put(d, out.at(d) + w * mv.at(mbase + d));
        }
    }
    let inv_z: f64 = 1.0 / z_sum;
    for d in 0..128 {
        out.put(d, (out.at(d) + vxm_acc) * inv_z);
    }
}

pub fn k2_v4_each_parallel_needs(ku: &[u8], vu: &[u8], umeta: &[f64], kh: &[f64], vh: &[f64], hrel: &[u32], mk: &[f64], mv: &[f64], mvar: &[f64], mmeta: &[f64], mcs: &[f64], q: &[f64]) -> f64 {
    real(if 0 == (ku.len() as i64).rem_euclid(48) { if (vu.len() as i64) == (ku.len() as i64) { if (umeta.len() as i64) == (ku.len() as i64).div_euclid(48) * 4 { if 0 == ((kh.len() as i64) & 127) { if (vh.len() as i64) == (kh.len() as i64) { if (hrel.len() as i64) == ((kh.len() as i64) >> 7) { if (hrel.len() as i64) >= 16 { if 0 == ((mk.len() as i64) & 127) { if (mv.len() as i64) == (mk.len() as i64) { if (mvar.len() as i64) == (mk.len() as i64) { if (mmeta.len() as i64) == ((mk.len() as i64) >> 7) * 3 { if (mcs.len() as i64) == (mk.len() as i64) { if (q.len() as i64) == 128 { 0 } else { 13 } } else { 12 } } else { 11 } } else { 10 } } else { 9 } } else { 8 } } else { 7 } } else { 6 } } else { 5 } } else { 4 } } else { 3 } } else { 2 } } else { 1 })
}
