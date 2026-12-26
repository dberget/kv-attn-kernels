//! Written by `ouro build` from k2_v2_hadamard_welford.ouro.
//! It says the same as `ouro run`, also where it looks outside of an array: the nearest element is read, nothing is written.
//! Whole numbers have 64 bits and wrap.
//! Decimals are plain f64, as in Ouro. Which bits a value has that is no number (NaN) is not promised.
#![allow(non_snake_case, unused_variables, unused_assignments, unused_mut, unreachable_code, arithmetic_overflow, dead_code, clippy::all)]

pub mod words;
use words::*;

/// The arrays that it works on.
pub struct K2V2HadamardWelford {
    pub ku5: Vec<u8>,
    pub vu4: Vec<u8>,
    pub umeta: Vec<f64>,
    pub kh: Vec<f64>,
    pub vh: Vec<f64>,
    pub hrel: Vec<u32>,
    pub mk1: Vec<f64>,
    pub mv1: Vec<f64>,
    pub mM1: Vec<f64>,
    pub mk2: Vec<f64>,
    pub mv2: Vec<f64>,
    pub mM2: Vec<f64>,
    pub mmeta: Vec<f64>,
    pub mcs: Vec<f64>,
    pub ropecs: Vec<f64>,
    pub q: Vec<f64>,
    pub umuk: Vec<f64>,
    pub hsign: Vec<f64>,
    pub out: Box<[f64; 128]>,
    pub u_logits: Vec<f64>,
    pub u_wv: Vec<f64>,
    pub h_logits: Vec<f64>,
    pub m_logits: Vec<f64>,
    pub qt: Box<[f64; 128]>,
}
impl K2V2HadamardWelford {
    /// With what it is given; all else is 0.
    pub fn new(ku5: Vec<u8>, vu4: Vec<u8>, umeta: Vec<f64>, kh: Vec<f64>, vh: Vec<f64>, hrel: Vec<u32>, mk1: Vec<f64>, mv1: Vec<f64>, mM1: Vec<f64>, mk2: Vec<f64>, mv2: Vec<f64>, mM2: Vec<f64>, mmeta: Vec<f64>, mcs: Vec<f64>, ropecs: Vec<f64>, q: Vec<f64>, umuk: Vec<f64>, hsign: Vec<f64>) -> K2V2HadamardWelford {
        let n = ku5.len();
        K2V2HadamardWelford {
            out: zeros(),
            u_logits: vec![Default::default(); n / 80],
            u_wv: vec![Default::default(); n / 80],
            h_logits: vec![Default::default(); hrel.len()],
            m_logits: vec![Default::default(); mmeta.len() / 3],
            qt: zeros(),
            ku5,
            vu4,
            umeta,
            kh,
            vh,
            hrel,
            mk1,
            mv1,
            mM1,
            mk2,
            mv2,
            mM2,
            mmeta,
            mcs,
            ropecs,
            q,
            umuk,
            hsign,
        }
    }
    /// Runs it once.
    pub fn run(&mut self) {
        self::k2_v2_hadamard_welford(&self.ku5, &self.vu4, &self.umeta, &self.kh, &self.vh, &self.hrel, &self.mk1, &self.mv1, &self.mM1, &self.mk2, &self.mv2, &self.mM2, &self.mmeta, &self.mcs, &self.ropecs, &self.q, &self.umuk, &self.hsign, &mut self.out, &mut self.u_logits, &mut self.u_wv, &mut self.h_logits, &mut self.m_logits, &mut self.qt);
    }
}

/// It needs (= 0 (% n 80)); nothing asks for that here.
/// It needs (= (len vu4) (* (/ n 80) 64)); nothing asks for that here.
/// It needs (= (len umeta) (* (/ n 80) 4)); nothing asks for that here.
/// It needs (= 0 (% (len kh) 128)); nothing asks for that here.
/// It needs (= (len vh) (len kh)); nothing asks for that here.
/// It needs (= (len hrel) (/ (len kh) 128)); nothing asks for that here.
/// It needs (>= (len hrel) 16); nothing asks for that here.
/// It needs (= 0 (% (len mk1) 128)); nothing asks for that here.
/// It needs (= (len mv1) (len mk1)); nothing asks for that here.
/// It needs (= (len mM1) (len mk1)); nothing asks for that here.
/// It needs (= (len mk2) (len mk1)); nothing asks for that here.
/// It needs (= (len mv2) (len mk1)); nothing asks for that here.
/// It needs (= (len mM2) (len mk1)); nothing asks for that here.
/// It needs (= (len mmeta) (* (/ (len mk1) 128) 3)); nothing asks for that here.
/// It needs (= (len mcs) (len mk1)); nothing asks for that here.
/// It needs (= (len q) 128); nothing asks for that here.
/// It needs (= (len umuk) 128); nothing asks for that here.
/// It needs (= (len hsign) 128); nothing asks for that here.
/// Optimized two-pass kernel:
/// - Applies fast block-16 Walsh-Hadamard U to rotated queries via 4-stage butterfly
/// - Factors Q5 key scale/offset and Q4 value scale/offset; hoists v_xmin into scalar vxm_acc
/// - Exact Chan-Welford downdate (mu_1 diamond^-1 mu_2) for M_t \ U_t with Delta_b^{(U)}
/// - 4-core parallel (each c 4 ...) for U_t K scoring + register-resident 4-bit V accumulation
/// - Applies final U^T = diag(s) (I_8 x (1/4) H_16) once to out[0..127]
/// Scratch for 16-dim FWHT of rotated query
/// In-place block-16 FWHT (1/4 * H_16) on qt[blk..blk+15]
#[inline]
fn fwht16_blk(blk: i64, qt: &mut [f64; 128]) {
    let i: i64 = blk + 0 * 2;
    let x: f64 = qt.at(i);
    let y: f64 = qt.at(i + 1);
    qt.put(i, x + y);
    qt.put(i + 1, x - y);
    let i_2: i64 = blk + 1 * 2;
    let x_2: f64 = qt.at(i_2);
    let y_2: f64 = qt.at(i_2 + 1);
    qt.put(i_2, x_2 + y_2);
    qt.put(i_2 + 1, x_2 - y_2);
    let i_3: i64 = blk + 2 * 2;
    let x_3: f64 = qt.at(i_3);
    let y_3: f64 = qt.at(i_3 + 1);
    qt.put(i_3, x_3 + y_3);
    qt.put(i_3 + 1, x_3 - y_3);
    let i_4: i64 = blk + 3 * 2;
    let x_4: f64 = qt.at(i_4);
    let y_4: f64 = qt.at(i_4 + 1);
    qt.put(i_4, x_4 + y_4);
    qt.put(i_4 + 1, x_4 - y_4);
    let i_5: i64 = blk + 4 * 2;
    let x_5: f64 = qt.at(i_5);
    let y_5: f64 = qt.at(i_5 + 1);
    qt.put(i_5, x_5 + y_5);
    qt.put(i_5 + 1, x_5 - y_5);
    let i_6: i64 = blk + 5 * 2;
    let x_6: f64 = qt.at(i_6);
    let y_6: f64 = qt.at(i_6 + 1);
    qt.put(i_6, x_6 + y_6);
    qt.put(i_6 + 1, x_6 - y_6);
    let i_7: i64 = blk + 6 * 2;
    let x_7: f64 = qt.at(i_7);
    let y_7: f64 = qt.at(i_7 + 1);
    qt.put(i_7, x_7 + y_7);
    qt.put(i_7 + 1, x_7 - y_7);
    let i_8: i64 = blk + 7 * 2;
    let x_8: f64 = qt.at(i_8);
    let y_8: f64 = qt.at(i_8 + 1);
    qt.put(i_8, x_8 + y_8);
    qt.put(i_8 + 1, x_8 - y_8);
    let b: i64 = blk + 0 * 4;
    let x_9: f64 = qt.at(b + 0);
    let y_9: f64 = qt.at(b + (0 + 2));
    qt.put(b + 0, x_9 + y_9);
    qt.put(b + (0 + 2), x_9 - y_9);
    let x_10: f64 = qt.at(b + 1);
    let y_10: f64 = qt.at(b + (1 + 2));
    qt.put(b + 1, x_10 + y_10);
    qt.put(b + (1 + 2), x_10 - y_10);
    let b_2: i64 = blk + 1 * 4;
    let x_11: f64 = qt.at(b_2 + 0);
    let y_11: f64 = qt.at(b_2 + (0 + 2));
    qt.put(b_2 + 0, x_11 + y_11);
    qt.put(b_2 + (0 + 2), x_11 - y_11);
    let x_12: f64 = qt.at(b_2 + 1);
    let y_12: f64 = qt.at(b_2 + (1 + 2));
    qt.put(b_2 + 1, x_12 + y_12);
    qt.put(b_2 + (1 + 2), x_12 - y_12);
    let b_3: i64 = blk + 2 * 4;
    let x_13: f64 = qt.at(b_3 + 0);
    let y_13: f64 = qt.at(b_3 + (0 + 2));
    qt.put(b_3 + 0, x_13 + y_13);
    qt.put(b_3 + (0 + 2), x_13 - y_13);
    let x_14: f64 = qt.at(b_3 + 1);
    let y_14: f64 = qt.at(b_3 + (1 + 2));
    qt.put(b_3 + 1, x_14 + y_14);
    qt.put(b_3 + (1 + 2), x_14 - y_14);
    let b_4: i64 = blk + 3 * 4;
    let x_15: f64 = qt.at(b_4 + 0);
    let y_15: f64 = qt.at(b_4 + (0 + 2));
    qt.put(b_4 + 0, x_15 + y_15);
    qt.put(b_4 + (0 + 2), x_15 - y_15);
    let x_16: f64 = qt.at(b_4 + 1);
    let y_16: f64 = qt.at(b_4 + (1 + 2));
    qt.put(b_4 + 1, x_16 + y_16);
    qt.put(b_4 + (1 + 2), x_16 - y_16);
    let b_5: i64 = blk + 0 * 8;
    let x_17: f64 = qt.at(b_5 + 0);
    let y_17: f64 = qt.at(b_5 + (0 + 4));
    qt.put(b_5 + 0, x_17 + y_17);
    qt.put(b_5 + (0 + 4), x_17 - y_17);
    let x_18: f64 = qt.at(b_5 + 1);
    let y_18: f64 = qt.at(b_5 + (1 + 4));
    qt.put(b_5 + 1, x_18 + y_18);
    qt.put(b_5 + (1 + 4), x_18 - y_18);
    let x_19: f64 = qt.at(b_5 + 2);
    let y_19: f64 = qt.at(b_5 + (2 + 4));
    qt.put(b_5 + 2, x_19 + y_19);
    qt.put(b_5 + (2 + 4), x_19 - y_19);
    let x_20: f64 = qt.at(b_5 + 3);
    let y_20: f64 = qt.at(b_5 + (3 + 4));
    qt.put(b_5 + 3, x_20 + y_20);
    qt.put(b_5 + (3 + 4), x_20 - y_20);
    let b_6: i64 = blk + 1 * 8;
    let x_21: f64 = qt.at(b_6 + 0);
    let y_21: f64 = qt.at(b_6 + (0 + 4));
    qt.put(b_6 + 0, x_21 + y_21);
    qt.put(b_6 + (0 + 4), x_21 - y_21);
    let x_22: f64 = qt.at(b_6 + 1);
    let y_22: f64 = qt.at(b_6 + (1 + 4));
    qt.put(b_6 + 1, x_22 + y_22);
    qt.put(b_6 + (1 + 4), x_22 - y_22);
    let x_23: f64 = qt.at(b_6 + 2);
    let y_23: f64 = qt.at(b_6 + (2 + 4));
    qt.put(b_6 + 2, x_23 + y_23);
    qt.put(b_6 + (2 + 4), x_23 - y_23);
    let x_24: f64 = qt.at(b_6 + 3);
    let y_24: f64 = qt.at(b_6 + (3 + 4));
    qt.put(b_6 + 3, x_24 + y_24);
    qt.put(b_6 + (3 + 4), x_24 - y_24);
    let x_25: f64 = qt.at(blk + 0);
    let y_25: f64 = qt.at(blk + (0 + 8));
    qt.put(blk + 0, 0.25 * (x_25 + y_25));
    qt.put(blk + (0 + 8), 0.25 * (x_25 - y_25));
    let x_26: f64 = qt.at(blk + 1);
    let y_26: f64 = qt.at(blk + (1 + 8));
    qt.put(blk + 1, 0.25 * (x_26 + y_26));
    qt.put(blk + (1 + 8), 0.25 * (x_26 - y_26));
    let x_27: f64 = qt.at(blk + 2);
    let y_27: f64 = qt.at(blk + (2 + 8));
    qt.put(blk + 2, 0.25 * (x_27 + y_27));
    qt.put(blk + (2 + 8), 0.25 * (x_27 - y_27));
    let x_28: f64 = qt.at(blk + 3);
    let y_28: f64 = qt.at(blk + (3 + 8));
    qt.put(blk + 3, 0.25 * (x_28 + y_28));
    qt.put(blk + (3 + 8), 0.25 * (x_28 - y_28));
    let x_29: f64 = qt.at(blk + 4);
    let y_29: f64 = qt.at(blk + (4 + 8));
    qt.put(blk + 4, 0.25 * (x_29 + y_29));
    qt.put(blk + (4 + 8), 0.25 * (x_29 - y_29));
    let x_30: f64 = qt.at(blk + 5);
    let y_30: f64 = qt.at(blk + (5 + 8));
    qt.put(blk + 5, 0.25 * (x_30 + y_30));
    qt.put(blk + (5 + 8), 0.25 * (x_30 - y_30));
    let x_31: f64 = qt.at(blk + 6);
    let y_31: f64 = qt.at(blk + (6 + 8));
    qt.put(blk + 6, 0.25 * (x_31 + y_31));
    qt.put(blk + (6 + 8), 0.25 * (x_31 - y_31));
    let x_32: f64 = qt.at(blk + 7);
    let y_32: f64 = qt.at(blk + (7 + 8));
    qt.put(blk + 7, 0.25 * (x_32 + y_32));
    qt.put(blk + (7 + 8), 0.25 * (x_32 - y_32));
}

/// Compute U * R(dp) * q into own scratch qt[0..127]
#[inline]
fn make_uq_rope(rbase: i64, ropecs: &[f64], q: &[f64], hsign: &[f64], qt: &mut [f64; 128]) {
    for blk in steps(0, 128, 16) {
        let idx_: i64 = blk + 0 * 2;
        let cs: f64 = ropecs.at(rbase + idx_);
        let sn: f64 = ropecs.at(rbase + (idx_ + 1));
        let q0: f64 = q.at(idx_);
        let q1: f64 = q.at(idx_ + 1);
        qt.put(idx_, hsign.at(idx_) * (cs * q0 - sn * q1));
        qt.put(idx_ + 1, hsign.at(idx_ + 1) * (sn * q0 + cs * q1));
        let idx__2: i64 = blk + 1 * 2;
        let cs_2: f64 = ropecs.at(rbase + idx__2);
        let sn_2: f64 = ropecs.at(rbase + (idx__2 + 1));
        let q0_2: f64 = q.at(idx__2);
        let q1_2: f64 = q.at(idx__2 + 1);
        qt.put(idx__2, hsign.at(idx__2) * (cs_2 * q0_2 - sn_2 * q1_2));
        qt.put(idx__2 + 1, hsign.at(idx__2 + 1) * (sn_2 * q0_2 + cs_2 * q1_2));
        let idx__3: i64 = blk + 2 * 2;
        let cs_3: f64 = ropecs.at(rbase + idx__3);
        let sn_3: f64 = ropecs.at(rbase + (idx__3 + 1));
        let q0_3: f64 = q.at(idx__3);
        let q1_3: f64 = q.at(idx__3 + 1);
        qt.put(idx__3, hsign.at(idx__3) * (cs_3 * q0_3 - sn_3 * q1_3));
        qt.put(idx__3 + 1, hsign.at(idx__3 + 1) * (sn_3 * q0_3 + cs_3 * q1_3));
        let idx__4: i64 = blk + 3 * 2;
        let cs_4: f64 = ropecs.at(rbase + idx__4);
        let sn_4: f64 = ropecs.at(rbase + (idx__4 + 1));
        let q0_4: f64 = q.at(idx__4);
        let q1_4: f64 = q.at(idx__4 + 1);
        qt.put(idx__4, hsign.at(idx__4) * (cs_4 * q0_4 - sn_4 * q1_4));
        qt.put(idx__4 + 1, hsign.at(idx__4 + 1) * (sn_4 * q0_4 + cs_4 * q1_4));
        let idx__5: i64 = blk + 4 * 2;
        let cs_5: f64 = ropecs.at(rbase + idx__5);
        let sn_5: f64 = ropecs.at(rbase + (idx__5 + 1));
        let q0_5: f64 = q.at(idx__5);
        let q1_5: f64 = q.at(idx__5 + 1);
        qt.put(idx__5, hsign.at(idx__5) * (cs_5 * q0_5 - sn_5 * q1_5));
        qt.put(idx__5 + 1, hsign.at(idx__5 + 1) * (sn_5 * q0_5 + cs_5 * q1_5));
        let idx__6: i64 = blk + 5 * 2;
        let cs_6: f64 = ropecs.at(rbase + idx__6);
        let sn_6: f64 = ropecs.at(rbase + (idx__6 + 1));
        let q0_6: f64 = q.at(idx__6);
        let q1_6: f64 = q.at(idx__6 + 1);
        qt.put(idx__6, hsign.at(idx__6) * (cs_6 * q0_6 - sn_6 * q1_6));
        qt.put(idx__6 + 1, hsign.at(idx__6 + 1) * (sn_6 * q0_6 + cs_6 * q1_6));
        let idx__7: i64 = blk + 6 * 2;
        let cs_7: f64 = ropecs.at(rbase + idx__7);
        let sn_7: f64 = ropecs.at(rbase + (idx__7 + 1));
        let q0_7: f64 = q.at(idx__7);
        let q1_7: f64 = q.at(idx__7 + 1);
        qt.put(idx__7, hsign.at(idx__7) * (cs_7 * q0_7 - sn_7 * q1_7));
        qt.put(idx__7 + 1, hsign.at(idx__7 + 1) * (sn_7 * q0_7 + cs_7 * q1_7));
        let idx__8: i64 = blk + 7 * 2;
        let cs_8: f64 = ropecs.at(rbase + idx__8);
        let sn_8: f64 = ropecs.at(rbase + (idx__8 + 1));
        let q0_8: f64 = q.at(idx__8);
        let q1_8: f64 = q.at(idx__8 + 1);
        qt.put(idx__8, hsign.at(idx__8) * (cs_8 * q0_8 - sn_8 * q1_8));
        qt.put(idx__8 + 1, hsign.at(idx__8 + 1) * (sn_8 * q0_8 + cs_8 * q1_8));
        fwht16_blk(blk, qt);
    }
}

#[inline]
fn make_uq_mcs(mbase: i64, mcs: &[f64], q: &[f64], hsign: &[f64], qt: &mut [f64; 128]) {
    for blk in steps(0, 128, 16) {
        let idx_: i64 = blk + 0 * 2;
        let cs: f64 = mcs.at(mbase + idx_);
        let sn: f64 = mcs.at(mbase + (idx_ + 1));
        let q0: f64 = q.at(idx_);
        let q1: f64 = q.at(idx_ + 1);
        qt.put(idx_, hsign.at(idx_) * (cs * q0 - sn * q1));
        qt.put(idx_ + 1, hsign.at(idx_ + 1) * (sn * q0 + cs * q1));
        let idx__2: i64 = blk + 1 * 2;
        let cs_2: f64 = mcs.at(mbase + idx__2);
        let sn_2: f64 = mcs.at(mbase + (idx__2 + 1));
        let q0_2: f64 = q.at(idx__2);
        let q1_2: f64 = q.at(idx__2 + 1);
        qt.put(idx__2, hsign.at(idx__2) * (cs_2 * q0_2 - sn_2 * q1_2));
        qt.put(idx__2 + 1, hsign.at(idx__2 + 1) * (sn_2 * q0_2 + cs_2 * q1_2));
        let idx__3: i64 = blk + 2 * 2;
        let cs_3: f64 = mcs.at(mbase + idx__3);
        let sn_3: f64 = mcs.at(mbase + (idx__3 + 1));
        let q0_3: f64 = q.at(idx__3);
        let q1_3: f64 = q.at(idx__3 + 1);
        qt.put(idx__3, hsign.at(idx__3) * (cs_3 * q0_3 - sn_3 * q1_3));
        qt.put(idx__3 + 1, hsign.at(idx__3 + 1) * (sn_3 * q0_3 + cs_3 * q1_3));
        let idx__4: i64 = blk + 3 * 2;
        let cs_4: f64 = mcs.at(mbase + idx__4);
        let sn_4: f64 = mcs.at(mbase + (idx__4 + 1));
        let q0_4: f64 = q.at(idx__4);
        let q1_4: f64 = q.at(idx__4 + 1);
        qt.put(idx__4, hsign.at(idx__4) * (cs_4 * q0_4 - sn_4 * q1_4));
        qt.put(idx__4 + 1, hsign.at(idx__4 + 1) * (sn_4 * q0_4 + cs_4 * q1_4));
        let idx__5: i64 = blk + 4 * 2;
        let cs_5: f64 = mcs.at(mbase + idx__5);
        let sn_5: f64 = mcs.at(mbase + (idx__5 + 1));
        let q0_5: f64 = q.at(idx__5);
        let q1_5: f64 = q.at(idx__5 + 1);
        qt.put(idx__5, hsign.at(idx__5) * (cs_5 * q0_5 - sn_5 * q1_5));
        qt.put(idx__5 + 1, hsign.at(idx__5 + 1) * (sn_5 * q0_5 + cs_5 * q1_5));
        let idx__6: i64 = blk + 5 * 2;
        let cs_6: f64 = mcs.at(mbase + idx__6);
        let sn_6: f64 = mcs.at(mbase + (idx__6 + 1));
        let q0_6: f64 = q.at(idx__6);
        let q1_6: f64 = q.at(idx__6 + 1);
        qt.put(idx__6, hsign.at(idx__6) * (cs_6 * q0_6 - sn_6 * q1_6));
        qt.put(idx__6 + 1, hsign.at(idx__6 + 1) * (sn_6 * q0_6 + cs_6 * q1_6));
        let idx__7: i64 = blk + 6 * 2;
        let cs_7: f64 = mcs.at(mbase + idx__7);
        let sn_7: f64 = mcs.at(mbase + (idx__7 + 1));
        let q0_7: f64 = q.at(idx__7);
        let q1_7: f64 = q.at(idx__7 + 1);
        qt.put(idx__7, hsign.at(idx__7) * (cs_7 * q0_7 - sn_7 * q1_7));
        qt.put(idx__7 + 1, hsign.at(idx__7 + 1) * (sn_7 * q0_7 + cs_7 * q1_7));
        let idx__8: i64 = blk + 7 * 2;
        let cs_8: f64 = mcs.at(mbase + idx__8);
        let sn_8: f64 = mcs.at(mbase + (idx__8 + 1));
        let q0_8: f64 = q.at(idx__8);
        let q1_8: f64 = q.at(idx__8 + 1);
        qt.put(idx__8, hsign.at(idx__8) * (cs_8 * q0_8 - sn_8 * q1_8));
        qt.put(idx__8 + 1, hsign.at(idx__8 + 1) * (sn_8 * q0_8 + cs_8 * q1_8));
        fwht16_blk(blk, qt);
    }
}

/// It needs (= 0 (% n 80)); nothing asks for that here.
/// It needs (= (len vu4) (* (/ n 80) 64)); nothing asks for that here.
/// It needs (= (len umeta) (* (/ n 80) 4)); nothing asks for that here.
/// It needs (= 0 (% (len kh) 128)); nothing asks for that here.
/// It needs (= (len vh) (len kh)); nothing asks for that here.
/// It needs (= (len hrel) (/ (len kh) 128)); nothing asks for that here.
/// It needs (>= (len hrel) 16); nothing asks for that here.
/// It needs (= 0 (% (len mk1) 128)); nothing asks for that here.
/// It needs (= (len mv1) (len mk1)); nothing asks for that here.
/// It needs (= (len mM1) (len mk1)); nothing asks for that here.
/// It needs (= (len mk2) (len mk1)); nothing asks for that here.
/// It needs (= (len mv2) (len mk1)); nothing asks for that here.
/// It needs (= (len mM2) (len mk1)); nothing asks for that here.
/// It needs (= (len mmeta) (* (/ (len mk1) 128) 3)); nothing asks for that here.
/// It needs (= (len mcs) (len mk1)); nothing asks for that here.
/// It needs (= (len q) 128); nothing asks for that here.
/// It needs (= (len umuk) 128); nothing asks for that here.
/// It needs (= (len hsign) 128); nothing asks for that here.
/// Optimized two-pass kernel:
/// - Applies fast block-16 Walsh-Hadamard U to rotated queries via 4-stage butterfly
/// - Factors Q5 key scale/offset and Q4 value scale/offset; hoists v_xmin into scalar vxm_acc
/// - Exact Chan-Welford downdate (mu_1 diamond^-1 mu_2) for M_t \ U_t with Delta_b^{(U)}
/// - 4-core parallel (each c 4 ...) for U_t K scoring + register-resident 4-bit V accumulation
/// - Applies final U^T = diag(s) (I_8 x (1/4) H_16) once to out[0..127]
/// Scratch for 16-dim FWHT of rotated query
/// In-place block-16 FWHT (1/4 * H_16) on qt[blk..blk+15]
pub fn k2_v2_hadamard_welford(ku5: &[u8], vu4: &[u8], umeta: &[f64], kh: &[f64], vh: &[f64], hrel: &[u32], mk1: &[f64], mv1: &[f64], mM1: &[f64], mk2: &[f64], mv2: &[f64], mM2: &[f64], mmeta: &[f64], mcs: &[f64], ropecs: &[f64], q: &[f64], umuk: &[f64], hsign: &[f64], out: &mut [f64; 128], u_logits: &mut [f64], u_wv: &mut [f64], h_logits: &mut [f64], m_logits: &mut [f64], qt: &mut [f64; 128]) {
    let nu: i64 = (ku5.len() as i64).div_euclid(80);
    let nh: i64 = hrel.len() as i64;
    let nm: i64 = (mk1.len() as i64) >> 7;
    let w_rec: i64 = nh - 16;
    let dp0: i64 = w_rec + nu - 1;
    // alpha_d * ln(2) = 1 / sqrt(128), inv_2d = 1 / 256
    let alpha_d: f64 = 0.12751743082459868;
    let ln2: f64 = 0.6931471805599453;
    let inv_2d_log2e: f64 = 0.005635527503472513;
    let mut max_s: f64 = -1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.0;
    // Pass 1a: 5-bit K scoring in Hadamard space
    for j in 0..nu {
        make_uq_rope((dp0 - j) * 128, ropecs, q, hsign, qt);
        let kbase: i64 = j * 80;
        let mbase: i64 = j * 4;
        let ksc: f64 = umeta.at(mbase);
        let kxm: f64 = umeta.at(mbase + 1);
        let mut d0: f64 = 0.0;
        let mut d1: f64 = 0.0;
        let mut d2: f64 = 0.0;
        let mut d3: f64 = 0.0;
        let mut s0: f64 = 0.0;
        let mut s1: f64 = 0.0;
        let mut s2: f64 = 0.0;
        let mut s3: f64 = 0.0;
        let mut c0_acc: f64 = 0.0;
        let mut c1_acc: f64 = 0.0;
        for grp in 0i64..16 {
            let bits: i64 = ku5.at64(kbase + grp * 5);
            let dbase: i64 = grp * 8;
            let i0: i64 = dbase + 0 * 2;
            let i1: i64 = i0 + 1;
            let q0: f64 = qt.at(i0);
            let q1: f64 = qt.at(i1);
            let c0: f64 = real(((bits as u64 >> ((0i64 * 10i64) & 63)) as i64) & 31);
            let c1: f64 = real(((bits as u64 >> ((0i64 * 10i64 + 5i64) & 63)) as i64) & 31);
            d0 = d0 + q0 * c0 + q1 * c1;
            s0 = s0 + q0 + q1;
            let i0_2: i64 = dbase + 1 * 2;
            let i1_2: i64 = i0_2 + 1;
            let q0_2: f64 = qt.at(i0_2);
            let q1_2: f64 = qt.at(i1_2);
            let c0_2: f64 = real(((bits as u64 >> ((1i64 * 10i64) & 63)) as i64) & 31);
            let c1_2: f64 = real(((bits as u64 >> ((1i64 * 10i64 + 5i64) & 63)) as i64) & 31);
            d1 = d1 + q0_2 * c0_2 + q1_2 * c1_2;
            s1 = s1 + q0_2 + q1_2;
            let i0_3: i64 = dbase + 2 * 2;
            let i1_3: i64 = i0_3 + 1;
            let q0_3: f64 = qt.at(i0_3);
            let q1_3: f64 = qt.at(i1_3);
            let c0_3: f64 = real(((bits as u64 >> ((2i64 * 10i64) & 63)) as i64) & 31);
            let c1_3: f64 = real(((bits as u64 >> ((2i64 * 10i64 + 5i64) & 63)) as i64) & 31);
            d2 = d2 + q0_3 * c0_3 + q1_3 * c1_3;
            s2 = s2 + q0_3 + q1_3;
            let i0_4: i64 = dbase + 3 * 2;
            let i1_4: i64 = i0_4 + 1;
            let q0_4: f64 = qt.at(i0_4);
            let q1_4: f64 = qt.at(i1_4);
            let c0_4: f64 = real(((bits as u64 >> ((3i64 * 10i64) & 63)) as i64) & 31);
            let c1_4: f64 = real(((bits as u64 >> ((3i64 * 10i64 + 5i64) & 63)) as i64) & 31);
            d3 = d3 + q0_4 * c0_4 + q1_4 * c1_4;
            s3 = s3 + q0_4 + q1_4;
            let i0_5: i64 = dbase + 0 * 2;
            c0_acc = c0_acc + qt.at(i0_5) * umuk.at(i0_5);
            c1_acc = c1_acc + qt.at(i0_5 + 1) * umuk.at(i0_5 + 1);
            let i0_6: i64 = dbase + 1 * 2;
            c0_acc = c0_acc + qt.at(i0_6) * umuk.at(i0_6);
            c1_acc = c1_acc + qt.at(i0_6 + 1) * umuk.at(i0_6 + 1);
            let i0_7: i64 = dbase + 2 * 2;
            c0_acc = c0_acc + qt.at(i0_7) * umuk.at(i0_7);
            c1_acc = c1_acc + qt.at(i0_7 + 1) * umuk.at(i0_7 + 1);
            let i0_8: i64 = dbase + 3 * 2;
            c0_acc = c0_acc + qt.at(i0_8) * umuk.at(i0_8);
            c1_acc = c1_acc + qt.at(i0_8 + 1) * umuk.at(i0_8 + 1);
        }
        let dot: f64 = ksc * (d0 + d1 + (d2 + d3)) + kxm * (s0 + s1 + (s2 + s3)) + (c0_acc + c1_acc);
        let logit: f64 = alpha_d * dot;
        u_logits.put(j, logit);
        max_s = most(max_s, logit);
    }
    // Pass 1b: Score hot full-precision tokens H_t (in Hadamard space + U*mu_K)
    for j in 0..nh {
        make_uq_rope(hrel.at(j) * 128, ropecs, q, hsign, qt);
        let hbase: i64 = j * 128;
        let mut d0: f64 = 0.0;
        let mut d1: f64 = 0.0;
        let mut d2: f64 = 0.0;
        let mut d3: f64 = 0.0;
        for i in steps(0, 128, 4) {
            let ii: i64 = i + 0;
            d0 = d0 + qt.at(ii) * (kh.at(hbase + ii) + umuk.at(ii));
            let ii_2: i64 = i + 1;
            d1 = d1 + qt.at(ii_2) * (kh.at(hbase + ii_2) + umuk.at(ii_2));
            let ii_3: i64 = i + 2;
            d2 = d2 + qt.at(ii_3) * (kh.at(hbase + ii_3) + umuk.at(ii_3));
            let ii_4: i64 = i + 3;
            d3 = d3 + qt.at(ii_4) * (kh.at(hbase + ii_4) + umuk.at(ii_4));
        }
        let logit: f64 = alpha_d * (d0 + d1 + (d2 + d3));
        h_logits.put(j, logit);
        max_s = most(max_s, logit);
    }
    // Pass 1c: Score dyadic buckets M_t \ U_t with exact Chan-Welford downdate (diamond^-1) + Delta_b^{(U)}
    for b in 0..nm {
        make_uq_mcs(b * 128, mcs, q, hsign, qt);
        let mbase: i64 = b * 128;
        let m1: f64 = mmeta.at(b * 3);
        let m2: f64 = mmeta.at(b * 3 + 1);
        let gb: f64 = mmeta.at(b * 3 + 2);
        let mp: f64 = m1 - m2;
        let mut dot: f64 = 0.0;
        let mut var_q: f64 = 0.0;
        let inv_mp: f64 = 1.0 / mp;
        let coef: f64 = if m2 > 0.0 { m1 * m2 / mp } else { 0.0 };
        for i in 0..128 {
            let qv: f64 = qt.at(i);
            let k1: f64 = mk1.at(mbase + i);
            let M1: f64 = mM1.at(mbase + i);
            if m2 > 0.0 {
                let k2: f64 = mk2.at(mbase + i);
                let dk: f64 = k2 - k1;
                let kp: f64 = (m1 * k1 - m2 * k2) * inv_mp;
                let Mp: f64 = M1 - mM2.at(mbase + i) - coef * dk * dk;
                let vp: f64 = most(0.0, Mp * inv_mp);
                dot = dot + qv * (kp + umuk.at(i));
                var_q = var_q + qv * qv * vp;
            } else {
                let vp: f64 = most(0.0, M1 * inv_mp);
                dot = dot + qv * (k1 + umuk.at(i));
                var_q = var_q + qv * qv * vp;
            }
        }
        let delta: f64 = gb * inv_2d_log2e * var_q;
        let logit: f64 = alpha_d * dot + delta;
        m_logits.put(b, logit);
        max_s = most(max_s, logit);
    }
    // Pass 2a: Base-2 exp + register-resident 4-bit V accumulation
    let mut z_sum: f64 = 0.0;
    let mut vxm_acc: f64 = 0.0;
    for j in 0..nu {
        let w: f64 = exp((u_logits.at(j) - max_s) * ln2);
        let mbase: i64 = j * 4;
        z_sum = z_sum + w;
        vxm_acc = vxm_acc + w * umeta.at(mbase + 3);
        u_wv.put(j, w * umeta.at(mbase + 2));
    }
    for grp in 0i64..16 {
        let goff: i64 = grp * 4;
        let dbase: i64 = grp * 8;
        let mut a: f64 = 0.0;
        let mut a_2: f64 = 0.0;
        let mut a_3: f64 = 0.0;
        let mut a_4: f64 = 0.0;
        let mut a_5: f64 = 0.0;
        let mut a_6: f64 = 0.0;
        let mut a_7: f64 = 0.0;
        let mut a_8: f64 = 0.0;
        for j in 0..nu {
            let wv: f64 = u_wv.at(j);
            let bits: i64 = vu4.at64(j * 64 + goff);
            a = a + wv * real(((bits as u64 >> ((0i64 * 4i64) & 63)) as i64) & 15);
            a_2 = a_2 + wv * real(((bits as u64 >> ((1i64 * 4i64) & 63)) as i64) & 15);
            a_3 = a_3 + wv * real(((bits as u64 >> ((2i64 * 4i64) & 63)) as i64) & 15);
            a_4 = a_4 + wv * real(((bits as u64 >> ((3i64 * 4i64) & 63)) as i64) & 15);
            a_5 = a_5 + wv * real(((bits as u64 >> ((4i64 * 4i64) & 63)) as i64) & 15);
            a_6 = a_6 + wv * real(((bits as u64 >> ((5i64 * 4i64) & 63)) as i64) & 15);
            a_7 = a_7 + wv * real(((bits as u64 >> ((6i64 * 4i64) & 63)) as i64) & 15);
            a_8 = a_8 + wv * real(((bits as u64 >> ((7i64 * 4i64) & 63)) as i64) & 15);
        }
        out.put(dbase + 0, a);
        out.put(dbase + 1, a_2);
        out.put(dbase + 2, a_3);
        out.put(dbase + 3, a_4);
        out.put(dbase + 4, a_5);
        out.put(dbase + 5, a_6);
        out.put(dbase + 6, a_7);
        out.put(dbase + 7, a_8);
    }
    // Pass 2b: Accumulate hot H_t V (in Hadamard space)
    for j in 0..nh {
        let w: f64 = exp((h_logits.at(j) - max_s) * ln2);
        let hbase: i64 = j * 128;
        z_sum = z_sum + w;
        for d in 0..128 {
            out.put(d, out.at(d) + w * vh.at(hbase + d));
        }
    }
    // Pass 2c: Accumulate downdated dyadic V for M_t \ U_t (in Hadamard space)
    for b in 0..nm {
        let m1: f64 = mmeta.at(b * 3);
        let m2: f64 = mmeta.at(b * 3 + 1);
        let mp: f64 = m1 - m2;
        let w: f64 = mp * exp((m_logits.at(b) - max_s) * ln2);
        let mbase: i64 = b * 128;
        z_sum = z_sum + w;
        if m2 > 0.0 {
            let inv_mp: f64 = 1.0 / mp;
            for d in 0..128 {
                let vp: f64 = (m1 * mv1.at(mbase + d) - m2 * mv2.at(mbase + d)) * inv_mp;
                out.put(d, out.at(d) + w * vp);
            }
        } else {
            for d in 0..128 {
                out.put(d, out.at(d) + w * mv1.at(mbase + d));
            }
        }
    }
    // Normalize by Z_t and apply final inverse Hadamard U^T = diag(s) (I_8 x (1/4) H_16)
    let inv_z: f64 = 1.0 / z_sum;
    for d in 0..128 {
        qt.put(d, (out.at(d) + vxm_acc) * inv_z);
    }
    for blk in steps(0, 128, 16) {
        fwht16_blk(blk, qt);
        let d: i64 = blk + 0;
        out.put(d, hsign.at(d) * qt.at(d));
        let d_2: i64 = blk + 1;
        out.put(d_2, hsign.at(d_2) * qt.at(d_2));
        let d_3: i64 = blk + 2;
        out.put(d_3, hsign.at(d_3) * qt.at(d_3));
        let d_4: i64 = blk + 3;
        out.put(d_4, hsign.at(d_4) * qt.at(d_4));
        let d_5: i64 = blk + 4;
        out.put(d_5, hsign.at(d_5) * qt.at(d_5));
        let d_6: i64 = blk + 5;
        out.put(d_6, hsign.at(d_6) * qt.at(d_6));
        let d_7: i64 = blk + 6;
        out.put(d_7, hsign.at(d_7) * qt.at(d_7));
        let d_8: i64 = blk + 7;
        out.put(d_8, hsign.at(d_8) * qt.at(d_8));
        let d_9: i64 = blk + 8;
        out.put(d_9, hsign.at(d_9) * qt.at(d_9));
        let d_10: i64 = blk + 9;
        out.put(d_10, hsign.at(d_10) * qt.at(d_10));
        let d_11: i64 = blk + 10;
        out.put(d_11, hsign.at(d_11) * qt.at(d_11));
        let d_12: i64 = blk + 11;
        out.put(d_12, hsign.at(d_12) * qt.at(d_12));
        let d_13: i64 = blk + 12;
        out.put(d_13, hsign.at(d_13) * qt.at(d_13));
        let d_14: i64 = blk + 13;
        out.put(d_14, hsign.at(d_14) * qt.at(d_14));
        let d_15: i64 = blk + 14;
        out.put(d_15, hsign.at(d_15) * qt.at(d_15));
        let d_16: i64 = blk + 15;
        out.put(d_16, hsign.at(d_16) * qt.at(d_16));
    }
}

pub fn k2_v2_hadamard_welford_needs(ku5: &[u8], vu4: &[u8], umeta: &[f64], kh: &[f64], vh: &[f64], hrel: &[u32], mk1: &[f64], mv1: &[f64], mM1: &[f64], mk2: &[f64], mv2: &[f64], mM2: &[f64], mmeta: &[f64], mcs: &[f64], q: &[f64], umuk: &[f64], hsign: &[f64]) -> f64 {
    real(if 0 == (ku5.len() as i64).rem_euclid(80) { if (vu4.len() as i64) == (ku5.len() as i64).div_euclid(80) * 64 { if (umeta.len() as i64) == (ku5.len() as i64).div_euclid(80) * 4 { if 0 == ((kh.len() as i64) & 127) { if (vh.len() as i64) == (kh.len() as i64) { if (hrel.len() as i64) == ((kh.len() as i64) >> 7) { if (hrel.len() as i64) >= 16 { if 0 == ((mk1.len() as i64) & 127) { if (mv1.len() as i64) == (mk1.len() as i64) { if (mM1.len() as i64) == (mk1.len() as i64) { if (mk2.len() as i64) == (mk1.len() as i64) { if (mv2.len() as i64) == (mk1.len() as i64) { if (mM2.len() as i64) == (mk1.len() as i64) { if (mmeta.len() as i64) == ((mk1.len() as i64) >> 7) * 3 { if (mcs.len() as i64) == (mk1.len() as i64) { if (q.len() as i64) == 128 { if (umuk.len() as i64) == 128 { if (hsign.len() as i64) == 128 { 0 } else { 18 } } else { 17 } } else { 16 } } else { 15 } } else { 14 } } else { 13 } } else { 12 } } else { 11 } } else { 10 } } else { 9 } } else { 8 } } else { 7 } } else { 6 } } else { 5 } } else { 4 } } else { 3 } } else { 2 } } else { 1 })
}
