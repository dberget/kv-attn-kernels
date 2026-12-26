//! Reads and writes the same files as `ouro run`: ARRAY=PATH, and NUMBER=5 for a number.
#![allow(unused, non_snake_case)]
use k2_v2_hadamard_welford::K2V2HadamardWelford;

fn main() {
    let mut given_ku5: Option<Vec<u8>> = None;
    let mut given_vu4: Option<Vec<u8>> = None;
    let mut given_umeta: Option<Vec<f64>> = None;
    let mut given_kh: Option<Vec<f64>> = None;
    let mut given_vh: Option<Vec<f64>> = None;
    let mut given_hrel: Option<Vec<u32>> = None;
    let mut given_mk1: Option<Vec<f64>> = None;
    let mut given_mv1: Option<Vec<f64>> = None;
    let mut given_mM1: Option<Vec<f64>> = None;
    let mut given_mk2: Option<Vec<f64>> = None;
    let mut given_mv2: Option<Vec<f64>> = None;
    let mut given_mM2: Option<Vec<f64>> = None;
    let mut given_mmeta: Option<Vec<f64>> = None;
    let mut given_mcs: Option<Vec<f64>> = None;
    let mut given_ropecs: Option<Vec<f64>> = None;
    let mut given_q: Option<Vec<f64>> = None;
    let mut given_umuk: Option<Vec<f64>> = None;
    let mut given_hsign: Option<Vec<f64>> = None;
    let mut number_x: f64 = 0.0;
    let mut out: Vec<(String, String)> = Vec::new();
    let mut clock = false;
    for a in std::env::args().skip(1) {
        if a == "--clock" { clock = true; continue; }
        let Some((name, value)) = a.split_once('=') else { stop(&format!("what is `{a}`?")) };
        match name {
            "ku5" if given_ku5.is_none() => given_ku5 = Some(read(value)),
            "vu4" if given_vu4.is_none() => given_vu4 = Some(read(value)),
            "umeta" if given_umeta.is_none() => given_umeta = Some(read(value)),
            "kh" if given_kh.is_none() => given_kh = Some(read(value)),
            "vh" if given_vh.is_none() => given_vh = Some(read(value)),
            "hrel" if given_hrel.is_none() => given_hrel = Some(read(value)),
            "mk1" if given_mk1.is_none() => given_mk1 = Some(read(value)),
            "mv1" if given_mv1.is_none() => given_mv1 = Some(read(value)),
            "mM1" if given_mM1.is_none() => given_mM1 = Some(read(value)),
            "mk2" if given_mk2.is_none() => given_mk2 = Some(read(value)),
            "mv2" if given_mv2.is_none() => given_mv2 = Some(read(value)),
            "mM2" if given_mM2.is_none() => given_mM2 = Some(read(value)),
            "mmeta" if given_mmeta.is_none() => given_mmeta = Some(read(value)),
            "mcs" if given_mcs.is_none() => given_mcs = Some(read(value)),
            "ropecs" if given_ropecs.is_none() => given_ropecs = Some(read(value)),
            "q" if given_q.is_none() => given_q = Some(read(value)),
            "umuk" if given_umuk.is_none() => given_umuk = Some(read(value)),
            "hsign" if given_hsign.is_none() => given_hsign = Some(read(value)),
            "x" => number_x = value.parse().unwrap_or_else(|_| stop(&format!("x: `{value}` is no number"))),
            _ => out.push((name.to_string(), value.to_string())),
        }
    }
    let given_ku5 = given_ku5.unwrap_or_else(|| stop("nothing is given for `ku5`: ku5=FILE"));
    let given_vu4 = given_vu4.unwrap_or_else(|| stop("nothing is given for `vu4`: vu4=FILE"));
    let given_umeta = given_umeta.unwrap_or_else(|| stop("nothing is given for `umeta`: umeta=FILE"));
    let given_kh = given_kh.unwrap_or_else(|| stop("nothing is given for `kh`: kh=FILE"));
    let given_vh = given_vh.unwrap_or_else(|| stop("nothing is given for `vh`: vh=FILE"));
    let given_hrel = given_hrel.unwrap_or_else(|| stop("nothing is given for `hrel`: hrel=FILE"));
    let given_mk1 = given_mk1.unwrap_or_else(|| stop("nothing is given for `mk1`: mk1=FILE"));
    let given_mv1 = given_mv1.unwrap_or_else(|| stop("nothing is given for `mv1`: mv1=FILE"));
    let given_mM1 = given_mM1.unwrap_or_else(|| stop("nothing is given for `mM1`: mM1=FILE"));
    let given_mk2 = given_mk2.unwrap_or_else(|| stop("nothing is given for `mk2`: mk2=FILE"));
    let given_mv2 = given_mv2.unwrap_or_else(|| stop("nothing is given for `mv2`: mv2=FILE"));
    let given_mM2 = given_mM2.unwrap_or_else(|| stop("nothing is given for `mM2`: mM2=FILE"));
    let given_mmeta = given_mmeta.unwrap_or_else(|| stop("nothing is given for `mmeta`: mmeta=FILE"));
    let given_mcs = given_mcs.unwrap_or_else(|| stop("nothing is given for `mcs`: mcs=FILE"));
    let given_ropecs = given_ropecs.unwrap_or_else(|| stop("nothing is given for `ropecs`: ropecs=FILE"));
    let given_q = given_q.unwrap_or_else(|| stop("nothing is given for `q`: q=FILE"));
    let given_umuk = given_umuk.unwrap_or_else(|| stop("nothing is given for `umuk`: umuk=FILE"));
    let given_hsign = given_hsign.unwrap_or_else(|| stop("nothing is given for `hsign`: hsign=FILE"));
    let long_ku5 = given_ku5.len();
    let long_vu4 = given_vu4.len();
    let long_umeta = given_umeta.len();
    let long_kh = given_kh.len();
    let long_vh = given_vh.len();
    let long_hrel = given_hrel.len();
    let long_mk1 = given_mk1.len();
    let long_mv1 = given_mv1.len();
    let long_mM1 = given_mM1.len();
    let long_mk2 = given_mk2.len();
    let long_mv2 = given_mv2.len();
    let long_mM2 = given_mM2.len();
    let long_mmeta = given_mmeta.len();
    let long_mcs = given_mcs.len();
    let long_ropecs = given_ropecs.len();
    let long_q = given_q.len();
    let long_umuk = given_umuk.len();
    let long_hsign = given_hsign.len();
    if clock {
        let (mut least, mut all) = (f64::INFINITY, 0.0);
        for turn in 0..40 {
            if turn > 2 && all > 0.3 { break; }
            let mut it = K2V2HadamardWelford::new(given_ku5.clone(), given_vu4.clone(), given_umeta.clone(), given_kh.clone(), given_vh.clone(), given_hrel.clone(), given_mk1.clone(), given_mv1.clone(), given_mM1.clone(), given_mk2.clone(), given_mv2.clone(), given_mM2.clone(), given_mmeta.clone(), given_mcs.clone(), given_ropecs.clone(), given_q.clone(), given_umuk.clone(), given_hsign.clone());
            let t = std::time::Instant::now();
            let _ = std::hint::black_box(it.run());
            std::hint::black_box(&it);
            let s = t.elapsed().as_secs_f64();
            least = least.min(s);
            all += s;
        }
        eprintln!("clock {} ms", least * 1e3);
    }
    let mut it = K2V2HadamardWelford::new(given_ku5, given_vu4, given_umeta, given_kh, given_vh, given_hrel, given_mk1, given_mv1, given_mM1, given_mk2, given_mv2, given_mM2, given_mmeta, given_mcs, given_ropecs, given_q, given_umuk, given_hsign);
    let lack = k2_v2_hadamard_welford::k2_v2_hadamard_welford_needs(&it.ku5, &it.vu4, &it.umeta, &it.kh, &it.vh, &it.hrel, &it.mk1, &it.mv1, &it.mM1, &it.mk2, &it.mv2, &it.mM2, &it.mmeta, &it.mcs, &it.q, &it.umuk, &it.hsign) as i64;
    if lack == 1 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 28: it needs (= 0 (% n 80)), and that is not so here: ")) }
    if lack == 2 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 29: it needs (= (len vu4) (* (/ n 80) 64)), and that is not so here: `vu4` is {} long", (long_vu4 as i64))) }
    if lack == 3 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 30: it needs (= (len umeta) (* (/ n 80) 4)), and that is not so here: `umeta` is {} long", (long_umeta as i64))) }
    if lack == 4 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 31: it needs (= 0 (% (len kh) 128)), and that is not so here: `kh` is {} long", (long_kh as i64))) }
    if lack == 5 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 32: it needs (= (len vh) (len kh)), and that is not so here: `vh` is {} long, `kh` is {} long", (long_vh as i64), (long_kh as i64))) }
    if lack == 6 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 33: it needs (= (len hrel) (/ (len kh) 128)), and that is not so here: `hrel` is {} long, `kh` is {} long", (long_hrel as i64), (long_kh as i64))) }
    if lack == 7 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 34: it needs (>= (len hrel) 16), and that is not so here: `hrel` is {} long", (long_hrel as i64))) }
    if lack == 8 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 35: it needs (= 0 (% (len mk1) 128)), and that is not so here: `mk1` is {} long", (long_mk1 as i64))) }
    if lack == 9 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 36: it needs (= (len mv1) (len mk1)), and that is not so here: `mv1` is {} long, `mk1` is {} long", (long_mv1 as i64), (long_mk1 as i64))) }
    if lack == 10 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 37: it needs (= (len mM1) (len mk1)), and that is not so here: `mM1` is {} long, `mk1` is {} long", (long_mM1 as i64), (long_mk1 as i64))) }
    if lack == 11 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 38: it needs (= (len mk2) (len mk1)), and that is not so here: `mk2` is {} long, `mk1` is {} long", (long_mk2 as i64), (long_mk1 as i64))) }
    if lack == 12 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 39: it needs (= (len mv2) (len mk1)), and that is not so here: `mv2` is {} long, `mk1` is {} long", (long_mv2 as i64), (long_mk1 as i64))) }
    if lack == 13 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 40: it needs (= (len mM2) (len mk1)), and that is not so here: `mM2` is {} long, `mk1` is {} long", (long_mM2 as i64), (long_mk1 as i64))) }
    if lack == 14 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 41: it needs (= (len mmeta) (* (/ (len mk1) 128) 3)), and that is not so here: `mmeta` is {} long, `mk1` is {} long", (long_mmeta as i64), (long_mk1 as i64))) }
    if lack == 15 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 42: it needs (= (len mcs) (len mk1)), and that is not so here: `mcs` is {} long, `mk1` is {} long", (long_mcs as i64), (long_mk1 as i64))) }
    if lack == 16 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 43: it needs (= (len q) 128), and that is not so here: `q` is {} long", (long_q as i64))) }
    if lack == 17 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 44: it needs (= (len umuk) 128), and that is not so here: `umuk` is {} long", (long_umuk as i64))) }
    if lack == 18 { stop(&format!("programs/kv_attn/v2/k2_v2_hadamard_welford.ouro, line 45: it needs (= (len hsign) 128), and that is not so here: `hsign` is {} long", (long_hsign as i64))) }
    if (long_kh as i64) < (long_vh as i64) + 0 { stop(&format!("`kh` is {} long, and its line says at least {}: `n` there is the length of `vh`. One of any length says none: (array kh real)", (long_kh as i64), (long_vh as i64) + 0)) }
    if (long_vh as i64) < (long_kh as i64) + 0 { stop(&format!("`vh` is {} long, and its line says at least {}: `n` there is the length of `kh`. One of any length says none: (array vh real)", (long_vh as i64), (long_kh as i64) + 0)) }
    if (long_hrel as i64) < 16 { stop(&format!("`hrel` is {} long, and its line says at least 16. One of any length says none: (array hrel u32)", (long_hrel as i64))) }
    if (long_mk1 as i64) < (long_mv1 as i64) + 0 { stop(&format!("`mk1` is {} long, and its line says at least {}: `n` there is the length of `mv1`. One of any length says none: (array mk1 real)", (long_mk1 as i64), (long_mv1 as i64) + 0)) }
    if (long_mk1 as i64) < (long_mM1 as i64) + 0 { stop(&format!("`mk1` is {} long, and its line says at least {}: `n` there is the length of `mM1`. One of any length says none: (array mk1 real)", (long_mk1 as i64), (long_mM1 as i64) + 0)) }
    if (long_mk1 as i64) < (long_mk2 as i64) + 0 { stop(&format!("`mk1` is {} long, and its line says at least {}: `n` there is the length of `mk2`. One of any length says none: (array mk1 real)", (long_mk1 as i64), (long_mk2 as i64) + 0)) }
    if (long_mk1 as i64) < (long_mv2 as i64) + 0 { stop(&format!("`mk1` is {} long, and its line says at least {}: `n` there is the length of `mv2`. One of any length says none: (array mk1 real)", (long_mk1 as i64), (long_mv2 as i64) + 0)) }
    if (long_mk1 as i64) < (long_mM2 as i64) + 0 { stop(&format!("`mk1` is {} long, and its line says at least {}: `n` there is the length of `mM2`. One of any length says none: (array mk1 real)", (long_mk1 as i64), (long_mM2 as i64) + 0)) }
    if (long_mk1 as i64) < (long_mcs as i64) + 0 { stop(&format!("`mk1` is {} long, and its line says at least {}: `n` there is the length of `mcs`. One of any length says none: (array mk1 real)", (long_mk1 as i64), (long_mcs as i64) + 0)) }
    if (long_mv1 as i64) < (long_mk1 as i64) + 0 { stop(&format!("`mv1` is {} long, and its line says at least {}: `n` there is the length of `mk1`. One of any length says none: (array mv1 real)", (long_mv1 as i64), (long_mk1 as i64) + 0)) }
    if (long_mM1 as i64) < (long_mk1 as i64) + 0 { stop(&format!("`mM1` is {} long, and its line says at least {}: `n` there is the length of `mk1`. One of any length says none: (array mM1 real)", (long_mM1 as i64), (long_mk1 as i64) + 0)) }
    if (long_mk2 as i64) < (long_mk1 as i64) + 0 { stop(&format!("`mk2` is {} long, and its line says at least {}: `n` there is the length of `mk1`. One of any length says none: (array mk2 real)", (long_mk2 as i64), (long_mk1 as i64) + 0)) }
    if (long_mv2 as i64) < (long_mk1 as i64) + 0 { stop(&format!("`mv2` is {} long, and its line says at least {}: `n` there is the length of `mk1`. One of any length says none: (array mv2 real)", (long_mv2 as i64), (long_mk1 as i64) + 0)) }
    if (long_mM2 as i64) < (long_mk1 as i64) + 0 { stop(&format!("`mM2` is {} long, and its line says at least {}: `n` there is the length of `mk1`. One of any length says none: (array mM2 real)", (long_mM2 as i64), (long_mk1 as i64) + 0)) }
    if (long_mcs as i64) < (long_mk1 as i64) + 0 { stop(&format!("`mcs` is {} long, and its line says at least {}: `n` there is the length of `mk1`. One of any length says none: (array mcs real)", (long_mcs as i64), (long_mk1 as i64) + 0)) }
    if (long_q as i64) < 128 { stop(&format!("`q` is {} long, and its line says at least 128. One of any length says none: (array q real)", (long_q as i64))) }
    if (long_umuk as i64) < 128 { stop(&format!("`umuk` is {} long, and its line says at least 128. One of any length says none: (array umuk real)", (long_umuk as i64))) }
    if (long_hsign as i64) < 128 { stop(&format!("`hsign` is {} long, and its line says at least 128. One of any length says none: (array hsign real)", (long_hsign as i64))) }
    it.run();
    for (name, path) in out {
        match &name[..] {
            "ku5" => write(&path, &it.ku5[..]),
            "vu4" => write(&path, &it.vu4[..]),
            "umeta" => write(&path, &it.umeta[..]),
            "kh" => write(&path, &it.kh[..]),
            "vh" => write(&path, &it.vh[..]),
            "hrel" => write(&path, &it.hrel[..]),
            "mk1" => write(&path, &it.mk1[..]),
            "mv1" => write(&path, &it.mv1[..]),
            "mM1" => write(&path, &it.mM1[..]),
            "mk2" => write(&path, &it.mk2[..]),
            "mv2" => write(&path, &it.mv2[..]),
            "mM2" => write(&path, &it.mM2[..]),
            "mmeta" => write(&path, &it.mmeta[..]),
            "mcs" => write(&path, &it.mcs[..]),
            "ropecs" => write(&path, &it.ropecs[..]),
            "q" => write(&path, &it.q[..]),
            "umuk" => write(&path, &it.umuk[..]),
            "hsign" => write(&path, &it.hsign[..]),
            "out" => write(&path, &it.out[..]),
            "u_logits" => write(&path, &it.u_logits[..]),
            "u_wv" => write(&path, &it.u_wv[..]),
            "h_logits" => write(&path, &it.h_logits[..]),
            "m_logits" => write(&path, &it.m_logits[..]),
            "qt" => write(&path, &it.qt[..]),
            _ => stop(&format!("there is no array and no number `{name}`")),
        }
    }
}

/// Numbers as they stand in a file, the lowest byte first.
trait File: Sized {
    fn read(b: &[u8]) -> Vec<Self>;
    fn write(v: &[Self]) -> Vec<u8>;
}
macro_rules! file {
    ($t:ty, $one:expr) => {
        impl File for $t {
            fn read(b: &[u8]) -> Vec<$t> {
                b.chunks_exact(size_of::<$t>()).map(|c| <$t>::from_le_bytes(c.try_into().unwrap())).collect()
            }
            fn write(v: &[$t]) -> Vec<u8> {
                v.iter().flat_map(|x| $one(*x).to_le_bytes()).collect()
            }
        }
    };
}
impl File for u8 {
    fn read(b: &[u8]) -> Vec<u8> {
        b.to_vec()
    }
    fn write(v: &[u8]) -> Vec<u8> {
        v.to_vec()
    }
}
file!(u32, |x: u32| x);
file!(i64, |x: i64| x);
// What is no number has always the same bytes.
file!(f64, |x: f64| if x.is_nan() { f64::NAN } else { x });

fn read<T: File>(path: &str) -> Vec<T> {
    let b = std::fs::read(path).unwrap_or_else(|e| stop(&format!("cannot read {path}: {e}")));
    if b.len() % size_of::<T>() != 0 {
        stop(&format!("{path}: {} bytes are not numbers of {}", b.len(), size_of::<T>()));
    }
    T::read(&b)
}
fn write<T: File>(path: &str, v: &[T]) {
    std::fs::write(path, T::write(v)).unwrap_or_else(|e| stop(&format!("cannot write {path}: {e}")));
}
fn stop(why: &str) -> ! {
    eprintln!("Error: {why}");
    std::process::exit(1)
}