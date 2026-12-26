//! Reads and writes the same files as `ouro run`: ARRAY=PATH, and NUMBER=5 for a number.
#![allow(unused)]
use k2_attention::K2V4EachParallel;

fn main() {
    let mut given_ku: Option<Vec<u8>> = None;
    let mut given_vu: Option<Vec<u8>> = None;
    let mut given_umeta: Option<Vec<f64>> = None;
    let mut given_kh: Option<Vec<f64>> = None;
    let mut given_vh: Option<Vec<f64>> = None;
    let mut given_hrel: Option<Vec<u32>> = None;
    let mut given_mk: Option<Vec<f64>> = None;
    let mut given_mv: Option<Vec<f64>> = None;
    let mut given_mvar: Option<Vec<f64>> = None;
    let mut given_mmeta: Option<Vec<f64>> = None;
    let mut given_mcs: Option<Vec<f64>> = None;
    let mut given_ropecs: Option<Vec<f64>> = None;
    let mut given_q: Option<Vec<f64>> = None;
    let mut number_x: f64 = 0.0;
    let mut out: Vec<(String, String)> = Vec::new();
    let mut clock = false;
    for a in std::env::args().skip(1) {
        if a == "--clock" { clock = true; continue; }
        let Some((name, value)) = a.split_once('=') else { stop(&format!("what is `{a}`?")) };
        match name {
            "ku" if given_ku.is_none() => given_ku = Some(read(value)),
            "vu" if given_vu.is_none() => given_vu = Some(read(value)),
            "umeta" if given_umeta.is_none() => given_umeta = Some(read(value)),
            "kh" if given_kh.is_none() => given_kh = Some(read(value)),
            "vh" if given_vh.is_none() => given_vh = Some(read(value)),
            "hrel" if given_hrel.is_none() => given_hrel = Some(read(value)),
            "mk" if given_mk.is_none() => given_mk = Some(read(value)),
            "mv" if given_mv.is_none() => given_mv = Some(read(value)),
            "mvar" if given_mvar.is_none() => given_mvar = Some(read(value)),
            "mmeta" if given_mmeta.is_none() => given_mmeta = Some(read(value)),
            "mcs" if given_mcs.is_none() => given_mcs = Some(read(value)),
            "ropecs" if given_ropecs.is_none() => given_ropecs = Some(read(value)),
            "q" if given_q.is_none() => given_q = Some(read(value)),
            "x" => number_x = value.parse().unwrap_or_else(|_| stop(&format!("x: `{value}` is no number"))),
            _ => out.push((name.to_string(), value.to_string())),
        }
    }
    let given_ku = given_ku.unwrap_or_else(|| stop("nothing is given for `ku`: ku=FILE"));
    let given_vu = given_vu.unwrap_or_else(|| stop("nothing is given for `vu`: vu=FILE"));
    let given_umeta = given_umeta.unwrap_or_else(|| stop("nothing is given for `umeta`: umeta=FILE"));
    let given_kh = given_kh.unwrap_or_else(|| stop("nothing is given for `kh`: kh=FILE"));
    let given_vh = given_vh.unwrap_or_else(|| stop("nothing is given for `vh`: vh=FILE"));
    let given_hrel = given_hrel.unwrap_or_else(|| stop("nothing is given for `hrel`: hrel=FILE"));
    let given_mk = given_mk.unwrap_or_else(|| stop("nothing is given for `mk`: mk=FILE"));
    let given_mv = given_mv.unwrap_or_else(|| stop("nothing is given for `mv`: mv=FILE"));
    let given_mvar = given_mvar.unwrap_or_else(|| stop("nothing is given for `mvar`: mvar=FILE"));
    let given_mmeta = given_mmeta.unwrap_or_else(|| stop("nothing is given for `mmeta`: mmeta=FILE"));
    let given_mcs = given_mcs.unwrap_or_else(|| stop("nothing is given for `mcs`: mcs=FILE"));
    let given_ropecs = given_ropecs.unwrap_or_else(|| stop("nothing is given for `ropecs`: ropecs=FILE"));
    let given_q = given_q.unwrap_or_else(|| stop("nothing is given for `q`: q=FILE"));
    let long_ku = given_ku.len();
    let long_vu = given_vu.len();
    let long_umeta = given_umeta.len();
    let long_kh = given_kh.len();
    let long_vh = given_vh.len();
    let long_hrel = given_hrel.len();
    let long_mk = given_mk.len();
    let long_mv = given_mv.len();
    let long_mvar = given_mvar.len();
    let long_mmeta = given_mmeta.len();
    let long_mcs = given_mcs.len();
    let long_ropecs = given_ropecs.len();
    let long_q = given_q.len();
    if clock {
        let (mut least, mut all) = (f64::INFINITY, 0.0);
        for turn in 0..40 {
            if turn > 2 && all > 0.3 { break; }
            let mut it = K2V4EachParallel::new(given_ku.clone(), given_vu.clone(), given_umeta.clone(), given_kh.clone(), given_vh.clone(), given_hrel.clone(), given_mk.clone(), given_mv.clone(), given_mvar.clone(), given_mmeta.clone(), given_mcs.clone(), given_ropecs.clone(), given_q.clone());
            let t = std::time::Instant::now();
            let _ = std::hint::black_box(it.run());
            std::hint::black_box(&it);
            let s = t.elapsed().as_secs_f64();
            least = least.min(s);
            all += s;
        }
        eprintln!("clock {} ms", least * 1e3);
    }
    let mut it = K2V4EachParallel::new(given_ku, given_vu, given_umeta, given_kh, given_vh, given_hrel, given_mk, given_mv, given_mvar, given_mmeta, given_mcs, given_ropecs, given_q);
    let lack = k2_attention::k2_v4_each_parallel_needs(&it.ku, &it.vu, &it.umeta, &it.kh, &it.vh, &it.hrel, &it.mk, &it.mv, &it.mvar, &it.mmeta, &it.mcs, &it.q) as i64;
    if lack == 1 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 20: it needs (= 0 (% n 48)), and that is not so here: ")) }
    if lack == 2 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 21: it needs (= (len vu) n), and that is not so here: `vu` is {} long", (long_vu as i64))) }
    if lack == 3 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 22: it needs (= (len umeta) (* (/ n 48) 4)), and that is not so here: `umeta` is {} long", (long_umeta as i64))) }
    if lack == 4 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 23: it needs (= 0 (% (len kh) 128)), and that is not so here: `kh` is {} long", (long_kh as i64))) }
    if lack == 5 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 24: it needs (= (len vh) (len kh)), and that is not so here: `vh` is {} long, `kh` is {} long", (long_vh as i64), (long_kh as i64))) }
    if lack == 6 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 25: it needs (= (len hrel) (/ (len kh) 128)), and that is not so here: `hrel` is {} long, `kh` is {} long", (long_hrel as i64), (long_kh as i64))) }
    if lack == 7 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 26: it needs (>= (len hrel) 16), and that is not so here: `hrel` is {} long", (long_hrel as i64))) }
    if lack == 8 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 27: it needs (= 0 (% (len mk) 128)), and that is not so here: `mk` is {} long", (long_mk as i64))) }
    if lack == 9 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 28: it needs (= (len mv) (len mk)), and that is not so here: `mv` is {} long, `mk` is {} long", (long_mv as i64), (long_mk as i64))) }
    if lack == 10 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 29: it needs (= (len mvar) (len mk)), and that is not so here: `mvar` is {} long, `mk` is {} long", (long_mvar as i64), (long_mk as i64))) }
    if lack == 11 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 30: it needs (= (len mmeta) (* (/ (len mk) 128) 3)), and that is not so here: `mmeta` is {} long, `mk` is {} long", (long_mmeta as i64), (long_mk as i64))) }
    if lack == 12 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 31: it needs (= (len mcs) (len mk)), and that is not so here: `mcs` is {} long, `mk` is {} long", (long_mcs as i64), (long_mk as i64))) }
    if lack == 13 { stop(&format!("programs/kv_attn/k2_v4_each_parallel.ouro, line 32: it needs (= (len q) 128), and that is not so here: `q` is {} long", (long_q as i64))) }
    if (long_kh as i64) < (long_vh as i64) + 0 { stop(&format!("`kh` is {} long, and its line says at least {}: `n` there is the length of `vh`. One of any length says none: (array kh real)", (long_kh as i64), (long_vh as i64) + 0)) }
    if (long_vh as i64) < (long_kh as i64) + 0 { stop(&format!("`vh` is {} long, and its line says at least {}: `n` there is the length of `kh`. One of any length says none: (array vh real)", (long_vh as i64), (long_kh as i64) + 0)) }
    if (long_hrel as i64) < 16 { stop(&format!("`hrel` is {} long, and its line says at least 16. One of any length says none: (array hrel u32)", (long_hrel as i64))) }
    if (long_mk as i64) < (long_mv as i64) + 0 { stop(&format!("`mk` is {} long, and its line says at least {}: `n` there is the length of `mv`. One of any length says none: (array mk real)", (long_mk as i64), (long_mv as i64) + 0)) }
    if (long_mk as i64) < (long_mvar as i64) + 0 { stop(&format!("`mk` is {} long, and its line says at least {}: `n` there is the length of `mvar`. One of any length says none: (array mk real)", (long_mk as i64), (long_mvar as i64) + 0)) }
    if (long_mk as i64) < (long_mcs as i64) + 0 { stop(&format!("`mk` is {} long, and its line says at least {}: `n` there is the length of `mcs`. One of any length says none: (array mk real)", (long_mk as i64), (long_mcs as i64) + 0)) }
    if (long_mv as i64) < (long_mk as i64) + 0 { stop(&format!("`mv` is {} long, and its line says at least {}: `n` there is the length of `mk`. One of any length says none: (array mv real)", (long_mv as i64), (long_mk as i64) + 0)) }
    if (long_mvar as i64) < (long_mk as i64) + 0 { stop(&format!("`mvar` is {} long, and its line says at least {}: `n` there is the length of `mk`. One of any length says none: (array mvar real)", (long_mvar as i64), (long_mk as i64) + 0)) }
    if (long_mcs as i64) < (long_mk as i64) + 0 { stop(&format!("`mcs` is {} long, and its line says at least {}: `n` there is the length of `mk`. One of any length says none: (array mcs real)", (long_mcs as i64), (long_mk as i64) + 0)) }
    if (long_q as i64) < 128 { stop(&format!("`q` is {} long, and its line says at least 128. One of any length says none: (array q real)", (long_q as i64))) }
    it.run();
    for (name, path) in out {
        match &name[..] {
            "ku" => write(&path, &it.ku[..]),
            "vu" => write(&path, &it.vu[..]),
            "umeta" => write(&path, &it.umeta[..]),
            "kh" => write(&path, &it.kh[..]),
            "vh" => write(&path, &it.vh[..]),
            "hrel" => write(&path, &it.hrel[..]),
            "mk" => write(&path, &it.mk[..]),
            "mv" => write(&path, &it.mv[..]),
            "mvar" => write(&path, &it.mvar[..]),
            "mmeta" => write(&path, &it.mmeta[..]),
            "mcs" => write(&path, &it.mcs[..]),
            "ropecs" => write(&path, &it.ropecs[..]),
            "q" => write(&path, &it.q[..]),
            "out" => write(&path, &it.out[..]),
            "u_logits" => write(&path, &it.u_logits[..]),
            "u_wv" => write(&path, &it.u_wv[..]),
            "h_logits" => write(&path, &it.h_logits[..]),
            "m_logits" => write(&path, &it.m_logits[..]),
            "c_out" => write(&path, &it.c_out[..]),
            "c_max" => write(&path, &it.c_max[..]),
            "c_z" => write(&path, &it.c_z[..]),
            "c_vxm" => write(&path, &it.c_vxm[..]),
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