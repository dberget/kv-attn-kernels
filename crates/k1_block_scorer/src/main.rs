//! Reads and writes the same files as `ouro run`: ARRAY=PATH, and NUMBER=5 for a number.
#![allow(unused)]
use k1_block_scorer::V5SimdOpt;

fn main() {
    let mut given_packed: Option<Vec<u8>> = None;
    let mut given_scale: Option<Vec<f64>> = None;
    let mut given_xmin: Option<Vec<f64>> = None;
    let mut given_q: Option<Vec<f64>> = None;
    let mut number_x: f64 = 0.0;
    let mut out: Vec<(String, String)> = Vec::new();
    let mut clock = false;
    for a in std::env::args().skip(1) {
        if a == "--clock" { clock = true; continue; }
        let Some((name, value)) = a.split_once('=') else { stop(&format!("what is `{a}`?")) };
        match name {
            "packed" if given_packed.is_none() => given_packed = Some(read(value)),
            "scale" if given_scale.is_none() => given_scale = Some(read(value)),
            "xmin" if given_xmin.is_none() => given_xmin = Some(read(value)),
            "q" if given_q.is_none() => given_q = Some(read(value)),
            "x" => number_x = value.parse().unwrap_or_else(|_| stop(&format!("x: `{value}` is no number"))),
            _ => out.push((name.to_string(), value.to_string())),
        }
    }
    let given_packed = given_packed.unwrap_or_else(|| stop("nothing is given for `packed`: packed=FILE"));
    let given_scale = given_scale.unwrap_or_else(|| stop("nothing is given for `scale`: scale=FILE"));
    let given_xmin = given_xmin.unwrap_or_else(|| stop("nothing is given for `xmin`: xmin=FILE"));
    let given_q = given_q.unwrap_or_else(|| stop("nothing is given for `q`: q=FILE"));
    let long_packed = given_packed.len();
    let long_scale = given_scale.len();
    let long_xmin = given_xmin.len();
    let long_q = given_q.len();
    if clock {
        let (mut least, mut all) = (f64::INFINITY, 0.0);
        for turn in 0..40 {
            if turn > 2 && all > 0.3 { break; }
            let mut it = V5SimdOpt::new(given_packed.clone(), given_scale.clone(), given_xmin.clone(), given_q.clone());
            let t = std::time::Instant::now();
            let _ = std::hint::black_box(it.run());
            std::hint::black_box(&it);
            let s = t.elapsed().as_secs_f64();
            least = least.min(s);
            all += s;
        }
        eprintln!("clock {} ms", least * 1e3);
    }
    let mut it = V5SimdOpt::new(given_packed, given_scale, given_xmin, given_q);
    let lack = k1_block_scorer::v5_simd_opt_needs(&it.packed, &it.scale, &it.xmin, &it.q) as i64;
    if lack == 1 { stop(&format!("programs/kv_attn/v5_simd_opt.ouro, line 12: it needs (= 0 (% n 32)), and that is not so here: ")) }
    if lack == 2 { stop(&format!("programs/kv_attn/v5_simd_opt.ouro, line 13: it needs (= (len scale) (/ n 32)), and that is not so here: `scale` is {} long", (long_scale as i64))) }
    if lack == 3 { stop(&format!("programs/kv_attn/v5_simd_opt.ouro, line 14: it needs (= (len xmin) (/ n 32)), and that is not so here: `xmin` is {} long", (long_xmin as i64))) }
    if lack == 4 { stop(&format!("programs/kv_attn/v5_simd_opt.ouro, line 15: it needs (= (len q) 256), and that is not so here: `q` is {} long", (long_q as i64))) }
    if (long_q as i64) < 256 { stop(&format!("`q` is {} long, and its line says at least 256. One of any length says none: (array q real)", (long_q as i64))) }
    it.run();
    for (name, path) in out {
        match &name[..] {
            "packed" => write(&path, &it.packed[..]),
            "scale" => write(&path, &it.scale[..]),
            "xmin" => write(&path, &it.xmin[..]),
            "q" => write(&path, &it.q[..]),
            "top_s" => write(&path, &it.top_s[..]),
            "out" => write(&path, &it.out[..]),
            "q_lo0" => write(&path, &it.q_lo0[..]),
            "q_hi0" => write(&path, &it.q_hi0[..]),
            "q_lo1" => write(&path, &it.q_lo1[..]),
            "q_hi1" => write(&path, &it.q_hi1[..]),
            "qmin" => write(&path, &it.qmin[..]),
            "qalpha" => write(&path, &it.qalpha[..]),
            "qsum" => write(&path, &it.qsum[..]),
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