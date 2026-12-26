//! Reads and writes the same files as `ouro run`: ARRAY=PATH, and NUMBER=5 for a number.
#![allow(unused)]
use k1_v2_1bit_lru::K1V2Opt;

fn main() {
    let mut given_sign_u: Option<Vec<i64>> = None;
    let mut given_q_sign: Option<Vec<i64>> = None;
    let mut given_lru_bits: Option<Vec<i64>> = None;
    let mut given_lambda: Option<Vec<f64>> = None;
    let mut number_x: f64 = 0.0;
    let mut out: Vec<(String, String)> = Vec::new();
    let mut clock = false;
    for a in std::env::args().skip(1) {
        if a == "--clock" { clock = true; continue; }
        let Some((name, value)) = a.split_once('=') else { stop(&format!("what is `{a}`?")) };
        match name {
            "sign_u" if given_sign_u.is_none() => given_sign_u = Some(read(value)),
            "q_sign" if given_q_sign.is_none() => given_q_sign = Some(read(value)),
            "lru_bits" if given_lru_bits.is_none() => given_lru_bits = Some(read(value)),
            "lambda" if given_lambda.is_none() => given_lambda = Some(read(value)),
            "x" => number_x = value.parse().unwrap_or_else(|_| stop(&format!("x: `{value}` is no number"))),
            _ => out.push((name.to_string(), value.to_string())),
        }
    }
    let given_sign_u = given_sign_u.unwrap_or_else(|| stop("nothing is given for `sign_u`: sign_u=FILE"));
    let given_q_sign = given_q_sign.unwrap_or_else(|| stop("nothing is given for `q_sign`: q_sign=FILE"));
    let given_lru_bits = given_lru_bits.unwrap_or_else(|| stop("nothing is given for `lru_bits`: lru_bits=FILE"));
    let given_lambda = given_lambda.unwrap_or_else(|| stop("nothing is given for `lambda`: lambda=FILE"));
    let long_sign_u = given_sign_u.len();
    let long_q_sign = given_q_sign.len();
    let long_lru_bits = given_lru_bits.len();
    let long_lambda = given_lambda.len();
    if clock {
        let (mut least, mut all) = (f64::INFINITY, 0.0);
        for turn in 0..40 {
            if turn > 2 && all > 0.3 { break; }
            let mut it = K1V2Opt::new(given_sign_u.clone(), given_q_sign.clone(), given_lru_bits.clone(), given_lambda.clone());
            let t = std::time::Instant::now();
            let _ = std::hint::black_box(it.run());
            std::hint::black_box(&it);
            let s = t.elapsed().as_secs_f64();
            least = least.min(s);
            all += s;
        }
        eprintln!("clock {} ms", least * 1e3);
    }
    let mut it = K1V2Opt::new(given_sign_u, given_q_sign, given_lru_bits, given_lambda);
    let lack = k1_v2_1bit_lru::k1_v2_opt_needs(&it.sign_u, &it.q_sign, &it.lru_bits, &it.lambda) as i64;
    if lack == 1 { stop(&format!("programs/kv_attn/v2/k1_v2_opt.ouro, line 11: it needs (= 0 (% n 2)), and that is not so here: ")) }
    if lack == 2 { stop(&format!("programs/kv_attn/v2/k1_v2_opt.ouro, line 12: it needs (= (len q_sign) 8), and that is not so here: `q_sign` is {} long", (long_q_sign as i64))) }
    if lack == 3 { stop(&format!("programs/kv_attn/v2/k1_v2_opt.ouro, line 13: it needs (= (len lru_bits) (/ (+ (/ n 2) 63) 64)), and that is not so here: `lru_bits` is {} long", (long_lru_bits as i64))) }
    if lack == 4 { stop(&format!("programs/kv_attn/v2/k1_v2_opt.ouro, line 14: it needs (= (len lambda) 1), and that is not so here: `lambda` is {} long", (long_lambda as i64))) }
    if (long_q_sign as i64) < 8 { stop(&format!("`q_sign` is {} long, and its line says at least 8. One of any length says none: (array q_sign whole)", (long_q_sign as i64))) }
    if (long_lambda as i64) < 1 { stop(&format!("`lambda` is {} long, and its line says at least 1. One of any length says none: (array lambda real)", (long_lambda as i64))) }
    it.run();
    for (name, path) in out {
        match &name[..] {
            "sign_u" => write(&path, &it.sign_u[..]),
            "q_sign" => write(&path, &it.q_sign[..]),
            "lru_bits" => write(&path, &it.lru_bits[..]),
            "lambda" => write(&path, &it.lambda[..]),
            "top_s" => write(&path, &it.top_s[..]),
            "out" => write(&path, &it.out[..]),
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