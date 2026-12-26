//! What the words of Ouro mean where Rust has none that means the same.
#![allow(dead_code)]

/// What stands in an array, and the number that a program works with.
pub trait Cell: Copy + Default {
    type Number;
    fn up(self) -> Self::Number;
    fn down(v: Self::Number) -> Self;
}
macro_rules! cell {
    ($cell:ty, $number:ty) => {
        impl Cell for $cell {
            type Number = $number;
            #[inline(always)]
            fn up(self) -> $number {
                self as $number
            }
            #[inline(always)]
            fn down(v: $number) -> $cell {
                v as $cell
            }
        }
    };
}
cell!(u8, i64);
cell!(u32, i64);
cell!(i64, i64);
cell!(f64, f64);
/// Outside of an array the nearest element is read, and nothing is written.
pub trait Look {
    type Number;
    fn at(&self, i: i64) -> Self::Number;
    fn put(&mut self, i: i64, v: Self::Number);
    /// Two elements change places.
    fn trade(&mut self, i: i64, j: i64);
}
macro_rules! look {
    ($array:ty $(, $n:ident)?) => {
        impl<T: Cell $(, const $n: usize)?> Look for $array {
            type Number = T::Number;
            #[inline(always)]
            fn at(&self, i: i64) -> T::Number {
                match self.get(i as usize) {
                    Some(x) => x.up(),
                    None => nearest(&self[..], i),
                }
            }
            #[inline(always)]
            fn put(&mut self, i: i64, v: T::Number) {
                if let Some(x) = self.get_mut(i as usize) {
                    *x = T::down(v);
                }
            }
            #[inline(always)]
            fn trade(&mut self, i: i64, j: i64) {
                let n = self.len() as u64;
                if (i as u64) < n && (j as u64) < n {
                    self.swap(i as usize, j as usize);
                }
            }
        }
    };
}
look!([T]);
look!([T; N], N);
look!(Vec<T>);
#[cold]
#[inline(never)]
fn nearest<T: Cell>(a: &[T], i: i64) -> T::Number {
    let last = a.len().saturating_sub(1);
    a.get(if i < 0 { 0 } else { last }).copied().unwrap_or_default().up()
}

/// Eight bytes as one number, the lowest first. Those outside count as 0, and are not written.
pub trait Eight {
    fn at64(&self, i: i64) -> i64;
    fn put64(&mut self, i: i64, v: i64);
}
impl Eight for [u8] {
    #[inline(always)]
    fn at64(&self, i: i64) -> i64 {
        match self.get(i as usize..).and_then(|s| s.first_chunk()) {
            Some(b) => i64::from_le_bytes(*b),
            None => some_of_eight(self, i),
        }
    }
    #[inline(always)]
    fn put64(&mut self, i: i64, v: i64) {
        match self.get_mut(i as usize..).and_then(|s| s.first_chunk_mut()) {
            Some(b) => *b = v.to_le_bytes(),
            None => {
                for (k, b) in v.to_le_bytes().into_iter().enumerate() {
                    self.put(i.saturating_add(k as i64), i64::from(b));
                }
            }
        }
    }
}
// For each holder by itself, so that `a.put64(i, a.at64(j))` is one line.
macro_rules! eight {
    ($array:ty $(, $n:ident)?) => {
        impl$(<const $n: usize>)? Eight for $array {
            #[inline(always)]
            fn at64(&self, i: i64) -> i64 {
                self[..].at64(i)
            }
            #[inline(always)]
            fn put64(&mut self, i: i64, v: i64) {
                self[..].put64(i, v)
            }
        }
    };
}
eight!([u8; N], N);
eight!(Vec<u8>);
#[cold]
#[inline(never)]
fn some_of_eight(a: &[u8], i: i64) -> i64 {
    i64::from_le_bytes(std::array::from_fn(|k| a.get(i.wrapping_add(k as i64) as usize).copied().unwrap_or(0)))
}
/// Not so large that a sum of a few of them goes over the ends of 64 bits: a loop that asks once a turn whether its looks lie inside counts on it.
#[inline(always)]
pub fn not_huge(v: i64) -> bool {
    v > -(1 << 48) && v < 1 << 48
}
/// Makes an array `n` long, with zeros behind what was there.
pub fn lengthen<T: Cell>(a: &mut Vec<T>, n: i64) {
    a.resize(n.max(0) as usize, T::default());
}
/// The program says that only `n` elements count; -1: it said nothing of it.
pub fn shorten<T>(a: &mut Vec<T>, n: i64) {
    assert!(n >= -1 && n <= a.len() as i64, "it says that {n} elements count, and {} are there", a.len());
    if n >= 0 {
        a.truncate(n as usize);
    }
}
/// Copies `n` elements. If not all of them are inside of both arrays, none.
#[inline]
pub fn copy<T: Copy>(out: &mut [T], from: &[T], to: i64, at: i64, n: i64) {
    if n > 0 && to >= 0 && at >= 0 && n <= out.len() as i64 - to && n <= from.len() as i64 - at {
        out[to as usize..(to + n) as usize].copy_from_slice(&from[at as usize..(at + n) as usize]);
    }
}
/// The same in one array; the two places may overlap.
#[inline]
pub fn shift<T: Copy>(a: &mut [T], to: i64, at: i64, n: i64) {
    let long = a.len() as i64;
    if n > 0 && to >= 0 && at >= 0 && n <= long - to && n <= long - at {
        a.copy_within(at as usize..(at + n) as usize, to as usize);
    }
}
/// Rows of `wide` numbers with a count each: those that are equal become one, in the order in which each came first, and their counts are added
/// up, to 2^62 at most. It gives how many are left. A row whose count is 0 or less is as if it were not there; what stands behind those that
/// are left stays as it was. If not all `n` rows are there, nothing happens and it gives 0.
pub fn merge(keys: &mut [i64], counts: &mut [i64], wide: i64, n: i64) -> i64 {
    merge_rows(keys, counts, None, wide, n)
}
/// The same, and `went` says of each row which one it became: -1 of one that was left out.
pub fn merge_to(keys: &mut [i64], counts: &mut [i64], went: &mut [i64], wide: i64, n: i64) -> i64 {
    merge_rows(keys, counts, Some(went), wide, n)
}
fn merge_rows(keys: &mut [i64], counts: &mut [i64], mut went: Option<&mut [i64]>, wide: i64, n: i64) -> i64 {
    const MOST: i64 = 1 << 62;
    let told = went.as_ref().map_or(i64::MAX, |w| w.len() as i64);
    if n <= 0 || n >= 1 << 31 || wide <= 0 || wide > keys.len() as i64 / n || n > told.min(counts.len() as i64) {
        return 0;
    }
    let (w, rows) = (wide as usize, n as usize);
    // For each place: a row that stays, plus 1. At most half of it is used.
    let size = 4usize << rows.ilog2();
    let mut table = vec![0u32; size];
    let mut many = 0;
    for r in 0..rows {
        let c = counts[r].min(MOST);
        if c <= 0 {
            if let Some(went) = &mut went {
                went[r] = -1;
            }
            continue;
        }
        let row = r * w..r * w + w;
        let mut at = keys[row.clone()].iter().fold(0u64, |h, &x| {
            let h = (h ^ x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h ^ h >> 32
        }) as usize & (size - 1);
        while table[at] != 0 && keys[(table[at] as usize - 1) * w..table[at] as usize * w] != keys[row.clone()] {
            at = (at + 1) & (size - 1);
        }
        if table[at] == 0 {
            // It goes to a place that was read before.
            keys.copy_within(row, many * w);
            counts[many] = c;
            many += 1;
            table[at] = many as u32;
        } else {
            let m = table[at] as usize - 1;
            counts[m] = counts[m].saturating_add(c).min(MOST);
        }
        if let Some(went) = &mut went {
            went[r] = table[at] as i64 - 1;
        }
    }
    many as i64
}
/// Which piece of `n` elements is meant by a beginning and a length: what is outside falls away.
fn ends(cut: (i64, i64), n: usize) -> std::ops::Range<usize> {
    let from = cut.0.clamp(0, n as i64);
    from as usize..(from + cut.1.clamp(0, n as i64 - from)) as usize
}
pub fn piece<T>(a: &[T], cut: (i64, i64)) -> &[T] {
    &a[ends(cut, a.len())]
}
pub fn piece_mut<T>(a: &mut [T], cut: (i64, i64)) -> &mut [T] {
    let r = ends(cut, a.len());
    &mut a[r]
}

/// `/` so that what is left is never below 0; by 0 it gives 0.
#[inline(always)]
pub fn quotient(a: i64, b: i64) -> i64 {
    if b == 0 { 0 } else { a.wrapping_div_euclid(b) }
}
/// What is left, never below 0; by 0 it gives 0.
#[inline(always)]
pub fn remainder(a: i64, b: i64) -> i64 {
    if b == 0 { 0 } else { a.wrapping_rem_euclid(b) }
}
/// `/u` and `%u`: both read without a sign; by 0 they give 0.
#[inline(always)]
pub fn quotient_u(a: i64, b: i64) -> i64 {
    if b == 0 { 0 } else { (a as u64 / b as u64) as i64 }
}
#[inline(always)]
pub fn remainder_u(a: i64, b: i64) -> i64 {
    if b == 0 { 0 } else { (a as u64 % b as u64) as i64 }
}
/// The upper half of the product of two numbers without a sign.
#[inline(always)]
pub fn high(a: i64, b: i64) -> i64 {
    ((a as u64 as u128 * b as u64 as u128) >> 64) as i64
}

/// A decimal rounded down to a whole number.
#[inline(always)]
pub fn whole(x: f64) -> i64 {
    x.floor() as i64
}
/// A decimal as a place in an array: what is no number stands before the first one.
#[inline(always)]
pub fn place(x: f64) -> i64 {
    if x.is_nan() { i64::MIN } else { x.floor() as i64 }
}
/// A whole number as a decimal.
#[inline(always)]
pub fn real(x: i64) -> f64 {
    x as f64
}
/// The numbers of a loop `for i FROM TO by BY`: as long as they are below `to`.
pub struct Steps {
    at: i64,
    to: i64,
    by: i64,
    left: i64,
}
#[inline(always)]
pub fn steps(from: i64, to: i64, by: i64) -> Steps {
    if by > 0 && to.checked_add(by).is_some() && to.checked_sub(from).is_some() {
        Steps { at: from, to, by, left: 0 }
    } else {
        // Here the turns are counted, as Ouro does.
        Steps { at: from, to: i64::MIN, by, left: quotient(to - from + (by - 1), by) }
    }
}
impl Iterator for Steps {
    type Item = i64;
    #[inline(always)]
    fn next(&mut self) -> Option<i64> {
        let i = self.at;
        if i >= self.to {
            if self.left <= 0 {
                return None;
            }
            self.left -= 1;
        }
        self.at = i + self.by;
        Some(i)
    }
}

#[inline(always)]
pub fn least(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}
#[inline(always)]
pub fn most(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}
pub fn log(x: f64) -> f64 {
    x.abs().ln()
}
pub fn root(x: f64) -> f64 {
    x.abs().sqrt()
}
pub fn square(x: f64) -> f64 {
    x * x
}
pub fn exp(x: f64) -> f64 {
    x.exp()
}

/// An array of zeros whose length is known.
pub fn zeros<T: Cell, const N: usize>() -> Box<[T; N]> {
    vec![T::default(); N].into_boxed_slice().try_into().ok().expect("it is so long")
}