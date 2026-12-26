//! Sixteen bytes at once, seen as 16 numbers of a byte (x16), as eight of 16 bits (x8), as four of 32 bits (x4) or as two of 64 (x2), the first the lowest.
#![allow(dead_code, unused_unsafe)]
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64 as chip;
use std::mem::transmute;

#[cfg(target_arch = "aarch64")]
type Native = chip::uint8x16_t;
#[cfg(target_arch = "x86_64")]
type Native = std::arch::x86_64::__m128i;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
type Native = [u8; 16];

/// An array made place by place. `std::array::from_fn` is the same, but is not always worked out where it is used.
#[inline(always)]
fn places_of<T: Copy + Default, const N: usize>(f: impl Fn(usize) -> T) -> [T; N] {
    let mut v = [T::default(); N];
    for k in 0..N {
        v[k] = f(k);
    }
    v
}
/// Held as the chip holds them.
#[derive(Clone, Copy)]
pub struct Sixteen(Native);
impl Sixteen {
    #[inline(always)]
    pub fn of(v: [u8; 16]) -> Sixteen {
        Sixteen(unsafe { transmute::<[u8; 16], Native>(v) })
    }
    #[inline(always)]
    fn of_eights(v: [u16; 8]) -> Sixteen {
        Sixteen(unsafe { transmute::<[u16; 8], Native>(v) })
    }
    #[inline(always)]
    fn of_fours(v: [u32; 4]) -> Sixteen {
        Sixteen(unsafe { transmute::<[u32; 4], Native>(v) })
    }
    #[inline(always)]
    fn of_twos(v: [u64; 2]) -> Sixteen {
        Sixteen(unsafe { transmute::<[u64; 2], Native>(v) })
    }
    #[inline(always)]
    pub fn bytes(self) -> [u8; 16] {
        unsafe { transmute::<Native, [u8; 16]>(self.0) }
    }
    #[inline(always)]
    fn eights(self) -> [u16; 8] {
        unsafe { transmute::<Native, [u16; 8]>(self.0) }
    }
    #[inline(always)]
    fn fours(self) -> [u32; 4] {
        unsafe { transmute::<Native, [u32; 4]>(self.0) }
    }
    #[inline(always)]
    fn twos(self) -> [u64; 2] {
        unsafe { transmute::<Native, [u64; 2]>(self.0) }
    }
}
macro_rules! bits {
    ($trait:ident, $name:ident, $sign:tt) => {
        impl std::ops::$trait for Sixteen {
            type Output = Sixteen;
            #[inline(always)]
            fn $name(self, b: Sixteen) -> Sixteen {
                let (a, b) = (self.twos(), b.twos());
                Sixteen::of_twos([a[0] $sign b[0], a[1] $sign b[1]])
            }
        }
    };
}
bits!(BitAnd, bitand, &);
bits!(BitOr, bitor, |);
bits!(BitXor, bitxor, ^);

/// What stands in an array, and how many of them are sixteen bytes.
pub trait Part: Copy {
    const MANY: i64;
    fn wide(self) -> u128;
    fn part(v: u128) -> Self;
}
macro_rules! part {
    ($cell:ty, $plain:ty, $many:expr) => {
        impl Part for $cell {
            const MANY: i64 = $many;
            #[inline(always)]
            fn wide(self) -> u128 {
                self as $plain as u128
            }
            #[inline(always)]
            fn part(v: u128) -> $cell {
                v as $cell
            }
        }
    };
}
part!(u8, u8, 16);
part!(u32, u32, 4);
part!(i64, u64, 2);
/// Sixteen bytes of an array from place `i` on. Those outside count as 0, and are not written.
pub trait Rows {
    fn at_x16(&self, i: i64) -> Sixteen;
    fn put_x16(&mut self, i: i64, v: Sixteen);
    /// The same where the loop asked already that they are inside.
    fn in_x16(&self, i: i64) -> Sixteen;
    fn put_in_x16(&mut self, i: i64, v: Sixteen);
}
impl<T: Part> Rows for [T] {
    #[inline(always)]
    fn at_x16(&self, i: i64) -> Sixteen {
        if i >= 0 && i <= self.len() as i64 - T::MANY { Sixteen(unsafe { self.as_ptr().offset(i as isize).cast::<Native>().read_unaligned() }) } else { some_of_row(self, i) }
    }
    #[inline(always)]
    fn put_x16(&mut self, i: i64, v: Sixteen) {
        if i >= 0 && i <= self.len() as i64 - T::MANY { unsafe { self.as_mut_ptr().offset(i as isize).cast::<Native>().write_unaligned(v.0) } } else { put_some_of_row(self, i, v) }
    }
    #[inline(always)]
    fn in_x16(&self, i: i64) -> Sixteen {
        let p = &self[i as usize..][..T::MANY as usize];
        // `p` holds the sixteen bytes: taking it out of the array asked that.
        Sixteen(unsafe { p.as_ptr().cast::<Native>().read_unaligned() })
    }
    #[inline(always)]
    fn put_in_x16(&mut self, i: i64, v: Sixteen) {
        let p = &mut self[i as usize..][..T::MANY as usize];
        // `p` holds the sixteen bytes: taking it out of the array asked that.
        unsafe { p.as_mut_ptr().cast::<Native>().write_unaligned(v.0) }
    }
}
// For each holder by itself, so that `a.put_x16(i, a.at_x16(j))` is one line.
macro_rules! rows {
    ($array:ty $(, $n:ident)?) => {
        impl<T: Part $(, const $n: usize)?> Rows for $array {
            #[inline(always)]
            fn at_x16(&self, i: i64) -> Sixteen {
                self[..].at_x16(i)
            }
            #[inline(always)]
            fn put_x16(&mut self, i: i64, v: Sixteen) {
                self[..].put_x16(i, v)
            }
            #[inline(always)]
            fn in_x16(&self, i: i64) -> Sixteen {
                self[..].in_x16(i)
            }
            #[inline(always)]
            fn put_in_x16(&mut self, i: i64, v: Sixteen) {
                self[..].put_in_x16(i, v)
            }
        }
    };
}
rows!([T; N], N);
rows!(Vec<T>);
#[cold]
#[inline(never)]
fn some_of_row<T: Part>(a: &[T], i: i64) -> Sixteen {
    let n = a.len() as i64;
    // Partly outside of an array of sixteen bytes or more: the sixteen inside that are nearest, moved to where `i` begins.
    if n >= T::MANY && i > -T::MANY && i < n {
        let at = if i < 0 { 0 } else { n - T::MANY };
        let v = u128::from_le_bytes(a.at_x16(at).bytes());
        let by = (i - at) * (128 / T::MANY);
        return Sixteen::of((if by > 0 { v >> by } else { v << -by }).to_le_bytes());
    }
    let mut v = 0;
    for k in 0..T::MANY {
        v |= a.get(i.wrapping_add(k) as usize).map_or(0, |x| x.wide()) << (128 / T::MANY * k);
    }
    Sixteen::of(v.to_le_bytes())
}
#[cold]
#[inline(never)]
fn put_some_of_row<T: Part>(a: &mut [T], i: i64, v: Sixteen) {
    let v = u128::from_le_bytes(v.bytes());
    for k in 0..T::MANY {
        if let Some(x) = a.get_mut(i.wrapping_add(k) as usize) {
            *x = T::part(v >> (128 / T::MANY * k));
        }
    }
}
#[inline(always)]
fn by_x16(a: Sixteen, b: Sixteen, f: impl Fn(u8, u8) -> u8) -> Sixteen {
    let (a, b) = (a.bytes(), b.bytes());
    Sixteen::of(places_of(|k| f(a[k], b[k])))
}
/// One number in all places.
#[inline(always)]
pub fn all_x16(v: i64) -> Sixteen {
    Sixteen::of([v as u8; 16])
}
/// Place by place.
#[inline(always)]
pub fn add_x16(a: Sixteen, b: Sixteen) -> Sixteen {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return Sixteen(chip::vaddq_u8(a.0, b.0));
    }
    #[cfg(not(target_arch = "aarch64"))]
    by_x16(a, b, u8::wrapping_add)
}
/// Every place moved by so many bits; what comes in is 0.
#[inline(always)]
pub fn shr_x16(a: Sixteen, n: i64) -> Sixteen {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if n == 4 {
            return Sixteen(chip::vshrq_n_u8::<4>(a.0));
        }
        return Sixteen(chip::vshlq_u8(a.0, chip::vdupq_n_s8(-((n & 7) as i8))));
    }
    #[cfg(not(target_arch = "aarch64"))]
    by_x16(a, a, |a, _| a >> (n & 7))
}
#[inline(always)]
fn by_x8(a: Sixteen, b: Sixteen, f: impl Fn(u16, u16) -> u16) -> Sixteen {
    let (a, b) = (a.eights(), b.eights());
    Sixteen::of_eights(places_of(|k| f(a[k], b[k])))
}
/// Place by place.
#[inline(always)]
pub fn add_x8(a: Sixteen, b: Sixteen) -> Sixteen {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return Sixteen(chip::vreinterpretq_u8_u16(chip::vaddq_u16(
            chip::vreinterpretq_u16_u8(a.0),
            chip::vreinterpretq_u16_u8(b.0),
        )));
    }
    #[cfg(not(target_arch = "aarch64"))]
    by_x8(a, b, u16::wrapping_add)
}
/// The products of the lower eight places, 16 bits each.
#[inline(always)]
pub fn mul_low_x16(a: Sixteen, b: Sixteen) -> Sixteen {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return Sixteen(chip::vreinterpretq_u8_u16(chip::vmull_u8(
            chip::vget_low_u8(a.0),
            chip::vget_low_u8(b.0),
        )));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (a, b) = (a.bytes(), b.bytes());
        Sixteen::of_eights(places_of(|k| a[k] as u16 * b[k] as u16))
    }
}
/// The products of the upper eight places, 16 bits each.
#[inline(always)]
pub fn mul_high_x16(a: Sixteen, b: Sixteen) -> Sixteen {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return Sixteen(chip::vreinterpretq_u8_u16(chip::vmull_high_u8(a.0, b.0)));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (a, b) = (a.bytes(), b.bytes());
        Sixteen::of_eights(places_of(|k| a[k + 8] as u16 * b[k + 8] as u16))
    }
}
/// The places 0 2 4 .. of the first and then those of the second.
#[inline(always)]
pub fn even_x8(a: Sixteen, b: Sixteen) -> Sixteen {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return Sixteen(chip::vreinterpretq_u8_u16(chip::vuzp1q_u16(
            chip::vreinterpretq_u16_u8(a.0),
            chip::vreinterpretq_u16_u8(b.0),
        )));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (a, b) = (a.eights(), b.eights());
        Sixteen::of_eights(places_of(|k| if k < 4 { a[2 * k] } else { b[2 * (k - 4)] }))
    }
}
/// The places 1 3 5 .. of the first and then those of the second.
#[inline(always)]
pub fn odd_x8(a: Sixteen, b: Sixteen) -> Sixteen {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return Sixteen(chip::vreinterpretq_u8_u16(chip::vuzp2q_u16(
            chip::vreinterpretq_u16_u8(a.0),
            chip::vreinterpretq_u16_u8(b.0),
        )));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (a, b) = (a.eights(), b.eights());
        Sixteen::of_eights(places_of(|k| if k < 4 { a[2 * k + 1] } else { b[2 * (k - 4) + 1] }))
    }
}
/// The sum of all bytes.
#[inline(always)]
pub fn sum_x16(a: Sixteen) -> i64 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return chip::vaddlvq_u8(a.0) as i64;
    }
    #[cfg(not(target_arch = "aarch64"))]
    a.bytes().iter().map(|&x| i64::from(x)).sum()
}
/// The lower eight bytes as a number.
#[inline(always)]
pub fn low_half(a: Sixteen) -> i64 {
    a.twos()[0] as i64
}
/// The upper eight bytes as a number.
#[inline(always)]
pub fn high_half(a: Sixteen) -> i64 {
    a.twos()[1] as i64
}