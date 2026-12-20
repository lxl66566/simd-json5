//! Number parsing for the `[+-]?(Infinity|NaN|Hex|Decimal)`.
//!
//! Decimal forms follow ECMAScript 5.1: `5.`, `.5`, `1.e3`, `+1` and `007`
//! are valid; `.e3`, `1e` and `0x` are not. Integers that fit u64 (positive)
//! or i64 (negative) stay integer variants; anything else becomes an exactly
//! converted f64. Decimal spellings with a `u64` mantissa and an exponent in
//! [-22, 22] take an exact fast path (a single f64 scale, with the rounding
//! interval verified when the mantissa exceeds 2^53); every other float is
//! delegated to `fast_float2`.
//!
//! Hex integers wider than u128 (33 or more hex digits) accumulate in f64
//! step by step (`f * 16.0 + digit`); the stepwise rounding may differ from
//! a correctly rounded conversion by 1 ULP. Inputs that large are out of
//! scope.
//!
//! The serde i128/u128 and f32 visitors get dedicated entries:
//! [`parse_num_wide`] keeps 128-bit integer literals exact (rejecting those
//! past the 128-bit range) and [`parse_num_f32`] evaluates floats at f32
//! precision in a single rounding. The DOM and `deserialize_any` paths use
//! [`parse_num`]/[`Num`] unchanged.

use core::cmp::Ordering;

use crate::{
    Error, Result,
    parser::stage1::{CLASSES, class, decode_seq, is_unicode_whitespace},
    value::Value,
};

/// Numeric value of a hex digit, 0..=15 (shared with `\xHH` / `\uHHHH`
/// escapes).
#[must_use]
pub(crate) fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// A parsed number split by variant, for callers that dispatch on the
/// integer/float kind without building a DOM [`Value`] (the serde fast path).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Num {
    I64(i64),
    U64(u64),
    F64(f64),
}

/// A parsed number for the serde i128/u128 visitors: the [`Num`] variants
/// widened to 128 bits, with integer literals held exactly however long they
/// are (within the 128-bit range).
#[cfg_attr(not(feature = "serde"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Num128 {
    I128(i128),
    U128(u128),
    F64(f64),
}

/// A parsed number for the serde f32 visitor: the integer hints of [`Num`]
/// with float values evaluated directly at f32 precision.
#[cfg_attr(not(feature = "serde"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum NumF32 {
    I64(i64),
    U64(u64),
    F32(f32),
}

/// First bytes a number token may start with: exactly the byte set
/// `stage2::token_value` routes to [`parse_num`]. No bare identifier (`null`,
/// `true`, keywords) can begin with one, so the serde fast path uses this to
/// pick [`parse_num`] without the generic token classification.
#[cfg_attr(not(feature = "serde"), allow(dead_code))]
#[must_use]
pub(crate) fn is_num_start(b: u8) -> bool {
    b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.')
}

/// Parse a bare number token. `token` is the full maximal token run reported
/// by stage 1; `offset` is its first byte position in the input, used for
/// errors.
pub(crate) fn parse_num(token: &[u8], offset: usize) -> Result<Num> {
    let (num, used) = parse_num_prefix(token, offset)?;
    if used != token.len() {
        return Err(invalid_number(offset));
    }
    Ok(num)
}

/// DOM entry for the token starting at `offset` in `bytes`: parses the
/// number prefix and stops at the token boundary, so callers skip a separate
/// token-end scan.
pub(crate) fn parse_at(bytes: &[u8], offset: usize) -> Result<Value<'static>> {
    Ok(value_from_num(
        parse_num_prefix(&bytes[offset..], offset)?.0,
    ))
}

/// Parse a number from the start of `s` (a token slice or the remaining
/// document), returning the value and the number's byte length. A following
/// token byte makes the number invalid; a separator or the end of `s` ends
/// it.
fn parse_num_prefix(s: &[u8], offset: usize) -> Result<(Num, usize)> {
    let (neg, sign_len, rest) = match s.first() {
        Some(&b'+') => (false, 1, &s[1..]),
        Some(&b'-') => (true, 1, &s[1..]),
        _ => (false, 0, s),
    };
    // Digits 1-9 can only start a decimal literal; skipping the keyword
    // and hex tests for them keeps the common numeric path to one range
    // check.
    let first = rest.first();
    if !matches!(first, Some(&(b'1'..=b'9'))) {
        match first {
            Some(&b'I') if rest.starts_with(b"Infinity") && !token_continues(rest, 8) => {
                let n = Num::F64(if neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                });
                return Ok((n, sign_len + 8));
            },
            Some(&b'N') if rest.starts_with(b"NaN") && !token_continues(rest, 3) => {
                return Ok((Num::F64(f64::NAN), sign_len + 3));
            },
            Some(&b'0') if matches!(rest.get(1), Some(&(b'x' | b'X'))) => {
                let (num, used) = parse_hex(rest, 2, neg, offset)?;
                return Ok((num, sign_len + used));
            },
            _ => {},
        }
    }
    let (num, used) = parse_decimal(rest, neg, offset)?;
    Ok((num, sign_len + used))
}

/// Whether the byte at `at` continues a bare token, matching the stop rule
/// of [`super::stage1::token_end`].
fn token_continues(bytes: &[u8], at: usize) -> bool {
    let Some(&b) = bytes.get(at) else {
        return false;
    };
    if b < 0x80 {
        CLASSES[b as usize] & class::TOKEN != 0
    } else {
        match decode_seq(bytes, at) {
            Some((cp, _)) => !is_unicode_whitespace(cp),
            None => false,
        }
    }
}

fn value_from_num(num: Num) -> Value<'static> {
    match num {
        Num::I64(i) => Value::I64(i),
        Num::U64(u) => Value::U64(u),
        Num::F64(f) => Value::F64(f),
    }
}

/// 2^127, the i128 negation boundary (the 128-bit counterpart of parse_hex's
/// and parse_decimal's 2^63 boundaries).
const TWO_POW_127: u128 = 1 << 127;

/// Exact u128 accumulation of digit bytes in `base`, `None` on overflow past
/// u128. Each byte is mapped through `val`; a `None` there aborts too, so
/// callers pair the fold with their digit classifier.
fn accumulate(digits: &[u8], base: u128, val: impl Fn(u8) -> Option<u128>) -> Option<u128> {
    digits.iter().try_fold(0_u128, |acc, &d| {
        acc.checked_mul(base)?.checked_add(val(d)?)
    })
}

/// Sign tail of the wide integer parses. `acc == 2^127` wraps to i128::MIN,
/// whose negation is itself (the same convention as the 64-bit paths); a
/// negative magnitude past 2^127 leaves the 128-bit range and is invalid.
#[allow(clippy::cast_possible_wrap)] // acc <= 2^127, so `as i128` only "wraps" 2^127 to i128::MIN
fn wide_signed(acc: u128, neg: bool, offset: usize) -> Result<Num128> {
    if !neg {
        return Ok(Num128::U128(acc));
    }
    if acc > TWO_POW_127 {
        return Err(invalid_number(offset));
    }
    Ok(Num128::I128((acc as i128).wrapping_neg()))
}

/// Parse a bare number token for the serde i128/u128 visitors, exact across
/// the whole 128-bit range. A maximal token of plain decimal digits (or a
/// `0x` run of hex digits) is a valid integer literal by construction, so it
/// accumulates directly at u128 width instead of overflowing [`Num`]'s u64
/// accumulator into f64; literals past u128::MAX / i128::MIN are
/// [`Error::InvalidNumber`]. Everything else — floats, keywords, malformed
/// tokens — keeps [`parse_num`]'s grammar and F64 value, which the integer
/// visitors reject as a type error.
#[cfg_attr(not(feature = "serde"), allow(dead_code))]
pub(crate) fn parse_num_wide(token: &[u8], offset: usize) -> Result<Num128> {
    let (neg, rest) = match token.first() {
        Some(&b'+') => (false, &token[1..]),
        Some(&b'-') => (true, &token[1..]),
        _ => (false, token),
    };
    if let Some(&first) = rest.first()
        && first.is_ascii_digit()
        && rest[1..].iter().all(u8::is_ascii_digit)
    {
        let acc = accumulate(rest, 10, |d| Some(u128::from(d - b'0')))
            .ok_or_else(|| invalid_number(offset))?;
        return wide_signed(acc, neg, offset);
    }
    if matches!(rest.first(), Some(&b'0') if matches!(rest.get(1), Some(&(b'x' | b'X')))) {
        let digits = &rest[2..];
        if !digits.is_empty() && digits.iter().all(|d| hex_val(*d).is_some()) {
            let acc = accumulate(digits, 16, |d| hex_val(d).map(u128::from))
                .ok_or_else(|| invalid_number(offset))?;
            return wide_signed(acc, neg, offset);
        }
    }
    Ok(match parse_num(token, offset)? {
        Num::I64(i) => Num128::I128(i128::from(i)),
        Num::U64(u) => Num128::U128(u128::from(u)),
        Num::F64(f) => Num128::F64(f),
    })
}

/// Parse a bare number token for the serde f32 visitor. Integer hints match
/// [`parse_num`]; float spellings are evaluated directly at f32 precision —
/// one decimal rounding, instead of the decimal→f64→f32 double rounding the
/// f64 delegation performs (they differ by 1 ULP on f32 tie boundaries).
#[cfg_attr(not(feature = "serde"), allow(dead_code))]
pub(crate) fn parse_num_f32(token: &[u8], offset: usize) -> Result<NumF32> {
    Ok(match parse_num(token, offset)? {
        Num::I64(i) => NumF32::I64(i),
        Num::U64(u) => NumF32::U64(u),
        Num::F64(f) => NumF32::F32(f32_value(token, f)),
    })
}

/// Direct f32 evaluation of a grammar-validated token whose [`parse_num`]
/// value is `f64_value`. fast_float2 accepts every decimal spelling of the
/// grammar (elided forms, signs, the `Infinity`/`NaN` keywords — pinned by
/// the `f32_fast_float_accepts_every_decimal_spelling` and
/// `f32_entry_matches_std_rounding` tests); only hex literals overflow into
/// `Num::F64`, and those narrow their f64 value — hex has no decimal
/// spelling to re-round.
#[allow(
    clippy::cast_precision_loss, // f64 -> f32 narrowing is the intent for hex overflow
    clippy::cast_possible_truncation
)]
fn f32_value(token: &[u8], f64_value: f64) -> f32 {
    fast_float2::parse::<f32, _>(token).unwrap_or(f64_value as f32)
}

/// DOM entry: the grammar in [`parse_num`] mapped onto [`Value`] variants.
pub(crate) fn parse(token: &[u8], offset: usize) -> Result<Value<'static>> {
    Ok(value_from_num(parse_num(token, offset)?))
}

/// `Error::InvalidNumber` constructor. Cold: keeps the error paths out of
/// the hot digit loops' instruction stream.
#[cold]
fn invalid_number(offset: usize) -> Error {
    Error::InvalidNumber { offset }
}

/// Hexadecimal integer: `s[..start]` is the `0x` prefix and `s[start..]`
/// continues with the hex digits. Returns the value and the byte length of
/// the literal.
#[allow(
    clippy::cast_precision_loss, // u128 -> f64 widening is the documented overflow path
    clippy::cast_possible_truncation, // in-range by the adjacent bound checks
    clippy::cast_possible_wrap // acc <= 2^63, so `as i64` only "wraps" 2^63 to i64::MIN
)]
fn parse_hex(s: &[u8], start: usize, neg: bool, offset: usize) -> Result<(Num, usize)> {
    const TWO_POW_63: u128 = 1 << 63;
    const U64_MAX: u128 = u64::MAX as u128;
    let mut i = start;
    let mut acc: u128 = 0;
    // Past u128 range the value keeps accumulating in f64; beyond 2^128 the
    // stepwise rounding may differ from a correctly rounded conversion by an
    // ULP. Inputs with more than 32 hex digits are out of scope.
    let mut wide: Option<f64> = None;
    while let Some(&d) = s.get(i) {
        let Some(v) = hex_val(d) else {
            break;
        };
        if let Some(a) = acc
            .checked_mul(16)
            .and_then(|a| a.checked_add(u128::from(v)))
        {
            acc = a;
        } else {
            let f = wide.get_or_insert(acc as f64);
            *f = *f * 16.0 + f64::from(v);
        }
        i += 1;
    }
    // No digits at all, or a non-hex token byte after the digit run, is an
    // invalid literal; a separator ends it.
    if i == start || token_continues(s, i) {
        return Err(invalid_number(offset));
    }
    let num = if let Some(f) = wide {
        Num::F64(if neg {
            -f
        } else {
            f
        })
    } else if neg {
        if acc <= TWO_POW_63 {
            // acc == 2^63 wraps to i64::MIN, whose negation is itself.
            Num::I64((acc as i64).wrapping_neg())
        } else {
            Num::F64(-(acc as f64))
        }
    } else if acc <= U64_MAX {
        Num::U64(acc as u64)
    } else {
        Num::F64(acc as f64)
    };
    Ok((num, i))
}

/// 10^n for the SWAR digit batches, indexed by the batch digit count 1..=8.
static POW10: [u64; 9] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
];

/// Value and length of the leading ASCII-digit run in an 8-byte word, SWAR
/// style (no per-byte branch). A count of 0 means the first byte is not a
/// digit. Borrow and carry inside the two wrapping word ops can only corrupt
/// bytes at or above the first non-digit byte, which the run never reaches,
/// so the flagged positions are exact. The word is read little-endian over
/// the input slice (see `parse_decimal`), so `from_le_bytes` semantics hold
/// on every target.
#[inline]
#[allow(clippy::cast_possible_truncation)] // byte extractions and the 8-digit result are bounded
fn leading_digits(word: u64) -> (u64, usize) {
    let non_digit = (word.wrapping_add(0x4646_4646_4646_4646)
        | word.wrapping_sub(0x3030_3030_3030_3030))
        & 0x8080_8080_8080_8080;
    if non_digit == 0 {
        return (u64::from(parse_eight_digits(word)), 8);
    }
    let n = (non_digit.trailing_zeros() / 8) as usize;
    if n == 0 {
        return (0, 0);
    }
    let digits = word.wrapping_sub(0x3030_3030_3030_3030);
    // Short partial runs are cheaper to extract bytewise than through the
    // left-justified SWAR chain; the lengths 1..=3 dominate the integer
    // parts of coordinate and index-like numbers.
    if n <= 3 {
        let d0 = u64::from(digits as u8);
        if n == 1 {
            return (d0, 1);
        }
        let d1 = u64::from((digits >> 8) as u8);
        if n == 2 {
            return (d0 * 10 + d1, 2);
        }
        let d2 = u64::from((digits >> 16) as u8);
        return (d0 * 100 + d1 * 10 + d2, 3);
    }
    // Mask off the bytes past the run, left-justify the digits and combine
    // them with the same shift-and-add chain as `parse_eight_digits`.
    let mut d = digits;
    d &= (1_u64 << (n * 8)) - 1;
    d <<= (8 - n) * 8;
    d = (d.wrapping_mul(10).wrapping_add(d >> 8)) & 0x00ff_00ff_00ff_00ff;
    d = (d.wrapping_mul(100).wrapping_add(d >> 16)) & 0x0000_ffff_0000_ffff;
    d = d.wrapping_mul(10_000).wrapping_add(d >> 32);
    // In range by construction: the chain ends with the 1..=8 digit value in
    // the low 32 bits (at most 99,999,999).
    (u64::from(d as u32), n)
}

/// Value of exactly 8 ASCII digits in one u64 word, shift-and-add SWAR
/// (the simdjson `parse_eight_digits_unrolled` chain).
#[inline]
#[allow(clippy::cast_possible_truncation)] // eight digits are at most 99,999,999
fn parse_eight_digits(word: u64) -> u32 {
    let mut val = word.wrapping_sub(0x3030_3030_3030_3030);
    val = (val.wrapping_mul(10).wrapping_add(val >> 8)) & 0x00ff_00ff_00ff_00ff;
    val = (val.wrapping_mul(100).wrapping_add(val >> 16)) & 0x0000_ffff_0000_ffff;
    val.wrapping_mul(10_000).wrapping_add(val >> 32) as u32
}

/// Unsigned decimal per ECMAScript 5.1, sign already stripped. One
/// validating pass that also accumulates the significant digits; the frac/exp
/// layout is read off the stop positions afterwards. Returns the value and
/// the byte length of the literal.
fn parse_decimal(s: &[u8], neg: bool, offset: usize) -> Result<(Num, usize)> {
    // Integer part: consume and accumulate in one pass. SWAR batches of
    // eight digits while at least eight bytes remain, a byte-wise tail for
    // the final stretch. A partial batch (count < 8) hit a non-digit byte,
    // so the integer part ends there; on overflow keep consuming
    // (validation continues) and fall back to lib_parse below.
    let mut i = 0;
    let mut acc: u64 = 0;
    let mut overflow = false;
    // The first batch starts from zero, so it never needs the overflow check;
    // a partial batch already ends the integer part.
    if s.len() >= 8 {
        let word = u64::from_le_bytes(s[..8].try_into().unwrap());
        let (v, count) = leading_digits(word);
        acc = v;
        i = count;
        if count == 8 {
            loop {
                if s.len() - i >= 8 {
                    let word = u64::from_le_bytes(s[i..i + 8].try_into().unwrap());
                    let (v, count) = leading_digits(word);
                    if count == 0 {
                        break;
                    }
                    if !overflow {
                        match acc.checked_mul(POW10[count]).and_then(|a| a.checked_add(v)) {
                            Some(a) => acc = a,
                            None => overflow = true,
                        }
                    }
                    i += count;
                    if count < 8 {
                        break;
                    }
                } else if i < s.len() && s[i].is_ascii_digit() {
                    if !overflow {
                        let v = u64::from(s[i] - b'0');
                        if let Some(a) = acc.checked_mul(10).and_then(|a| a.checked_add(v)) {
                            acc = a;
                        } else {
                            overflow = true;
                        }
                    }
                    i += 1;
                } else {
                    break;
                }
            }
        }
    } else {
        while i < s.len() && s[i].is_ascii_digit() {
            acc = acc * 10 + u64::from(s[i] - b'0');
            i += 1;
        }
    }
    let int_digits = i;
    let mut frac_digits = 0;
    let mut had_dot = false;
    if s.get(i) == Some(&b'.') {
        had_dot = true;
        i += 1;
        let from = i;
        // Append the fraction digits to the significant in one pass: the
        // value is `acc * 10^frac_digits + frac_digits`, so the combined
        // significant is the concatenated digit run. A mantissa of at most
        // 19 digit positions stays below 10^19 < u64::MAX, so inside that
        // budget the batch multiply-add needs no overflow check; past the
        // budget the digits are only counted and `overflow` sends the value
        // to the slow path.
        // Overflow starts at the 20th integer digit, so `int_digits <= 19`
        // already implies `!overflow`.
        let mut budget: isize = if int_digits <= 19 {
            (19 - int_digits).cast_signed()
        } else {
            -1
        };
        let mut hit_non_digit = false;
        if s.len() >= 8 {
            let limit = s.len() - 8;
            while i <= limit {
                // SAFETY: `i <= limit = s.len() - 8`, so 8 bytes are readable.
                let word = unsafe { s.as_ptr().add(i).cast::<u64>().read_unaligned() };
                let (v, count) = leading_digits(u64::from_le(word));
                if count == 0 {
                    hit_non_digit = true;
                    break;
                }
                if count.cast_signed() <= budget {
                    acc = acc * POW10[count] + v;
                    budget -= count.cast_signed();
                } else {
                    budget = -1;
                }
                i += count;
                if count < 8 {
                    hit_non_digit = true;
                    break;
                }
            }
        }
        if !hit_non_digit {
            // Fewer than eight bytes remain. When the token is long enough,
            // read the trailing eight-byte window and shift the bytes from
            // `i` down to lane 0; an all-digit run there yields the value
            // and length in one SWAR step instead of a per-byte count and
            // accumulate. A non-digit in the remainder falls through to the
            // byte-wise tail.
            let remaining = s.len() - i;
            if remaining > 0 && s.len() >= 8 && remaining.cast_signed() <= budget {
                let window = u64::from_le_bytes(s[s.len() - 8..].try_into().unwrap());
                let (v, count) = leading_digits(window >> ((8 - remaining) * 8));
                if count == remaining {
                    acc = acc * POW10[remaining] + v;
                    budget -= remaining.cast_signed();
                    i = s.len();
                }
            }
            if i < s.len() {
                let start = i;
                while i < s.len() && s[i].is_ascii_digit() {
                    i += 1;
                }
                let count = i - start;
                if count.cast_signed() <= budget {
                    for &b in &s[start..i] {
                        acc = acc * 10 + u64::from(b - b'0');
                    }
                } else {
                    budget = -1;
                }
            }
        }
        if budget < 0 {
            overflow = true;
        }
        frac_digits = i - from;
        // `5.` and `.5` are valid; a lone `.` (or `.e3`) is not.
        if int_digits + frac_digits == 0 {
            return Err(invalid_number(offset));
        }
    } else if int_digits == 0 {
        // No digits and no dot: `e3`, empty, stray sign.
        return Err(invalid_number(offset));
    }
    let mut had_exp = false;
    let mut exp_value: i64 = 0;
    let mut exp_neg = false;
    if matches!(s.get(i), Some(&(b'e' | b'E'))) {
        i += 1;
        if matches!(s.get(i), Some(&(b'+' | b'-'))) {
            exp_neg = s[i] == b'-';
            i += 1;
        }
        // `1e` and `1e+` are rejected. The value saturates: any exponent
        // outside the fast-path window falls back to lib_parse, which
        // evaluates it exactly.
        let from = i;
        while i < s.len() && s[i].is_ascii_digit() {
            let d = i64::from(s[i] - b'0');
            exp_value = exp_value.saturating_mul(10).saturating_add(d);
            i += 1;
        }
        if i == from {
            return Err(invalid_number(offset));
        }
        if exp_neg {
            exp_value = -exp_value;
        }
        had_exp = true;
    }
    // The token is a maximal run, so any residue (`1a`, `1.2.3`) is invalid.
    if token_continues(s, i) {
        return Err(invalid_number(offset));
    }
    if had_dot || had_exp {
        // Exact fast paths: no accumulation overflow and a decimal exponent
        // inside the window where every power of ten up to 10^22 is exact in
        // f64 (5^22 still fits the 53-bit mantissa).
        if !overflow
            && let Ok(frac) = i64::try_from(frac_digits)
            // The exponent may saturate at the i64 edge; the subtraction
            // itself must not overflow (a saturated exponent is far outside
            // the window, so it just falls back).
            && let Some(dec_exp) = exp_value.checked_sub(frac)
            && (-22..=22).contains(&dec_exp)
        {
            if acc <= MAX_SIGNIFICANT_FAST {
                // `acc as f64` is exact, so the single multiply or divide
                // rounds the exact decimal value correctly.
                return Ok((Num::F64(signed(neg, pow10_fast(acc, dec_exp))), i));
            }
            // Above 2^53 the `u64 -> f64` conversion may round before the
            // multiply or divide, so the result is verified exactly against
            // the rounding interval of the candidate f64 and the slow path
            // handles the rare near-midpoint cases.
            let exp = i32::try_from(dec_exp).expect("dec_exp in [-22, 22]");
            let rounded = if (-19..0).contains(&exp) {
                round_verified_neg(acc, exp.unsigned_abs())
            } else {
                round_verified(acc, exp)
            };
            if let Some(q) = rounded {
                return Ok((Num::F64(signed(neg, q)), i));
            }
        }
        // Fraction layout facts (leading-dot and dot position) come
        // straight from the validation pass; no second scan for the dot.
        let elided_frac = had_dot && frac_digits == 0;
        return Ok((
            Num::F64(signed(
                neg,
                float_value(&s[..i], int_digits, elided_frac, offset)?,
            )),
            i,
        ));
    }
    // Pure integer: keep the integer variant while the magnitude fits.
    if overflow {
        let f = lib_parse(&s[..i], offset)?;
        return Ok((Num::F64(signed(neg, f)), i));
    }
    if !neg {
        return Ok((Num::U64(acc), i));
    }
    // -(acc) fits i64 iff acc <= 2^63; acc == 2^63 wraps to i64::MIN, whose
    // negation is itself.
    #[allow(clippy::cast_possible_wrap)]
    if acc <= (i64::MAX as u64) + 1 {
        return Ok((Num::I64((acc as i64).wrapping_neg()), i));
    }
    let f = lib_parse(&s[..i], offset)?;
    Ok((Num::F64(signed(neg, f)), i))
}

fn signed(neg: bool, f: f64) -> f64 {
    if neg {
        -f
    } else {
        f
    }
}

/// Largest mantissa the fast float path accepts: `acc as f64` is exact up to
/// and including 2^53.
const MAX_SIGNIFICANT_FAST: u64 = 1 << 53;

/// Powers of ten, each exactly representable in f64 (5^22 still fits the
/// 53-bit mantissa, 5^23 does not), indexed by the exponent 0..=22.
static POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// `significant * 10^exp` for the fast path: `significant <= 2^53` and
/// `|exp| <= 22`, so both operands are exact in f64 and the single multiply
/// or divide (IEEE-correctly rounded on their exact product or quotient,
/// which is the decimal value itself) yields the correctly rounded result.
#[allow(clippy::cast_precision_loss)] // exact: significant <= 2^53
fn pow10_fast(significant: u64, exp: i64) -> f64 {
    let d = significant as f64;
    // In range by the caller's contract: |exp| <= 22.
    let idx = usize::try_from(exp.unsigned_abs()).expect("exp in [-22, 22]");
    if exp >= 0 {
        d * POW10_F64[idx]
    } else {
        d / POW10_F64[idx]
    }
}

/// Powers of ten 10^0..=10^19 as u64; 10^19 < u64::MAX.
static POW10_U64: [u64; 20] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    1_000_000_000_000,
    10_000_000_000_000,
    100_000_000_000_000,
    1_000_000_000_000_000,
    10_000_000_000_000_000,
    100_000_000_000_000_000,
    1_000_000_000_000_000_000,
    10_000_000_000_000_000_000,
];

/// Powers of ten 10^0..=10^22 as u128; exact in f64 for every entry.
static POW10_U128: [u128; 23] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    1_000_000_000_000,
    10_000_000_000_000,
    100_000_000_000_000,
    1_000_000_000_000_000,
    10_000_000_000_000_000,
    100_000_000_000_000_000,
    1_000_000_000_000_000_000,
    10_000_000_000_000_000_000,
    100_000_000_000_000_000_000,
    1_000_000_000_000_000_000_000,
    10_000_000_000_000_000_000_000,
];

/// Sign of `a - b * 2^shift` for unsigned `a`, `b` (with `b > 0`): once
/// the shifted side exceeds `u128` range it is known to be the larger one.
#[inline]
fn cmp_shifted(a: u128, b: u128, shift: u32) -> Ordering {
    debug_assert!(b != 0);
    if a == 0 {
        return Ordering::Less;
    }
    if shift >= 128 || 128 - b.leading_zeros() + shift > 128 {
        Ordering::Less
    } else {
        a.cmp(&(b << shift))
    }
}

/// Verify a shifted candidate significand against its rounding interval:
/// `scaled` and `base` are twice the candidate significand in a common
/// integer domain, and `unit` is the half-width of the interval. Ties round
/// to the even significand.
#[inline]
fn verify_scaled(
    significant: u64,
    candidate: f64,
    mantissa: u64,
    scaled: u128,
    base: u128,
    unit: u128,
) -> Option<f64> {
    if scaled > base {
        let diff = scaled - base;
        if diff > unit {
            return step_toward(significant, candidate, true);
        }
        if diff == unit {
            return if mantissa & 1 == 0 {
                Some(candidate)
            } else {
                Some(step(candidate, true))
            };
        }
    } else {
        let diff = base - scaled;
        if diff > unit {
            return step_toward(significant, candidate, false);
        }
        if diff == unit {
            return if mantissa & 1 == 0 {
                Some(candidate)
            } else {
                Some(step(candidate, false))
            };
        }
    }
    Some(candidate)
}

/// Negative-exponent counterpart of [`round_verified`] for magnitudes up to
/// 19, where the power of ten fits u64 and the raw mantissa shifts into its
/// verification domain without the positive-exponent product.
#[allow(clippy::cast_precision_loss)] // the rounded candidate is the point
fn round_verified_neg(significant: u64, magnitude: u32) -> Option<f64> {
    debug_assert!((1..=19).contains(&magnitude));
    // `significant > 2^53` and `10^magnitude <= 10^19 < 2^64` bound the
    // quotient in `[2^53 / 10^19, u64::MAX / 10]`: always a normal finite
    // f64, so the candidate needs no subnormal or infinity check.
    let scale = POW10_F64[magnitude as usize];
    let candidate = (significant as f64) / scale;
    let bits = candidate.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    // An exact power of two has its lower neighbour in the next binade with
    // half the spacing, so the symmetric rounding interval below does not
    // apply; leave these candidates to the fallback.
    if mantissa == 1 << 52 {
        return None;
    }
    let shift = 1076 - biased_exp;
    let unit = u128::from(POW10_U64[magnitude as usize]);
    let base = u128::from(2 * mantissa) * unit;
    if shift >= 0 {
        let sh = shift.unsigned_abs();
        // With the same quotient bounds, a non-negative shift is at most 64
        // (`2^53 / 10^19 > 2^-11`, so the binade exponent is at least -11),
        // so `significant << sh` always fits u128 without a guard.
        debug_assert!(sh <= 64);
        let scaled = u128::from(significant) << sh;
        verify_scaled(significant, candidate, mantissa, scaled, base, unit)
    } else {
        let sh = shift.unsigned_abs();
        let lower_b = base - unit;
        let upper_b = base + unit;
        let lhs = u128::from(significant);
        let lower = cmp_shifted(lhs, lower_b, sh);
        if lower == Ordering::Less {
            return step_toward(significant, candidate, false);
        }
        let upper = cmp_shifted(lhs, upper_b, sh);
        if upper == Ordering::Greater {
            return step_toward(significant, candidate, true);
        }
        if lower == Ordering::Equal || upper == Ordering::Equal {
            return if mantissa & 1 == 0 {
                Some(candidate)
            } else {
                Some(step(candidate, upper == Ordering::Equal))
            };
        }
        Some(candidate)
    }
}

/// Correctly round `significant * 10^exp` to f64 for a `significant` above
/// 2^53 and an `exp` in [-22, 22], or `None` when the candidate cannot be
/// certified and the caller must fall back to `fast_float2`.
///
/// The candidate `q` comes from one f64 multiply or divide of the rounded
/// mantissa; the mantissa rounding makes it differ from the correctly
/// rounded value only near a rounding boundary. The check compares the exact
/// decimal value against `q`'s rounding interval, with ties resolved to the
/// even significand, so an accepted `q` is the uniquely correct result.
#[allow(clippy::cast_precision_loss)] // the rounded candidate is the point
fn round_verified(significant: u64, exp: i32) -> Option<f64> {
    let magnitude = exp.unsigned_abs();
    let scale = POW10_F64[magnitude as usize];
    let candidate = if exp >= 0 {
        (significant as f64) * scale
    } else {
        (significant as f64) / scale
    };
    let bits = candidate.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    // Subnormal candidates need a different ulp; leave them to the fallback.
    if biased_exp == 0 || biased_exp == 0x7ff {
        return None;
    }
    let mantissa = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    // An exact power of two has its lower neighbour in the next binade with
    // half the spacing, so the symmetric rounding interval below does not
    // apply; leave these candidates to the fallback.
    if mantissa == 1 << 52 {
        return None;
    }
    // candidate = mantissa * 2^e, so the midpoints between the candidate
    // and its neighbours are (2 * mantissa -+ 1) * 2^(e - 1).
    let binade_exp = biased_exp - 1023 - 52;
    let shift = 1 - binade_exp;
    // Scale the exact value into the candidate's integer domain: `base` is
    // twice the candidate significand times the power of ten and `unit` is
    // the half-width of its rounding interval:
    // - exp < 0: significant * 2^shift against 10^-exp * (2 * mantissa -+ 1);
    // - exp >= 0: significant * 10^exp * 2^shift against 2 * mantissa -+ 1 (fallback if that
    //   product outgrows u128).
    let (lhs, base, unit) = if exp >= 0 {
        let scale_u128 = POW10_U128[magnitude as usize];
        let lhs = u128::from(significant).checked_mul(scale_u128)?;
        (lhs, u128::from(2 * mantissa), 1_u128)
    } else if magnitude <= 19 {
        // Both factors fit u64, so the multiply narrows to a 64x64->128.
        let unit = u128::from(POW10_U64[magnitude as usize]);
        (
            u128::from(significant),
            u128::from(2 * mantissa) * unit,
            unit,
        )
    } else {
        let unit = POW10_U128[magnitude as usize];
        (
            u128::from(significant),
            unit * u128::from(2 * mantissa),
            unit,
        )
    };
    if shift >= 0 {
        let sh = shift.unsigned_abs();
        let overflows = if exp < 0 && magnitude <= 19 {
            // lhs is `significant` (fits u64); shifts up to 64 always fit
            // u128.
            sh > 64 && u64::from(sh - 64) > u64::from(significant.leading_zeros())
        } else {
            sh >= 128 || 128 - lhs.leading_zeros() + sh > 128
        };
        if overflows {
            // The shifted value exceeds u128::MAX >= base + unit: above the
            // candidate's rounding interval, so only the next f64 up wins.
            return step_toward(significant, candidate, true);
        }
        let scaled = lhs << sh;
        return verify_scaled(significant, candidate, mantissa, scaled, base, unit);
    }
    let sh = shift.unsigned_abs();
    let lower_b = base - unit;
    let upper_b = base + unit;
    let lower = cmp_shifted(lhs, lower_b, sh);
    if lower == Ordering::Less {
        return step_toward(significant, candidate, false);
    }
    let upper = cmp_shifted(lhs, upper_b, sh);
    if upper == Ordering::Greater {
        return step_toward(significant, candidate, true);
    }
    if lower == Ordering::Equal || upper == Ordering::Equal {
        // An exact midpoint rounds to the even significand.
        return if mantissa & 1 == 0 {
            Some(candidate)
        } else {
            Some(step(candidate, upper == Ordering::Equal))
        };
    }
    Some(candidate)
}

/// Adjacent positive normal f64 with its magnitude one step up or down.
fn step(q: f64, up: bool) -> f64 {
    let bits = q.to_bits();
    f64::from_bits(if up {
        bits + 1
    } else {
        bits - 1
    })
}

/// Resolve a candidate `q` that missed its rounding interval on the `up`
/// side or the down side. The exact value deviates from the unrounded
/// candidate only by the mantissa rounding of `significant`, so it can only
/// cross the midpoint on the side the rounding moved it to; in that case the
/// adjacent f64 is the correctly rounded result. Any other mismatch falls
/// back to the slow path.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss // saturates only near u64::MAX, where `moved_up` still holds or the check declines
)]
fn step_toward(significant: u64, q: f64, up: bool) -> Option<f64> {
    let rounded = (significant as f64) as u64;
    let moved_up = significant > rounded;
    if moved_up == up {
        Some(step(q, up))
    } else {
        None
    }
}

/// Evaluate an unsigned, grammar-validated decimal as f64. `int_digits`
/// is the integer-digit count from the grammar pass: zero marks `.5`
/// forms, and under `elided_frac` (`5.` / `1.e3`) it is the dot position.
/// The normalized forms (`0.5` / `5.0`) are assembled from it because C
/// `from_chars` semantics are not guaranteed for elided digit runs by
/// every backend. Every layout fact comes from the grammar pass, so no
/// byte is scanned twice. A parse failure of both float backends surfaces
/// as `Error::InvalidNumber` at `offset`.
fn float_value(s: &[u8], int_digits: usize, elided_frac: bool, offset: usize) -> Result<f64> {
    let leading_dot = int_digits == 0;
    if !leading_dot && !elided_frac {
        return lib_parse(s, offset);
    }
    // The normalized form inserts one byte (`0`); at most one of the two
    // flags can be set (`.` alone is rejected by the grammar). Legal tokens
    // fit the 64-byte stack buffer; only overlong exponents spill to the
    // heap.
    debug_assert!(!(leading_dot && elided_frac));
    if s.len() < 64 {
        let mut buf = [0_u8; 64];
        let mut n = 0;
        if leading_dot {
            buf[n] = b'0';
            n += 1;
        }
        if elided_frac {
            // The dot sits after `int_digits` digits: `5.` / `1.e3`.
            buf[n..=n + int_digits].copy_from_slice(&s[..=int_digits]);
            n += int_digits + 1;
            buf[n] = b'0';
            n += 1;
            buf[n..n + s.len() - int_digits - 1].copy_from_slice(&s[int_digits + 1..]);
            n += s.len() - int_digits - 1;
        } else {
            buf[n..n + s.len()].copy_from_slice(s);
            n += s.len();
        }
        lib_parse(&buf[..n], offset)
    } else {
        let mut buf = Vec::with_capacity(s.len() + 1);
        if leading_dot {
            buf.push(b'0');
        }
        if elided_frac {
            buf.extend_from_slice(&s[..=int_digits]);
            buf.push(b'0');
            buf.extend_from_slice(&s[int_digits + 1..]);
        } else {
            buf.extend_from_slice(s);
        }
        lib_parse(&buf, offset)
    }
}

fn lib_parse(s: &[u8], offset: usize) -> Result<f64> {
    if let Ok(f) = fast_float2::parse::<f64, _>(s) {
        return Ok(f);
    }
    // Unreachable for grammar-validated input (overflow reports Ok(inf),
    // underflow Ok(0)); the std layer is a second chance, and a failure of
    // both is reported instead of silently corrupting the value.
    core::str::from_utf8(s)
        .ok()
        .and_then(|t| t.parse::<f64>().ok())
        .ok_or_else(|| invalid_number(offset))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn num(t: &str) -> Value<'static> {
        parse(t.as_bytes(), 0).unwrap()
    }

    fn err(t: &str) -> Error {
        parse(t.as_bytes(), 0).unwrap_err()
    }

    #[test]
    fn swar_batch_boundaries() {
        // One batch.
        assert_eq!(num("99999999"), Value::U64(99_999_999));
        assert_eq!(num("10000000"), Value::U64(10_000_000));
        // Batch plus tail digits.
        assert_eq!(num("123456789"), Value::U64(123_456_789));
        assert_eq!(num("123456789012345"), Value::U64(123_456_789_012_345));
        // Two full batches.
        assert_eq!(num("1234567890123456"), Value::U64(1_234_567_890_123_456));
        // Two batches plus tail, filling u64 exactly and overflowing past it.
        assert_eq!(num("18446744073709551615"), Value::U64(u64::MAX));
        assert_eq!(
            num("18446744073709551616"),
            Value::F64(1.844_674_407_370_955_2e19)
        );
        // Non-digit inside a scanned word ends the run at the word.
        assert_eq!(num("1234567.5"), Value::F64(1_234_567.5));
        assert_eq!(num("12345678.5"), Value::F64(12_345_678.5));
        assert_eq!(num("12345678.25"), Value::F64(12_345_678.25));
        // A digit run stopped by an exponent byte mid-word.
        assert_eq!(num("1234567e3"), Value::F64(1_234_567e3));
    }

    /// The SWAR batch accumulation must agree with a plain digit-by-digit
    /// accumulation for every length around the 8- and 16-byte batch
    /// boundaries, including values that overflow u64.
    #[test]
    #[allow(clippy::float_cmp)] // exactness against std parsing is the point
    fn swar_accumulation_matches_naive() {
        let naive = |t: &str| -> Option<u64> {
            let mut acc: u64 = 0;
            for b in t.bytes() {
                let (a, o1) = acc.overflowing_mul(10);
                let (a, o2) = a.overflowing_add(u64::from(b - b'0'));
                if o1 || o2 {
                    return None;
                }
                acc = a;
            }
            Some(acc)
        };
        for len in 1..=22 {
            let t: String = (0..len)
                .map(|k| char::from(b'0' + u8::try_from(k % 10).unwrap()))
                .collect();
            let expect = naive(&t);
            let got = num(&t);
            match expect {
                Some(v) => assert_eq!(got, Value::U64(v), "len {len}"),
                None => assert!(
                    matches!(got, Value::F64(f) if f == t.parse::<f64>().unwrap()),
                    "len {len}"
                ),
            }
            // The same digits followed by a fraction: the integer run stops
            // at the dot, at every alignment against the 8-byte words.
            let split = format!("{t}.5");
            assert_eq!(
                num(&split),
                Value::F64(t.parse::<f64>().unwrap() + 0.5),
                "len {len}"
            );
        }
    }

    /// The power-of-ten fast path must agree with std's correctly rounded
    /// parse across its whole window: every exponent in [-22, 22] on both
    /// the dot and the `e` spelling, mantissas around 2^53, leading and
    /// trailing zeros, and the fallback just outside the window.
    #[test]
    #[allow(clippy::float_cmp)] // exactness against std parsing is the point
    fn pow10_fast_path_matches_std() {
        let mantissas = [
            1_u64,
            2,
            5,
            9,
            12345,
            999_999_999,
            9_007_199_254_740_991,
            1 << 53,
        ];
        for &m in &mantissas {
            for exp in -22_i64..=22 {
                let token = format!("{m}e{exp}");
                let expect: f64 = token.parse().unwrap();
                assert_eq!(num(&token), Value::F64(expect), "{token}");
                // The same value with the dot shifted instead of an exponent.
                let digits = m.to_string();
                let shift = usize::try_from(exp.unsigned_abs()).unwrap();
                let dot = if exp >= 0 {
                    format!("{digits}{}.", "0".repeat(shift))
                } else {
                    let frac = shift;
                    if frac >= digits.len() {
                        format!("0.{}{digits}", "0".repeat(frac - digits.len()))
                    } else {
                        let at = digits.len() - frac;
                        format!("{}.{}", &digits[..at], &digits[at..])
                    }
                };
                assert_eq!(num(&dot), Value::F64(expect), "{dot}");
            }
        }
        // Just outside the window: mantissa and exponent fallbacks, and the
        // saturated exponent parse.
        assert_eq!(num("1e23"), Value::F64(1e23));
        assert_eq!(num("1e-23"), Value::F64(1e-23));
        assert_eq!(
            num("9007199254740993.0"),
            Value::F64(9_007_199_254_740_992.0)
        );
        assert_eq!(num("1e99999999999999999999"), Value::F64(f64::INFINITY));
        assert_eq!(num("1e-99999999999999999999"), Value::F64(0.0));
        // A saturated exponent combined with a fraction digit must not
        // overflow the decimal-exponent subtraction (found by the parse
        // fuzz targets).
        assert_eq!(num("1.5e99999999999999999999"), Value::F64(f64::INFINITY));
        assert_eq!(num("1.5e-99999999999999999999"), Value::F64(0.0));
        assert_eq!(num("-1.5e-99999999999999999999"), Value::F64(-0.0));
        assert_eq!(
            num("1.7976931348623157e-32007199252007199254740993"),
            Value::F64(
                "1.7976931348623157e-32007199252007199254740993"
                    .parse::<f64>()
                    .unwrap()
            )
        );
    }

    /// The verified path for 17-19 digit mantissas must agree bit for bit
    /// with std's correctly rounded parse, including exact decimal midpoints
    /// where ties round to even.
    #[test]
    #[allow(clippy::float_cmp)] // exactness against std parsing is the point
    fn verified_rounding_matches_std() {
        const SPAN: u64 = 10_000_000_000_000_000_000 - 9_007_199_254_740_993;
        let check = |token: &str| {
            let expect: f64 = token.parse().unwrap();
            match parse_num(token.as_bytes(), 0).unwrap() {
                Num::F64(got) => assert_eq!(got.to_bits(), expect.to_bits(), "{token}"),
                other => panic!("{token} parsed as {other:?}"),
            }
        };
        // Exact midpoints around 2^53 (ulp 2): one odd, one even target.
        check("9007199254740993e0");
        check("9007199254740995e0");
        check("9007199254740993.5e0");
        check("-9007199254740995e0");
        // Deterministic sweep over the whole mantissa/exponent window.
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for exp in -22..=22 {
            for _ in 0..200 {
                let mantissa = 9_007_199_254_740_993 + next() % SPAN;
                check(&format!("{mantissa}e{exp}"));
                // A fraction spelling of the same digits, dot after the
                // first digit.
                let digits = mantissa.to_string();
                let frac = format!("{}.{}e", &digits[..1], &digits[1..]);
                let token = format!("{frac}{}", exp + i64::try_from(digits.len() - 1).unwrap());
                check(&token);
            }
        }
        // Near-boundary mantissas whose candidate rounded the wrong way:
        // the directional step must resolve them without the fallback.
        for (p, exp) in [
            (1_174_241_311_239_238_353_u64, -22_i32),
            (3_845_225_501_429_524_153, -15),
            (5_908_600_456_004_105_749, 1),
            (21_641_814_354_709_358, 22),
        ] {
            let token = format!("{p}e{exp}");
            let expect: f64 = token.parse().unwrap();
            let got = round_verified(p, exp).expect("certified");
            assert_eq!(got.to_bits(), expect.to_bits(), "{token}");
        }
        // Values whose candidate overflows the scale product or underflows
        // the subnormal range take the fallback and must match too.
        for token in [
            "9999999999999999999e22",
            "9999999999999999999e-22",
            "9007199254740993.000000000000001",
            "0.0000000000000000009007199254740993",
        ] {
            check(token);
        }
    }

    /// Exact power-of-two candidates have a lower neighbour in the next
    /// binade with half the spacing, so the symmetric interval cannot
    /// certify them. Cover both verification paths and spellings around
    /// the true lower midpoint.
    #[test]
    fn verified_rounding_power_of_two_candidates() {
        let check = |token: &str| {
            let expect: f64 = token.parse().unwrap();
            match parse_num(token.as_bytes(), 0).unwrap() {
                Num::F64(got) => assert_eq!(got.to_bits(), expect.to_bits(), "{token}"),
                other => panic!("{token} parsed as {other:?}"),
            }
        };
        // round_verified_neg: candidate 1.0 at decimal exponents -16 and -18,
        // including just below and above its lower midpoint 1 - 2^-54.
        for token in [
            "0.9999999999999999",
            "9999999999999999e-16",
            "0.999999999999999944",
            "0.999999999999999945",
            "999999999999999944e-18",
            "999999999999999945e-18",
        ] {
            check(token);
        }
        // round_verified, negative exponent past 10^19: candidate 2^-20 at
        // decimal exponent -22, around its lower midpoint.
        for token in [
            "9536743164062498e-22",
            "9536743164062499e-22",
            "9536743164062500e-22",
        ] {
            check(token);
        }
        // round_verified, positive exponent: candidate 2^69 at decimal
        // exponent 2, in exponent and dot+exponent spellings around its
        // lower midpoint.
        for token in [
            "5902958103587056188e2",
            "5902958103587056189e2",
            "5902958103587056190e2",
            "5902958103587056.188e5",
            "5902958103587056.189e5",
            "5902958103587056.190e5",
        ] {
            check(token);
        }
    }

    #[test]
    fn plain_integers() {
        assert_eq!(num("0"), Value::U64(0));
        assert_eq!(num("1"), Value::U64(1));
        assert_eq!(num("+1"), Value::U64(1));
        assert_eq!(num("-1"), Value::I64(-1));
        assert_eq!(num("-0"), Value::I64(0));
        assert_eq!(num("007"), Value::U64(7));
        assert_eq!(num("18446744073709551615"), Value::U64(u64::MAX));
        assert_eq!(num("-9223372036854775808"), Value::I64(i64::MIN));
    }

    #[test]
    fn integer_overflow_becomes_exact_f64() {
        assert_eq!(
            num("18446744073709551616"),
            Value::F64(1.844_674_407_370_955_2e19)
        );
        assert_eq!(
            num("-9223372036854775809"),
            Value::F64(-9.223_372_036_854_776e18)
        );
    }

    #[test]
    fn hex_integers() {
        assert_eq!(num("0x0"), Value::U64(0));
        assert_eq!(num("0x10"), Value::U64(16));
        assert_eq!(num("0X1f"), Value::U64(31));
        assert_eq!(num("0xaB"), Value::U64(0xab));
        assert_eq!(num("-0x10"), Value::I64(-16));
        assert_eq!(num("+0x10"), Value::U64(16));
        assert_eq!(num("0xFFFFFFFFFFFFFFFF"), Value::U64(u64::MAX));
        assert_eq!(num("-0x8000000000000000"), Value::I64(i64::MIN));
        assert_eq!(
            num("0x1FFFFFFFFFFFFFFFF"),
            Value::F64(3.689_348_814_741_910_3e19)
        );
        assert_eq!(
            num("-0x8000000000000001"),
            Value::F64(-9.223_372_036_854_776e18)
        );
    }

    /// u128 -> f64 is correctly rounded; the lint cannot prove it.
    #[allow(clippy::cast_precision_loss)]
    fn u128_to_f64(v: u128) -> f64 {
        v as f64
    }

    #[test]
    fn hex_overflow_to_f64_is_exact() {
        // u128::MAX needs 32 hex digits and converts exactly to one f64.
        let t = "0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF";
        assert_eq!(num(t), Value::F64(u128_to_f64(u128::MAX)));
    }

    #[test]
    fn special_values() {
        assert_eq!(num("Infinity"), Value::F64(f64::INFINITY));
        assert_eq!(num("+Infinity"), Value::F64(f64::INFINITY));
        assert_eq!(num("-Infinity"), Value::F64(f64::NEG_INFINITY));
        assert!(matches!(num("NaN"), Value::F64(f) if f.is_nan()));
        assert!(matches!(num("-NaN"), Value::F64(f) if f.is_nan()));
        assert!(matches!(num("+NaN"), Value::F64(f) if f.is_nan()));
    }

    #[test]
    fn decimal_floats() {
        assert_eq!(num(".5"), Value::F64(0.5));
        assert_eq!(num("-.5"), Value::F64(-0.5));
        assert_eq!(num("5."), Value::F64(5.0));
        assert_eq!(num("1.e3"), Value::F64(1000.0));
        assert_eq!(num("1.5"), Value::F64(1.5));
        assert_eq!(num("1e3"), Value::F64(1000.0));
        assert_eq!(num("1E3"), Value::F64(1000.0));
        assert_eq!(num("1e+3"), Value::F64(1000.0));
        assert_eq!(num("1e-3"), Value::F64(0.001));
        assert_eq!(num("0.1"), Value::F64(0.1));
        assert_eq!(num("1.7976931348623157e308"), Value::F64(f64::MAX));
        // 2^53 + 1 is midway between two doubles and ties to even.
        assert_eq!(
            num("9007199254740993.0"),
            Value::F64(9_007_199_254_740_992.0)
        );
        // Leading-dot forms around the 64-byte stack-buffer boundary of
        // float_value (one below, one at it) both normalize identically.
        assert_eq!(num(&format!(".5e{}", "0".repeat(60))), Value::F64(0.5));
        assert_eq!(num(&format!(".5e{}", "0".repeat(61))), Value::F64(0.5));
        // Elided-fraction forms at the same boundary, and a leading dot
        // with an exponent.
        assert_eq!(num(".5e3"), Value::F64(500.0));
        assert_eq!(num(&format!("1.e{}", "0".repeat(60))), Value::F64(1.0));
        assert_eq!(num(&format!("1.e{}", "0".repeat(61))), Value::F64(1.0));
    }

    #[test]
    fn float_range_edges() {
        assert_eq!(num("1e309"), Value::F64(f64::INFINITY));
        assert_eq!(num("-1e309"), Value::F64(f64::NEG_INFINITY));
        assert_eq!(num("1e-400"), Value::F64(0.0));
        assert_eq!(
            num("5e-324"),
            Value::F64(f64::from_bits(1)) // smallest subnormal
        );
    }

    #[test]
    fn invalid_numbers() {
        for t in [
            "",
            "+",
            "-",
            ".",
            ".e3",
            "1e",
            "1e+",
            "1E-",
            "0x",
            "0xg",
            "0x1g",
            "1a",
            "1.2.3",
            "--1",
            ".5.5",
            "1e3.5",
            "+.",
            "Infinityx",
            "-NaNx",
            "e3",
            "E5",
        ] {
            assert_eq!(err(t), Error::InvalidNumber { offset: 0 }, "token {t:?}");
        }
    }

    #[test]
    fn errors_carry_token_offset() {
        assert_eq!(err("1a"), Error::InvalidNumber { offset: 0 });
        assert_eq!(parse(b"1a", 7).unwrap_err(), Error::InvalidNumber {
            offset: 7
        });
    }

    /// The DOM `parse` is a pure `parse_num` -> `Value` mapping; a mismatch
    /// here would silently fork the DOM and serde number semantics.
    #[test]
    fn parse_matches_parse_num_mapping() {
        for t in [
            "0",
            "-1",
            "+1",
            "-0",
            "007",
            "18446744073709551615",
            "-9223372036854775808",
            "18446744073709551616",
            "0x1f",
            "-0x10",
            "0x1FFFFFFFFFFFFFFFF",
            ".5",
            "5.",
            "1.e3",
            "1.5",
            "1e3",
            "Infinity",
            "-Infinity",
            "NaN",
        ] {
            let n = parse_num(t.as_bytes(), 0).unwrap();
            let mapped = match n {
                Num::I64(i) => Value::I64(i),
                Num::U64(u) => Value::U64(u),
                Num::F64(f) => Value::F64(f),
            };
            // Debug renderings: F64(NaN) never equals itself.
            assert_eq!(
                format!("{:?}", parse(t.as_bytes(), 0).unwrap()),
                format!("{mapped:?}"),
                "token {t:?}"
            );
        }
        assert!(matches!(parse_num(b"NaN", 0), Ok(Num::F64(f)) if f.is_nan()));
    }

    #[test]
    fn num_start_covers_token_value_routing() {
        // Every first byte `stage2::token_value` routes to the number parser,
        // and no byte it routes to the literal/keyword arm; the serde fast
        // path leans on this to match the slow path exactly.
        for b in b"0123456789+-." {
            assert!(is_num_start(*b));
        }
        for t in ["Infinity", "NaN", "true", "false", "null", "x", "_", "$"] {
            assert!(!is_num_start(t.as_bytes()[0]), "token {t:?}");
        }
    }

    #[test]
    fn wide_integer_literals_exact() {
        let wide = |t: &str| parse_num_wide(t.as_bytes(), 0).unwrap();
        assert_eq!(wide("0"), Num128::U128(0));
        assert_eq!(wide("+1"), Num128::U128(1));
        assert_eq!(wide("-1"), Num128::I128(-1));
        assert_eq!(wide("-0"), Num128::I128(0));
        assert_eq!(wide("007"), Num128::U128(7));
        // The u64/i64 boundaries and one past them, where `parse_num` overflows to F64.
        assert_eq!(
            wide("18446744073709551615"),
            Num128::U128(u128::from(u64::MAX))
        );
        assert_eq!(wide("18446744073709551616"), Num128::U128(1 << 64));
        assert_eq!(
            wide("-9223372036854775808"),
            Num128::I128(i128::from(i64::MIN))
        );
        assert_eq!(
            wide("-9223372036854775809"),
            Num128::I128(i128::from(i64::MIN) - 1)
        );
        // The 128-bit boundaries.
        assert_eq!(
            wide("340282366920938463463374607431768211455"),
            Num128::U128(u128::MAX)
        );
        assert_eq!(
            wide("-170141183460469231731687303715884105728"),
            Num128::I128(i128::MIN)
        );
        // Hex, both prefixes and signs, at the same boundaries.
        assert_eq!(wide("0x0"), Num128::U128(0));
        assert_eq!(wide("+0x10"), Num128::U128(16));
        assert_eq!(wide("-0x10"), Num128::I128(-16));
        assert_eq!(
            wide("0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF"),
            Num128::U128(u128::MAX)
        );
        assert_eq!(
            wide("-0x80000000000000000000000000000000"),
            Num128::I128(i128::MIN)
        );
    }

    #[test]
    fn wide_integer_literals_out_of_range() {
        for t in [
            "340282366920938463463374607431768211456",  // 2^128
            "-170141183460469231731687303715884105729", // i128::MIN - 1
            "0x100000000000000000000000000000000",      // 2^128 in hex
            "-0x80000000000000000000000000000001",
            "0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF", // 33 hex digits
            "99999999999999999999999999999999999999999999999999", // 50 digits
        ] {
            assert_eq!(
                parse_num_wide(t.as_bytes(), 0),
                Err(Error::InvalidNumber { offset: 0 }),
                "token {t}"
            );
        }
        // The error carries the token's input offset.
        assert_eq!(
            parse_num_wide(b"340282366920938463463374607431768211456", 9).unwrap_err(),
            Error::InvalidNumber { offset: 9 }
        );
    }

    #[test]
    fn wide_entry_matches_parse_num_off_integers() {
        // Float and keyword spellings keep parse_num's F64 value (the 128-bit
        // integer visitors reject them as type errors)...
        assert_eq!(parse_num_wide(b"1.5", 0), Ok(Num128::F64(1.5)));
        assert_eq!(parse_num_wide(b"1e3", 0), Ok(Num128::F64(1000.0)));
        assert_eq!(parse_num_wide(b"5.", 0), Ok(Num128::F64(5.0)));
        assert_eq!(parse_num_wide(b".5", 0), Ok(Num128::F64(0.5)));
        assert!(matches!(parse_num_wide(b"Infinity", 0), Ok(Num128::F64(f)) if f == f64::INFINITY));
        assert!(
            matches!(parse_num_wide(b"-Infinity", 0), Ok(Num128::F64(f)) if f == f64::NEG_INFINITY)
        );
        assert!(matches!(parse_num_wide(b"NaN", 0), Ok(Num128::F64(f)) if f.is_nan()));
        // ...and malformed tokens keep parse_num's exact errors.
        for t in [
            "",
            "+",
            "-",
            ".",
            ".e3",
            "1e",
            "1e+",
            "0x",
            "0xg",
            "0x1g",
            "1a",
            "1.2.3",
            "--1",
            "Infinityx",
            "e3",
            "1_0",
        ] {
            assert_eq!(
                parse_num_wide(t.as_bytes(), 0).unwrap_err(),
                parse_num(t.as_bytes(), 0).unwrap_err(),
                "token {t:?}"
            );
        }
    }

    /// Every decimal spelling shape that reaches `f32_value` through
    /// `Num::F64`: elided digits, signs, leading zeros, long mantissas,
    /// saturated and padded exponents, subnormals, and integer runs that
    /// overflow the 64-bit variants.
    fn f32_decimal_spellings() -> &'static [&'static str] {
        &[
            "5.",
            ".5",
            ".5e3",
            "+.5",
            "-.5",
            "+5.",
            "-5.",
            "1.e3",
            ".5e+3",
            "1.5",
            "-1.5",
            "+1.5",
            "0.1",
            "007.500",
            "1e3",
            "1E3",
            "1e+3",
            "1e-3",
            "-5e-3",
            "+5e+3",
            "1e400",
            "-1e400",
            "1e-400",
            "1e99999999999999999999",
            "-1.5e-99999999999999999999",
            "1e00000000000000000005",
            "1.5e00000000000000000005",
            "1.23456789012345678901234567890123456789",
            "9007199254740993.0",
            "1.0000000596046448",
            "18446744073709551616",
            "-9223372036854775809",
            "99999999999999999999999999999999999999999999",
            "5e-324",
            "1e-45",
            "1.4e-45",
            "0.000000000000000000000000000000000000000000001",
        ]
    }

    /// The f32 single-rounding premise of [`f32_value`]: fast_float2 must
    /// accept every grammar spelling routed to it as a decimal or keyword.
    /// A rejection would silently take the `unwrap_or` fallback, whose
    /// decimal -> f64 -> f32 double rounding differs by 1 ULP on f32 tie
    /// boundaries — it would have to be handled by explicit normalization
    /// instead. Hex literals past the 64-bit variants are the one expected
    /// rejection: they narrow their exact f64 value by design (hex has no
    /// decimal spelling to re-round).
    #[test]
    fn f32_fast_float_accepts_every_decimal_spelling() {
        let f32_routes = |t: &str| matches!(parse_num_f32(t.as_bytes(), 0), Ok(NumF32::F32(_)));
        for t in f32_decimal_spellings() {
            assert!(
                fast_float2::parse::<f32, _>(t.as_bytes()).is_ok(),
                "token {t:?}"
            );
            assert!(f32_routes(t), "token {t:?} does not reach f32_value");
        }
        for t in ["Infinity", "+Infinity", "-Infinity", "NaN", "+NaN", "-NaN"] {
            assert!(
                fast_float2::parse::<f32, _>(t.as_bytes()).is_ok(),
                "token {t:?}"
            );
            assert!(f32_routes(t), "token {t:?} does not reach f32_value");
        }
        for t in [
            "0x10000000000000000",
            "-0x8000000000000001",
            "+0x1FFFFFFFFFFFFFFFF",
        ] {
            assert!(
                fast_float2::parse::<f32, _>(t.as_bytes()).is_err(),
                "token {t:?}"
            );
            assert!(f32_routes(t), "token {t:?} does not reach f32_value");
        }
    }

    /// Value differential against std's correctly rounded f32 parse: the
    /// direct f32 evaluation must agree for every spelling shape, which is
    /// what catches a fast_float2 regression that would otherwise surface
    /// as silent double rounding.
    #[test]
    #[allow(clippy::float_cmp)] // exactness against std parsing is the point
    fn f32_entry_matches_std_rounding() {
        for t in f32_decimal_spellings() {
            let expect: f32 = t.parse().unwrap();
            match parse_num_f32(t.as_bytes(), 0).unwrap() {
                NumF32::F32(got) => assert_eq!(got, expect, "token {t:?}"),
                other => panic!("token {t:?} parsed as {other:?}"),
            }
        }
    }

    #[test]
    fn f32_entry_single_rounding() {
        let f32n = |t: &str| parse_num_f32(t.as_bytes(), 0).unwrap();
        assert_eq!(f32n("42"), NumF32::U64(42));
        assert_eq!(f32n("-7"), NumF32::I64(-7));
        assert_eq!(f32n("0x10"), NumF32::U64(16));
        assert_eq!(f32n("1.5"), NumF32::F32(1.5));
        assert_eq!(f32n(".5"), NumF32::F32(0.5));
        assert_eq!(f32n("5."), NumF32::F32(5.0));
        assert_eq!(f32n("1.e3"), NumF32::F32(1000.0));
        assert_eq!(f32n("1e3"), NumF32::F32(1000.0));
        assert_eq!(f32n("Infinity"), NumF32::F32(f32::INFINITY));
        assert_eq!(f32n("-Infinity"), NumF32::F32(f32::NEG_INFINITY));
        assert!(matches!(f32n("NaN"), NumF32::F32(v) if v.is_nan()));
        // This decimal sits just above the f32 midpoint 1 + 2^-24: the direct
        // f32 rounding rounds up, while decimal -> f64 -> f32 lands on the
        // exact midpoint and ties to even (1.0).
        assert_eq!(f32n("1.0000000596046448"), NumF32::F32(1.000_000_1_f32));
        // Hex past the 64-bit variants has no decimal spelling; its f64
        // value (2^65 after the u128 rounding) narrows.
        assert_eq!(f32n("0x1FFFFFFFFFFFFFFFF"), NumF32::F32(3.689_349e19_f32));
        // Grammar errors are parse_num's.
        for t in ["", "1a", "0x", "1.2.3", ".e3"] {
            assert_eq!(
                parse_num_f32(t.as_bytes(), 0).unwrap_err(),
                parse_num(t.as_bytes(), 0).unwrap_err(),
                "token {t:?}"
            );
        }
    }

    /// [`parse_at`] scans a token in place from a document suffix; it must
    /// agree with the slice-based [`parse_num`] over the token reported by
    /// `token_end`, including separators, Unicode whitespace, invalid
    /// trailing token bytes and keyword spellings.
    #[test]
    fn parse_at_matches_token_slice() {
        use crate::parser::stage1::token_end;

        fn same_value(got: &Value<'_>, want: &Value<'_>) {
            match (got, want) {
                (Value::F64(a), Value::F64(b)) => assert_eq!(a.to_bits(), b.to_bits()),
                _ => assert_eq!(got, want),
            }
        }

        let numbers = [
            "0",
            "-0",
            "+42",
            "-65.613616999999977",
            "43.420273000000009",
            ".5",
            "5.",
            "1.e3",
            "1e-7",
            "007",
            "18446744073709551616",
            "0x1F",
            "-0x8000000000000000",
            "0x1FFFFFFFFFFFFFFFF",
            "Infinity",
            "-Infinity",
            "NaN",
            "+NaN",
            "1a",
            "1é",
            "0x",
            "0x1g",
            "+Infinityx",
            "+Na",
            "1.2.3",
        ];
        let suffixes = ["", ",", "]", " ", "\t", "\u{a0}", "\u{2028}", "/*c*/"];
        for num in numbers {
            for suffix in suffixes {
                let input = format!("{num}{suffix}");
                let bytes = input.as_bytes();
                let end = token_end(bytes, 0);
                let want = parse_num(&bytes[..end], 0).map(value_from_num);
                let got = parse_at(bytes, 0);
                match (got, want) {
                    (Ok(g), Ok(w)) => same_value(&g, &w),
                    (Err(g), Err(w)) => assert_eq!(g, w, "input {input:?}"),
                    (g, w) => panic!("input {input:?}: {g:?} vs {w:?}"),
                }
            }
            // An offset into a surrounding document behaves the same.
            let input = format!("[12, {num}, 3]");
            let bytes = input.as_bytes();
            let off = input.find(num).unwrap();
            let end = token_end(bytes, off);
            let want = parse_num(&bytes[off..end], off).map(value_from_num);
            let got = parse_at(bytes, off);
            match (got, want) {
                (Ok(g), Ok(w)) => same_value(&g, &w),
                (Err(g), Err(w)) => assert_eq!(g, w, "offset {input:?}"),
                (g, w) => panic!("offset {input:?}: {g:?} vs {w:?}"),
            }
        }
        // Slice-based [`parse_num`] keeps rejecting trailing bytes after the
        // literal even when they are separators.
        assert!(parse_num(b"1 ", 0).is_err());
    }
}
