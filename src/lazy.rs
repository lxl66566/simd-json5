//! Lazy single-value access: locate one value by path without building a
//! DOM.
//!
//! [`get`] walks the raw input with an explicit container stack (no
//! recursion; depth-capped like the DOM parser) and returns a
//! [`LazyValue`] holding the value's byte range. Cost is proportional to
//! the bytes walked, not to the document: skipped members are located
//! structurally (string extents escape-aware, token extents by class), and
//! only the accessed value and the keys compared against the path get
//! their full grammar validated. Accessors on the returned value parse on
//! demand and borrow from the input wherever the DOM parser would.

use fearless_simd::{Level, Simd, SimdBase, dispatch, prelude::*};

use crate::{
    Error, Result,
    parser::{
        stage1::{CLASSES, class, decode_seq, is_unicode_whitespace, skip_comment, token_end},
        stage2,
    },
    value::{MAX_DEPTH, Str, Value},
};

/// Number-start bytes (`number::is_num_start`) cached in a byte table: the
/// walk probes it at every bare token.
#[allow(clippy::cast_possible_truncation)] // b is the table index, 0..=255
static NUM_START: [bool; 256] = {
    let mut t = [false; 256];
    let mut b = 0_usize;
    while b < 256 {
        t[b] = matches!(b as u8, b'0'..=b'9' | b'+' | b'-' | b'.');
        b += 1;
    }
    t
};

/// Syntax-error constructor. Cold: keeps the error paths out of the hot
/// loop's instruction stream.
#[cold]
fn syntax(message: &str, offset: usize) -> Error {
    Error::Syntax {
        message: message.into(),
        offset,
    }
}

/// Object member state machine (mirrors stage 2).
#[derive(Clone, Copy, PartialEq)]
enum ObjState {
    /// Before the first key or after a comma; `}` also allowed.
    KeyOrClose,
    /// A key was read; `:` is required next.
    Colon,
    /// The colon was read; a member value is required next.
    Value,
    /// A member value was read; `,` or `}` next.
    CommaOrClose,
}

/// An open container on the walk stack. `slot` indexes the recorded
/// container ranges when tracking is enabled, or `usize::MAX` otherwise.
enum Open {
    Array { after_element: bool, slot: usize },
    Object { state: ObjState, slot: usize },
}

/// Container extents recorded by the root walk, in opening-offset order:
/// `(open, end)` where `end` is just past the matching closing bracket.
/// [`get`] builds it for non-empty paths so descent locates skipped container
/// values without rescanning them; `end` stays zero until the container closes.
struct ContainerRanges(Vec<(usize, usize)>);

impl ContainerRanges {
    fn new() -> Self {
        Self(Vec::new())
    }

    /// Reserve a slot for the container opening at `open`, returning its index.
    fn open(&mut self, open: usize) -> usize {
        let slot = self.0.len();
        self.0.push((open, 0));
        slot
    }

    fn close(&mut self, slot: usize, end: usize) {
        debug_assert!(slot < self.0.len());
        // SAFETY: `slot` was returned by `open` on this table, which only
        // appends, so it stays in bounds.
        unsafe { self.0.get_unchecked_mut(slot).1 = end };
    }

    /// End offset of the container opening at `open`, if recorded and closed.
    fn end_of(&self, open: usize) -> Option<usize> {
        let slot = self.0.binary_search_by_key(&open, |&(o, _)| o).ok()?;
        let end = self.0[slot].1;
        (end != 0).then_some(end)
    }
}

/// Per-lane `== c` flag for the SWAR whitespace scan: the high bit of lane
/// `b` is set exactly when `b == c`. The caller guarantees every byte is
/// ASCII, so the per-lane `+ 0x7F` stays below `0x100`.
const fn swar_eq(w: u64, c: u8) -> u64 {
    let diff = w ^ ((c as u64) * 0x0101_0101_0101_0101);
    !((diff + 0x7f7f_7f7f_7f7f_7f7f) & 0x8080_8080_8080_8080)
}

/// End of the ASCII whitespace run starting at `i`: space and `\t`..`\r`.
/// Non-ASCII bytes and every other ASCII byte stop the run for the caller's
/// separator loop to classify. Out of line keeps the inlined separator loop
/// compact on documents without whitespace.
#[inline(never)]
fn skip_ascii_ws(bytes: &[u8], mut i: usize) -> usize {
    const HI: u64 = 0x8080_8080_8080_8080;
    while i + 8 <= bytes.len() {
        // SAFETY: the loop condition keeps the 8-byte unaligned load inside
        // `bytes`.
        let w = unsafe { bytes.as_ptr().add(i).cast::<u64>().read_unaligned() };
        if w & HI != 0 {
            break;
        }
        // Lane flags: space or `0x09..=0x0D`. All lanes are ASCII, so the
        // per-lane adds never carry into the next lane.
        let space = swar_eq(w, b' ');
        let range = (w + 0x7777_7777_7777_7777) & !(w + 0x7272_7272_7272_7272) & HI;
        let ws = space | range;
        if ws == HI {
            i += 8;
            continue;
        }
        // Stop at the first non-whitespace lane.
        return i + ((!ws & HI).trailing_zeros() as usize) / 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b == b' ' || b.wrapping_sub(b'\t') <= 4 {
            i += 1;
        } else {
            break;
        }
    }
    i
}

/// Load one native-width vector at `at`; callers check `at + width <= len`.
#[allow(clippy::inline_always)]
#[inline(always)]
fn load_native<S: Simd>(simd: S, bytes: &[u8], at: usize) -> S::u8s {
    let width = <S::u8s as SimdBase<S>>::LEN;
    debug_assert!(at + width <= bytes.len());
    // SAFETY: caller's loop condition keeps the native-width slice inside
    // `bytes`.
    <S::u8s as SimdBase<S>>::from_slice(simd, unsafe { bytes.get_unchecked(at..at + width) })
}

/// SIMD scan of the ASCII whitespace run starting at `i`, with the scalar
/// scanner owning the final partial vector.
#[allow(clippy::inline_always)]
#[inline(always)]
fn skip_ascii_ws_simd<S: Simd>(simd: S, bytes: &[u8], mut i: usize) -> usize {
    debug_assert!(i < bytes.len());
    // A single space is the common separator in pretty-printed output;
    // stop before the vector scanner when a non-whitespace byte follows.
    // SAFETY: callers stand on a whitespace byte inside `bytes`.
    if unsafe { *bytes.get_unchecked(i) } == b' ' {
        let next = i + 1;
        if next == bytes.len() {
            return next;
        }
        // SAFETY: `next < bytes.len()` avoids the bounds check.
        let b = unsafe { *bytes.get_unchecked(next) };
        if b != b' ' && b.wrapping_sub(b'\t') > 4 {
            return next;
        }
    }
    let width = <S::u8s as SimdBase<S>>::LEN;
    let space = <S::u8s as SimdBase<S>>::splat(simd, b' ');
    let lo = <S::u8s as SimdBase<S>>::splat(simd, 0x08);
    let hi = <S::u8s as SimdBase<S>>::splat(simd, 0x0d);
    while i + width <= bytes.len() {
        let v = load_native(simd, bytes, i);
        let mask = v.simd_eq(space) | (v.simd_le(hi) & !v.simd_le(lo));
        let off = (!mask.to_bitmask()).trailing_zeros() as usize;
        if off >= width {
            i += width;
            continue;
        }
        return i + off;
    }
    loop {
        let next = skip_ascii_ws(bytes, i);
        if next == i {
            return i;
        }
        i = next;
    }
}

/// End of a bare numeric token using one native-width vector per step; a
/// token byte outside the numeric set (hex letters, long unicode
/// identifiers) continues through the scalar [`token_end`] from that byte.
#[allow(clippy::inline_always)]
#[inline(always)]
fn num_token_end_simd<S: Simd>(simd: S, bytes: &[u8], mut i: usize) -> usize {
    let width = <S::u8s as SimdBase<S>>::LEN;
    let c9 = <S::u8s as SimdBase<S>>::splat(simd, b'9');
    let star = <S::u8s as SimdBase<S>>::splat(simd, b'*');
    let comma = <S::u8s as SimdBase<S>>::splat(simd, b',');
    let slash = <S::u8s as SimdBase<S>>::splat(simd, b'/');
    let lower_e = <S::u8s as SimdBase<S>>::splat(simd, b'e');
    let fold_bit = <S::u8s as SimdBase<S>>::splat(simd, 0x20);
    while i + width <= bytes.len() {
        let v = load_native(simd, bytes, i);
        // `0x2B..=0x39` minus `,` and `/` is `+ - .` and the digits.
        let mask = (v.simd_le(c9) & !v.simd_le(star) & !v.simd_eq(comma) & !v.simd_eq(slash))
            | (v | fold_bit).simd_eq(lower_e);
        let off = (!mask.to_bitmask()).trailing_zeros() as usize;
        if off >= width {
            i += width;
            continue;
        }
        let j = i + off;
        // SAFETY: `off < width` and the loop condition keeps `i + width`
        // inside `bytes`, so `j` is in bounds.
        let b = unsafe { *bytes.get_unchecked(j) };
        if b >= 0x80 || CLASSES[b as usize] & class::TOKEN != 0 {
            return token_end_simd(simd, bytes, j);
        }
        return j;
    }
    token_end(bytes, i)
}

/// End of any bare token using one vector per step; non-ASCII bytes stop the
/// vector scan and continue through the scalar [`token_end`].
#[allow(clippy::inline_always)]
#[inline(always)]
fn token_end_simd<S: Simd>(simd: S, bytes: &[u8], mut i: usize) -> usize {
    let width = <S::u8s as SimdBase<S>>::LEN;
    let c9 = <S::u8s as SimdBase<S>>::splat(simd, b'9');
    let star = <S::u8s as SimdBase<S>>::splat(simd, b'*');
    let comma = <S::u8s as SimdBase<S>>::splat(simd, b',');
    let slash = <S::u8s as SimdBase<S>>::splat(simd, b'/');
    let cz = <S::u8s as SimdBase<S>>::splat(simd, b'z');
    let backtick = <S::u8s as SimdBase<S>>::splat(simd, b'`');
    let fold_bit = <S::u8s as SimdBase<S>>::splat(simd, 0x20);
    let dollar = <S::u8s as SimdBase<S>>::splat(simd, b'$');
    let under = <S::u8s as SimdBase<S>>::splat(simd, b'_');
    let backslash = <S::u8s as SimdBase<S>>::splat(simd, b'\\');
    while i + width <= bytes.len() {
        let v = load_native(simd, bytes, i);
        let folded = v | fold_bit;
        // `0x2B..=0x39` minus `,` and `/` is `+ - .` and the digits.
        let mask = (v.simd_le(c9) & !v.simd_le(star) & !v.simd_eq(comma) & !v.simd_eq(slash))
            | (folded.simd_le(cz) & !folded.simd_le(backtick))
            | v.simd_eq(dollar)
            | v.simd_eq(under)
            | v.simd_eq(backslash);
        let off = (!mask.to_bitmask()).trailing_zeros() as usize;
        if off >= width {
            i += width;
            continue;
        }
        let j = i + off;
        // SAFETY: `off < width` and the loop condition keeps `i + width`
        // inside `bytes`, so `j` is in bounds.
        if unsafe { *bytes.get_unchecked(j) } >= 0x80 {
            return token_end(bytes, j);
        }
        return j;
    }
    token_end(bytes, i)
}

/// End (exclusive) of the string whose opening quote is at `open`:
/// backslashes consume the following byte, an unescaped quote closes.
/// Native-width vectors scan for either special byte; a string shorter than
/// one vector still finds its terminator in the single load over the input
/// (the bytes after the closing quote only matter when none matched), so
/// only an input narrower than a vector takes the scalar tail.
#[allow(clippy::inline_always)]
#[inline(always)]
fn string_end_simd<S: Simd>(simd: S, bytes: &[u8], open: usize, quote: u8) -> Result<usize> {
    let width = <S::u8s as SimdBase<S>>::LEN;
    let q = <S::u8s as SimdBase<S>>::splat(simd, quote);
    let bs = <S::u8s as SimdBase<S>>::splat(simd, b'\\');
    let mut i = open + 1;
    // Full-width vectors cover the common string without per-lane masking.
    while i + width <= bytes.len() {
        let v = load_native(simd, bytes, i);
        let hits = (v.simd_eq(q) | v.simd_eq(bs)).to_bitmask();
        if hits != 0 {
            let at = i + (hits.trailing_zeros() as usize);
            // SAFETY: `at` is an in-bounds lane of the loaded vector.
            if unsafe { *bytes.get_unchecked(at) } == quote {
                return Ok(at + 1);
            }
            i = at + 2;
        } else {
            i += width;
        }
    }
    if i >= bytes.len() {
        return Err(Error::UnterminatedString { offset: open });
    }
    if bytes.len() >= width {
        // Load the trailing full vector and drop lanes before `i`; the
        // vector may cover following document bytes, whose first quote or
        // backslash is still the terminator this string reaches first.
        let base = bytes.len() - width;
        loop {
            let v = load_native(simd, bytes, base);
            let lanes = u64::MAX << (i - base);
            let hits = (v.simd_eq(q) | v.simd_eq(bs)).to_bitmask() & lanes;
            if hits == 0 {
                return Err(Error::UnterminatedString { offset: open });
            }
            let at = base + (hits.trailing_zeros() as usize);
            // SAFETY: `at` is an in-bounds lane of the loaded vector.
            if unsafe { *bytes.get_unchecked(at) } == quote {
                return Ok(at + 1);
            }
            i = at + 2;
            if i >= bytes.len() {
                return Err(Error::UnterminatedString { offset: open });
            }
        }
    }
    let mut j = i;
    while j < bytes.len() {
        let b = bytes[j];
        if b == quote {
            return Ok(j + 1);
        }
        j += if b == b'\\' {
            2
        } else {
            1
        };
    }
    Err(Error::UnterminatedString { offset: open })
}

/// Scalar separator skipper for one-off tail checks after the root value.
#[inline]
fn skip_seps(bytes: &[u8], mut i: usize) -> Result<usize> {
    loop {
        let Some(&b) = bytes.get(i) else {
            return Ok(i);
        };
        if CLASSES[b as usize] & (class::TOKEN | class::STRUCTURAL | class::DQUOTE | class::SQUOTE)
            != 0
        {
            return Ok(i);
        }
        match b {
            b'\t'..=b'\r' | b' ' => {
                i += 1;
                if let Some(&next) = bytes.get(i)
                    && (next == b' ' || next.wrapping_sub(b'\t') <= 4)
                {
                    i = skip_ascii_ws(bytes, i);
                }
            },
            b'/' => i = skip_comment(bytes, i)?,
            b if b >= 0x80 => match decode_seq(bytes, i) {
                Some((cp, len)) if is_unicode_whitespace(cp) => i += len,
                _ => return Ok(i),
            },
            _ => return Err(Error::UnexpectedChar { byte: b, offset: i }),
        }
    }
}

/// Per-byte `== c` zero flag in a little-endian word: the high bit of lane
/// `b` is set when `b == c`. Borrow from a matching lane can also flag the
/// next `0x01` lane, which is always more significant than the match, so the
/// lowest flagged lane is a real match.
const fn swar_zero(w: u64, c: u8) -> u64 {
    let x = w ^ ((c as u64) * 0x0101_0101_0101_0101);
    x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080
}

/// Hit mask for a line-comment word: bytes `<= 0x0D` (LF and CR included)
/// and `0xE2` (the first byte of U+2028/U+2029). High-bit words are checked
/// for `0xE2`; ASCII words skip the byte-equality test.
#[allow(clippy::inline_always)]
#[inline(always)]
fn line_comment_hits(w: u64) -> u64 {
    const HI: u64 = 0x8080_8080_8080_8080;
    let low = w.wrapping_sub(0x0e0e_0e0e_0e0e_0e0e) & !w & HI;
    if w & HI == 0 {
        low
    } else {
        low | swar_zero(w, 0xe2)
    }
}

/// Offset of the closing quote of a clean quoted string opening at `open`,
/// or `usize::MAX` when its content has an escape or raw control byte
/// (`0x00..=0x0D`) before the quote: those strings need the full stage-2
/// parse, which owns escape decoding and error offsets. The caller compares
/// the raw content against the path segment; scanning past the string into
/// following bytes is safe because the first quote after `open` closes it
/// and any earlier escape or control byte rejects the fast path.
#[allow(clippy::inline_always)]
#[inline(always)]
fn clean_string_end(bytes: &[u8], open: usize, quote: u8) -> usize {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const BS: u64 = 0x5c5c_5c5c_5c5c_5c5c;
    const CONTROL_MAX: u64 = 0x0e0e_0e0e_0e0e_0e0e;
    let q = ONES * u64::from(quote);
    let interest = |w: u64| {
        let x = w ^ q;
        let quote_hits = x.wrapping_sub(ONES) & !x;
        let y = w ^ BS;
        let bs_hits = y.wrapping_sub(ONES) & !y;
        (quote_hits | bs_hits | (w.wrapping_sub(CONTROL_MAX) & !w)) & HI
    };
    let mut i = open + 1;
    while i + 16 <= bytes.len() {
        // SAFETY: the loop bound keeps both 8-byte loads inside `bytes`.
        let w0 = u64::from_le(unsafe { bytes.as_ptr().add(i).cast::<u64>().read_unaligned() });
        let m0 = interest(w0);
        if m0 != 0 {
            let at = i + (m0.trailing_zeros() as usize) / 8;
            // SAFETY: `at` is an in-bounds lane of the loaded word.
            return if unsafe { *bytes.get_unchecked(at) } == quote {
                at
            } else {
                usize::MAX
            };
        }
        // SAFETY: the loop bound keeps both 8-byte loads inside `bytes`.
        let w1 = u64::from_le(unsafe { bytes.as_ptr().add(i + 8).cast::<u64>().read_unaligned() });
        let m1 = interest(w1);
        if m1 != 0 {
            let at = i + 8 + (m1.trailing_zeros() as usize) / 8;
            // SAFETY: `at` is an in-bounds lane of the loaded word.
            return if unsafe { *bytes.get_unchecked(at) } == quote {
                at
            } else {
                usize::MAX
            };
        }
        i += 16;
    }
    while i + 8 <= bytes.len() {
        // SAFETY: the loop bound keeps the 8-byte load inside `bytes`.
        let w = u64::from_le(unsafe { bytes.as_ptr().add(i).cast::<u64>().read_unaligned() });
        let m = interest(w);
        if m != 0 {
            let at = i + (m.trailing_zeros() as usize) / 8;
            // SAFETY: `at` is an in-bounds lane of the loaded word.
            return if unsafe { *bytes.get_unchecked(at) } == quote {
                at
            } else {
                usize::MAX
            };
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b == quote {
            return i;
        }
        if b == b'\\' || b <= 0x0d {
            return usize::MAX;
        }
        i += 1;
    }
    usize::MAX
}

/// Byte equality for a key range without a `memcmp` call: an explicit length
/// check skips content reads for mismatched lengths, and word loads cover
/// the content in overlapping 8-byte chunks.
#[allow(clippy::inline_always)]
#[inline(always)]
fn range_eq_key(bytes: &[u8], start: usize, end: usize, key: &str) -> bool {
    let len = end - start;
    let key_bytes = key.as_bytes();
    if len != key_bytes.len() {
        return false;
    }
    // SAFETY: callers pass a range inside `bytes`.
    let src = unsafe { bytes.as_ptr().add(start) };
    if len >= 8 {
        let dst = key_bytes.as_ptr();
        let mut off = 0;
        while off + 8 < len {
            // SAFETY: `off + 8 < len` and both runs hold `len` bytes.
            let lhs = unsafe { src.add(off).cast::<u64>().read_unaligned() };
            let rhs = unsafe { dst.add(off).cast::<u64>().read_unaligned() };
            if lhs != rhs {
                return false;
            }
            off += 8;
        }
        // SAFETY: `len >= 8`, so the last 8 bytes start at `len - 8`.
        let lhs = unsafe { src.add(len - 8).cast::<u64>().read_unaligned() };
        let rhs = unsafe { dst.add(len - 8).cast::<u64>().read_unaligned() };
        return lhs == rhs;
    }
    let mut i = 0;
    while i < len {
        // SAFETY: `i < len`, and both runs hold `len` bytes (the key may be empty).
        if unsafe { *src.add(i) != *key_bytes.as_ptr().add(i) } {
            return false;
        }
        i += 1;
    }
    true
}

/// End of a line comment whose hit byte is at `at`: `Some` when the hit
/// terminates the comment (`\n`, `\r` or U+2028/U+2029), `None` when it is a
/// control byte or lone `0xE2` inside the comment.
#[allow(clippy::inline_always)]
#[inline(always)]
fn line_comment_end(bytes: &[u8], at: usize) -> Option<usize> {
    // SAFETY: callers pass a hit offset located inside `bytes`.
    let b = unsafe { *bytes.get_unchecked(at) };
    if b == b'\n' || b == b'\r' {
        return Some(at + 1);
    }
    if b == 0xe2
        && bytes.get(at + 1) == Some(&0x80)
        && matches!(bytes.get(at + 2), Some(&(0xa8 | 0xa9)))
    {
        return Some(at + 3);
    }
    None
}

/// Position just past the comment whose `/` is at `slash`, matching
/// [`skip_comment`]'s grammar and errors. Comments are short in typical
/// documents, so the word-at-a-time scan avoids the per-call dispatch and
/// setup of `memchr`.
#[allow(clippy::inline_always)]
#[inline(always)]
fn skip_comment_words(bytes: &[u8], slash: usize) -> Result<usize> {
    match bytes.get(slash + 1) {
        Some(b'/') => {
            let mut i = slash + 2;
            'line: while i + 16 <= bytes.len() {
                // SAFETY: the loop condition keeps both loads in bounds.
                let w0 =
                    u64::from_le(unsafe { bytes.as_ptr().add(i).cast::<u64>().read_unaligned() });
                // Lanes `<= 0x0D` cover LF and CR; the lowest flagged byte
                // is always a real one. Only `0xE2` can start the U+2028 /
                // U+2029 sequences.
                let hits = line_comment_hits(w0);
                if hits != 0 {
                    let at = i + (hits.trailing_zeros() as usize) / 8;
                    if let Some(end) = line_comment_end(bytes, at) {
                        return Ok(end);
                    }
                    i = at + 1;
                    continue 'line;
                }
                // SAFETY: the loop condition keeps both loads in bounds.
                let w1 = u64::from_le(unsafe {
                    bytes.as_ptr().add(i + 8).cast::<u64>().read_unaligned()
                });
                let hits = line_comment_hits(w1);
                if hits != 0 {
                    let at = i + 8 + (hits.trailing_zeros() as usize) / 8;
                    if let Some(end) = line_comment_end(bytes, at) {
                        return Ok(end);
                    }
                    i = at + 1;
                    continue 'line;
                }
                i += 16;
            }
            while i + 8 <= bytes.len() {
                // SAFETY: the loop condition keeps the 8-byte load in bounds.
                let w =
                    u64::from_le(unsafe { bytes.as_ptr().add(i).cast::<u64>().read_unaligned() });
                let hits = line_comment_hits(w);
                if hits != 0 {
                    let at = i + (hits.trailing_zeros() as usize) / 8;
                    if let Some(end) = line_comment_end(bytes, at) {
                        return Ok(end);
                    }
                    i = at + 1;
                    continue;
                }
                i += 8;
            }
            while i < bytes.len() {
                if let Some(end) = line_comment_end(bytes, i) {
                    return Ok(end);
                }
                i += 1;
            }
            Ok(bytes.len())
        },
        Some(b'*') => {
            let mut i = slash + 2;
            while i + 16 <= bytes.len() {
                // SAFETY: the loop condition keeps both loads in bounds.
                let w0 =
                    u64::from_le(unsafe { bytes.as_ptr().add(i).cast::<u64>().read_unaligned() });
                let mut hits = swar_zero(w0, b'*');
                while hits != 0 {
                    let at = i + (hits.trailing_zeros() as usize) / 8;
                    if bytes[at] == b'*' && bytes.get(at + 1) == Some(&b'/') {
                        return Ok(at + 2);
                    }
                    hits &= hits - 1;
                }
                // SAFETY: the loop condition keeps both loads in bounds.
                let w1 = u64::from_le(unsafe {
                    bytes.as_ptr().add(i + 8).cast::<u64>().read_unaligned()
                });
                let mut hits = swar_zero(w1, b'*');
                while hits != 0 {
                    let at = i + 8 + (hits.trailing_zeros() as usize) / 8;
                    if bytes[at] == b'*' && bytes.get(at + 1) == Some(&b'/') {
                        return Ok(at + 2);
                    }
                    hits &= hits - 1;
                }
                i += 16;
            }
            while i + 8 <= bytes.len() {
                // SAFETY: the loop condition keeps the 8-byte load in bounds.
                let w =
                    u64::from_le(unsafe { bytes.as_ptr().add(i).cast::<u64>().read_unaligned() });
                let mut hits = swar_zero(w, b'*');
                while hits != 0 {
                    let at = i + (hits.trailing_zeros() as usize) / 8;
                    if bytes[at] == b'*' && bytes.get(at + 1) == Some(&b'/') {
                        return Ok(at + 2);
                    }
                    hits &= hits - 1;
                }
                i += 8;
            }
            while i < bytes.len() {
                if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    return Ok(i + 2);
                }
                i += 1;
            }
            Err(Error::UnterminatedComment { offset: slash })
        },
        // A lone `/` at end of input, or one that introduces nothing.
        _ => skip_comment(bytes, slash),
    }
}

/// Out-of-line entry used by the separator walk, whose hot loop stays
/// compact without the comment scanner inlined; container extent scans call
/// [`skip_comment_words`] directly.
#[inline(never)]
fn skip_comment_fast(bytes: &[u8], slash: usize) -> Result<usize> {
    skip_comment_words(bytes, slash)
}

/// First decision byte and its offset at or after `from`: ASCII whitespace,
/// comments and Unicode whitespace are skipped. Bytes outside strings and
/// comments that are neither separators nor token bytes are rejected with the
/// DOM parser's stage-1 error. ASCII whitespace runs scan natively.
///
/// Returning the byte alongside its offset lets the walk and descent match on
/// it directly, so each decision point pays one bounds check and one byte
/// load. Inlining is load-bearing: every decision point calls this.
#[allow(clippy::inline_always)]
#[inline(always)]
fn skip_seps_next_simd<S: Simd>(
    simd: S,
    bytes: &[u8],
    mut i: usize,
) -> Result<Option<(u8, usize)>> {
    loop {
        let Some(&b) = bytes.get(i) else {
            return Ok(None);
        };
        // One class-table test covers the common stops: structural bytes,
        // quotes and token bytes.
        if CLASSES[b as usize] & (class::TOKEN | class::STRUCTURAL | class::DQUOTE | class::SQUOTE)
            != 0
        {
            return Ok(Some((b, i)));
        }
        match b {
            b'\t'..=b'\r' | b' ' => {
                i = skip_ascii_ws_simd(simd, bytes, i);
            },
            b'/' => i = skip_comment_fast(bytes, i)?,
            b if b >= 0x80 => match decode_seq(bytes, i) {
                // Unicode whitespace skips; every other non-ASCII sequence is
                // an ordinary token byte and stops the scan.
                Some((cp, len)) if is_unicode_whitespace(cp) => i += len,
                _ => return Ok(Some((b, i))),
            },
            // Every other ASCII byte is outside the stage-1 alphabet, so it
            // errors here exactly like the DOM parser.
            _ => return Err(Error::UnexpectedChar { byte: b, offset: i }),
        }
    }
}

/// Verify the innermost container accepts the start of a value here
/// (mirrors stage 2).
fn check_value_position(stack: &[Open], off: usize) -> Result<()> {
    match stack.last() {
        None
        | Some(
            Open::Array {
                after_element: false,
                ..
            }
            | Open::Object {
                state: ObjState::Value,
                ..
            },
        ) => Ok(()),
        Some(Open::Array { .. }) => Err(syntax("expected ',' or ']'", off)),
        Some(Open::Object {
            state: ObjState::KeyOrClose,
            ..
        }) => Err(syntax("expected identifier or string key", off)),
        Some(Open::Object {
            state: ObjState::Colon,
            ..
        }) => Err(syntax("expected ':'", off)),
        Some(Open::Object {
            state: ObjState::CommaOrClose,
            ..
        }) => Err(syntax("expected ',' or '}'", off)),
    }
}

/// Start and end offsets of the value at or after `from` (leading
/// separators skipped), with its whole structure validated: container
/// pairing and member state, string extents (escape-aware: a backslash
/// consumes the byte after it), and separator placement. `end` is just
/// past the value's last byte. Escape grammar and token spelling are not
/// validated here; the accessors validate whatever they return.
///
/// This is the root walk of [`get`]: every value it accepts is structurally
/// sound, which is what lets [`value_end_impl`] skip the re-validation when
/// the descent locates members inside it. When `ranges` is given, every
/// container opening and closing records its extent there for the descent to
/// reuse.
fn value_range(
    bytes: &[u8],
    from: usize,
    ranges: Option<&mut ContainerRanges>,
) -> Result<(usize, usize)> {
    let level = Level::new();
    dispatch!(level, simd => value_range_impl(simd, bytes, from, ranges))
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn value_range_impl<S: Simd>(
    simd: S,
    bytes: &[u8],
    from: usize,
    mut ranges: Option<&mut ContainerRanges>,
) -> Result<(usize, usize)> {
    let mut stack: Vec<Open> = Vec::with_capacity(16);
    let Some((mut b, mut i)) = skip_seps_next_simd(simd, bytes, from)? else {
        return Err(Error::UnexpectedEof {
            offset: bytes.len(),
        });
    };
    let start = i;
    loop {
        // Every arm leaves `i` just past the construct it consumed (or
        // returns); the tail skips the separators after it.
        match b {
            b'{' | b'[' => {
                check_value_position(&stack, i)?;
                if stack.len() >= MAX_DEPTH {
                    return Err(Error::DepthLimitExceeded {
                        limit: MAX_DEPTH,
                        offset: i,
                    });
                }
                let slot = match ranges.as_deref_mut() {
                    Some(table) => table.open(i),
                    None => usize::MAX,
                };
                stack.push(if b == b'[' {
                    Open::Array {
                        after_element: false,
                        slot,
                    }
                } else {
                    Open::Object {
                        state: ObjState::KeyOrClose,
                        slot,
                    }
                });
                i += 1;
            },
            b'}' | b']' => {
                let Some(top) = stack.pop() else {
                    return Err(Error::UnexpectedChar { byte: b, offset: i });
                };
                let slot = match top {
                    Open::Array { slot, .. } if b == b']' => slot,
                    Open::Object {
                        state: ObjState::KeyOrClose | ObjState::CommaOrClose,
                        slot,
                    } if b == b'}' => slot,
                    Open::Object {
                        state: ObjState::Colon,
                        ..
                    } => return Err(syntax("expected ':'", i)),
                    Open::Object {
                        state: ObjState::Value,
                        ..
                    } => return Err(syntax("expected value", i)),
                    _ => {
                        return Err(Error::UnexpectedChar { byte: b, offset: i });
                    },
                };
                i += 1;
                if slot != usize::MAX
                    && let Some(table) = ranges.as_deref_mut()
                {
                    table.close(slot, i);
                }
                match stack.last_mut() {
                    Some(Open::Array { after_element, .. }) => {
                        // Consume a directly following comma here: it leaves
                        // the array expecting its next element, the same
                        // state the comma arm would, minus a dispatch round.
                        if matches!(bytes.get(i), Some(b',')) {
                            *after_element = false;
                            i += 1;
                        } else {
                            *after_element = true;
                        }
                    },
                    Some(Open::Object { state, .. }) => {
                        if matches!(bytes.get(i), Some(b',')) {
                            *state = ObjState::KeyOrClose;
                            i += 1;
                        } else {
                            *state = ObjState::CommaOrClose;
                        }
                    },
                    None => return Ok((start, i)),
                }
            },
            b',' => {
                match stack.last_mut() {
                    Some(Open::Array { after_element, .. }) if *after_element => {
                        *after_element = false;
                    },
                    Some(Open::Object { state, .. }) if *state == ObjState::CommaOrClose => {
                        *state = ObjState::KeyOrClose;
                    },
                    Some(Open::Object {
                        state: ObjState::Colon,
                        ..
                    }) => return Err(syntax("expected ':'", i)),
                    Some(Open::Object {
                        state: ObjState::Value,
                        ..
                    }) => return Err(syntax("expected value", i)),
                    _ => {
                        return Err(Error::UnexpectedChar {
                            byte: b',',
                            offset: i,
                        });
                    },
                }
                i += 1;
            },
            b':' => {
                match stack.last_mut() {
                    Some(Open::Object { state, .. }) if *state == ObjState::Colon => {
                        *state = ObjState::Value;
                    },
                    _ => {
                        return Err(Error::UnexpectedChar {
                            byte: b':',
                            offset: i,
                        });
                    },
                }
                i += 1;
            },
            b'"' | b'\'' => {
                let end = match stack.last_mut() {
                    Some(Open::Object { state, .. }) if *state == ObjState::KeyOrClose => {
                        let end = string_end_simd(simd, bytes, i, b)?;
                        if matches!(bytes.get(end), Some(b':')) {
                            *state = ObjState::Value;
                            end + 1
                        } else {
                            *state = ObjState::Colon;
                            end
                        }
                    },
                    Some(Open::Array { after_element, .. }) => {
                        if *after_element {
                            return Err(syntax("expected ',' or ']'", i));
                        }
                        let end = string_end_simd(simd, bytes, i, b)?;
                        if matches!(bytes.get(end), Some(b',')) {
                            end + 1
                        } else {
                            *after_element = true;
                            end
                        }
                    },
                    Some(Open::Object { state, .. }) => match *state {
                        ObjState::Value => {
                            let end = string_end_simd(simd, bytes, i, b)?;
                            if matches!(bytes.get(end), Some(b',')) {
                                *state = ObjState::KeyOrClose;
                                end + 1
                            } else {
                                *state = ObjState::CommaOrClose;
                                end
                            }
                        },
                        ObjState::Colon => return Err(syntax("expected ':'", i)),
                        ObjState::CommaOrClose => return Err(syntax("expected ',' or '}'", i)),
                        ObjState::KeyOrClose => unreachable!("key state matches above"),
                    },
                    None => {
                        let end = string_end_simd(simd, bytes, i, b)?;
                        return Ok((start, end));
                    },
                };
                i = end;
            },
            _ => {
                // A bare token: consumed as one run. Keys accept only
                // identifier starts; every value position accepts any token
                // run (spelling is validated by the accessors).
                let mut end = if NUM_START[b as usize] {
                    num_token_end_simd(simd, bytes, i)
                } else {
                    token_end_simd(simd, bytes, i)
                };
                match stack.last_mut() {
                    Some(Open::Object { state, .. }) if *state == ObjState::KeyOrClose => {
                        if matches!(b, b'+' | b'-' | b'.' | b'0'..=b'9') {
                            return Err(syntax("expected identifier or string key", i));
                        }
                        if matches!(bytes.get(end), Some(b':')) {
                            *state = ObjState::Value;
                            end += 1;
                        } else {
                            *state = ObjState::Colon;
                        }
                    },
                    Some(Open::Array { after_element, .. }) => {
                        if *after_element {
                            return Err(syntax("expected ',' or ']'", i));
                        }
                        if matches!(bytes.get(end), Some(b',')) {
                            end += 1;
                        } else {
                            *after_element = true;
                        }
                    },
                    Some(Open::Object { state, .. }) => match *state {
                        ObjState::Value => {
                            if matches!(bytes.get(end), Some(b',')) {
                                *state = ObjState::KeyOrClose;
                                end += 1;
                            } else {
                                *state = ObjState::CommaOrClose;
                            }
                        },
                        ObjState::Colon => return Err(syntax("expected ':'", i)),
                        ObjState::CommaOrClose => return Err(syntax("expected ',' or '}'", i)),
                        ObjState::KeyOrClose => unreachable!("key state matches above"),
                    },
                    None => return Ok((start, end)),
                }
                i = end;
            },
        }
        let Some((next_b, next_i)) = skip_seps_next_simd(simd, bytes, i)? else {
            return Err(Error::UnexpectedEof {
                offset: bytes.len(),
            });
        };
        b = next_b;
        i = next_i;
    }
}

/// Next byte at or after `from` in the scalar tail that affects container
/// extents: a quote, a bracket or a comment slash. Whitespace, separators,
/// token bytes and non-ASCII bytes are ignored.
#[allow(clippy::inline_always)]
#[inline(always)]
fn next_container_special(bytes: &[u8], mut i: usize) -> Option<(u8, usize)> {
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b'"' | b'\'' | b'[' | b']' | b'{' | b'}' | b'/') {
            return Some((b, i));
        }
        i += 1;
    }
    None
}

/// End (exclusive) of the value starting at `from`, without structural
/// re-validation: the [`value_range_impl`] root walk already accepted the
/// document, so its member-state and alphabet checks could only repeat.
/// Containers recorded in `ranges` return their recorded end; otherwise the
/// scan tracks nesting depth over the bracket, quote and comment bytes,
/// skipping string extents (escape-aware) and comments. Escape grammar and
/// token spelling stay unchecked, exactly like the walk. Unreachable-on-
/// validated-input failures still surface as errors rather than panics.
#[allow(clippy::inline_always)]
#[inline(always)]
fn value_end_impl<S: Simd>(
    simd: S,
    bytes: &[u8],
    from: usize,
    ranges: Option<&ContainerRanges>,
) -> Result<usize> {
    match bytes[from] {
        b'{' | b'[' => {
            if let Some(end) = ranges.and_then(|table| table.end_of(from)) {
                return Ok(end);
            }
            // Closers always match their opener in validated input, so a
            // depth count replaces a stack of open kinds.
            let mut depth: usize = 1;
            let mut i = from + 1;
            let width = <S::u8s as SimdBase<S>>::LEN;
            let dq = <S::u8s as SimdBase<S>>::splat(simd, b'"');
            // Brackets and braces differ only in bit 5, and single quote and
            // slash only in bit 3: one mask and comparison each match both
            // members of the pair exactly.
            let fold_bit = <S::u8s as SimdBase<S>>::splat(simd, 0x20);
            let clear_bit3 = <S::u8s as SimdBase<S>>::splat(simd, !0x08);
            let lc = <S::u8s as SimdBase<S>>::splat(simd, b'{');
            let rc = <S::u8s as SimdBase<S>>::splat(simd, b'}');
            let sq_slash = <S::u8s as SimdBase<S>>::splat(simd, b'\'');
            // Last start offset with room for a full vector; `None` when the
            // input is narrower than one.
            let limit = bytes.len().checked_sub(width);
            'scan: loop {
                // Apply every bracket bit in the loaded vector before moving
                // on; a quote or comment slash ends the batch because its
                // extent can cross the vector and mask later hits.
                if let Some(limit) = limit {
                    while i <= limit {
                        let v = load_native(simd, bytes, i);
                        let folded = v | fold_bit;
                        let quote_or_slash = (v & clear_bit3).simd_eq(sq_slash);
                        let special = v.simd_eq(dq) | quote_or_slash;
                        let open = folded.simd_eq(lc);
                        let close = folded.simd_eq(rc);
                        let special_bits = special.to_bitmask();
                        let open_bits = open.to_bitmask();
                        let close_bits = close.to_bitmask();
                        // A vector without quotes or comment slashes updates the
                        // whole depth in one step when its closers cannot drain it.
                        if special_bits == 0 {
                            let closes = close_bits.count_ones() as usize;
                            if depth > closes {
                                depth = depth + open_bits.count_ones() as usize - closes;
                                i += width;
                                continue;
                            }
                        }
                        let mut bits = special_bits | open_bits | close_bits;
                        while bits != 0 {
                            let at = i + (bits.trailing_zeros() as usize);
                            // SAFETY: `at` is an in-bounds lane of the loaded vector.
                            let b = unsafe { *bytes.get_unchecked(at) };
                            // The mask only matches brackets, quotes and `/`.
                            // Bracket bytes are `[` and above, with bit 1 set on
                            // openers (`{`, `[`) and clear on closers (`}`, `]`);
                            // below `[`, bit 3 is clear on the quotes.
                            if b >= b'[' {
                                if b & 0x02 != 0 {
                                    depth += 1;
                                    bits &= bits - 1;
                                } else {
                                    depth -= 1;
                                    if depth == 0 {
                                        return Ok(at + 1);
                                    }
                                    bits &= bits - 1;
                                }
                            } else if b & 0x08 == 0 {
                                i = string_end_simd(simd, bytes, at, b)?;
                                continue 'scan;
                            } else {
                                // Validated input only uses `/` to open a comment.
                                i = skip_comment_words(bytes, at)?;
                                continue 'scan;
                            }
                        }
                        i += width;
                    }
                }
                let Some((b, at)) = next_container_special(bytes, i) else {
                    return Err(Error::UnexpectedEof {
                        offset: bytes.len(),
                    });
                };
                if b >= b'[' {
                    if b & 0x02 != 0 {
                        depth += 1;
                    } else {
                        depth -= 1;
                        if depth == 0 {
                            return Ok(at + 1);
                        }
                    }
                    i = at + 1;
                } else if b & 0x08 == 0 {
                    i = string_end_simd(simd, bytes, at, b)?;
                } else {
                    // Validated input only uses `/` to open a comment.
                    i = skip_comment_words(bytes, at)?;
                }
            }
        },
        quote @ (b'"' | b'\'') => string_end_simd(simd, bytes, from, quote),
        _ => Ok(if NUM_START[bytes[from] as usize] {
            num_token_end_simd(simd, bytes, from)
        } else {
            token_end_simd(simd, bytes, from)
        }),
    }
}

/// A value located by [`get`]: its byte range in the original input plus
/// on-demand accessors, never materializing a DOM.
///
/// Structure was validated by the walk that located the value; the value's
/// own grammar (escape sequences, number or keyword spelling) is validated
/// by the accessor that reads it.
///
/// ```
/// let value = simd_json5::get("{ a: 1, // comment\n  b: [2, 3,] }", &["b", "0"]).unwrap();
/// assert_eq!(value.unwrap().as_i64().unwrap(), Some(2));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LazyValue<'a> {
    bytes: &'a [u8],
    start: usize,
    end: usize,
}

impl<'a> LazyValue<'a> {
    /// Raw JSON5 text of the value, exactly as it appears in the input.
    #[must_use]
    pub fn raw(&self) -> &'a str {
        stage2::str_slice(self.bytes, self.start, self.end)
    }

    /// Whether the value is the `null` keyword (exact spelling).
    #[must_use]
    pub fn is_null(&self) -> bool {
        self.raw() == "null"
    }

    /// Whether the value is a boolean keyword (exact spelling).
    #[must_use]
    pub fn is_bool(&self) -> bool {
        matches!(self.raw(), "true" | "false")
    }

    /// Whether the value is a number, classified by the token's first
    /// byte: every bare token is a number or a keyword, and the only
    /// keywords starting with `N`/`I` are `NaN`/`Infinity` — themselves
    /// numbers. A structurally valid but misspelled token (`Infinityx`)
    /// still reports `true`; the accessors are the authoritative check.
    #[must_use]
    pub fn is_number(&self) -> bool {
        matches!(
            self.bytes[self.start],
            b'+' | b'-' | b'.' | b'0'..=b'9' | b'N' | b'I'
        )
    }

    /// Whether the value is a string, classified by its opening quote.
    /// Escape grammar is validated by [`as_str`](Self::as_str).
    #[must_use]
    pub fn is_str(&self) -> bool {
        matches!(self.bytes[self.start], b'"' | b'\'')
    }

    /// Whether the value is an array.
    #[must_use]
    pub fn is_array(&self) -> bool {
        self.bytes[self.start] == b'['
    }

    /// Whether the value is an object.
    #[must_use]
    pub fn is_object(&self) -> bool {
        self.bytes[self.start] == b'{'
    }

    /// The value as a bool, or `None` when it is not a bool. Errors when
    /// the token is not a valid literal.
    pub fn as_bool(&self) -> Result<Option<bool>> {
        match self.scalar()? {
            Some(Value::Bool(b)) => Ok(Some(b)),
            _ => Ok(None),
        }
    }

    /// The value as a string, or `None` when it is not a string. The
    /// string's escapes are fully validated and unescaped; escape-free
    /// strings borrow from the input.
    pub fn as_str(&self) -> Result<Option<Str<'a>>> {
        match self.scalar()? {
            Some(Value::Str(s)) => Ok(Some(s)),
            _ => Ok(None),
        }
    }

    /// The value as `i64`, or `None` when it is not a representable
    /// integer. Errors when a number token is malformed.
    pub fn as_i64(&self) -> Result<Option<i64>> {
        Ok(self.scalar()?.as_ref().and_then(Value::as_i64))
    }

    /// The value as `u64`, or `None` when it is not a representable
    /// integer. Errors when a number token is malformed.
    pub fn as_u64(&self) -> Result<Option<u64>> {
        Ok(self.scalar()?.as_ref().and_then(Value::as_u64))
    }

    /// The value as `f64` (integers widen), or `None` when it is not a
    /// number. Errors when a number token is malformed.
    pub fn as_f64(&self) -> Result<Option<f64>> {
        Ok(self.scalar()?.as_ref().and_then(Value::as_f64))
    }

    /// Locate a member or element one level below this value: an object
    /// member by key, or an array element when `key` is a decimal index.
    /// Duplicate keys follow the DOM: the last value wins.
    pub fn get(&self, key: &str) -> Result<Option<LazyValue<'a>>> {
        let level = Level::new();
        let child = dispatch!(
            level,
            simd => descend_impl(simd, self.bytes, self.start, key, None)
        )?;
        Ok(child.map(|(start, end)| LazyValue {
            bytes: self.bytes,
            start,
            end,
        }))
    }

    /// Parse the whole value into a DOM [`Value`], borrowing from the same
    /// input.
    pub fn to_value(&self) -> Result<Value<'a>> {
        crate::parser::parse(self.raw().as_bytes())
    }

    /// The fully validated scalar value, or `None` for containers. Strings
    /// and tokens go through the stage-2 parsers, so the validation and
    /// borrowed/owned split match the DOM path exactly.
    fn scalar(&self) -> Result<Option<Value<'a>>> {
        match self.bytes[self.start] {
            b'"' | b'\'' => Ok(Some(Value::Str(
                stage2::parse_string(self.bytes, self.start)?.0,
            ))),
            b'{' | b'[' => Ok(None),
            _ => {
                // For a token the range end is the token end located by the
                // walk that produced this value; no rescan needed.
                stage2::token_value(&self.bytes[self.start..self.end], self.start).map(Some)
            },
        }
    }
}

impl core::fmt::Display for LazyValue<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.raw())
    }
}

/// Locate the value at `path` in a JSON5 document without building a DOM.
///
/// Each path segment selects an object member by key (quoted or unquoted,
/// escapes honored), or an array element when the segment is a decimal
/// index and the container is an array. `Ok(None)` means the path does not
/// exist. Duplicate keys follow the DOM: the last value wins.
///
/// The walk validates the document's structure — container pairing and
/// member state, string extents (a backslash consumes the byte after it),
/// separator placement, nesting depth, and the byte alphabet outside
/// strings and comments (any byte that is neither a separator nor a token
/// byte is rejected with the DOM parser's error) — and stops there:
/// object keys in the containers along the path are fully grammar-checked
/// (each must be compared against the path segment), while member values
/// that are skipped over are only located (an invalid escape inside a
/// non-matching string is not reported). The returned
/// value validates its own grammar through its accessors, exactly like
/// the DOM parser. One divergence in error selection remains: the walk is
/// a single pass, so a structural error early in the document can be
/// reported before an illegal byte further along, where the DOM parser's
/// full stage-1 scan reports the illegal byte first; both parsers reject
/// the document either way.
///
/// ```
/// let src = r#"{ "artist": { name: 'Helen', tags: ["a", "b",] } }"#;
/// let name = simd_json5::get(src, &["artist", "name"]).unwrap();
/// assert_eq!(name.unwrap().as_str().unwrap().as_deref(), Some("Helen"));
/// let tag = simd_json5::get(src, &["artist", "tags", "1"]).unwrap();
/// assert_eq!(tag.unwrap().as_str().unwrap().as_deref(), Some("b"));
/// assert!(
///     simd_json5::get(src, &["artist", "missing"])
///         .unwrap()
///         .is_none()
/// );
/// ```
pub fn get<'a>(src: &'a str, path: &[&str]) -> Result<Option<LazyValue<'a>>> {
    let bytes = src.as_bytes();
    let Some((last, rest)) = path.split_last() else {
        let (root_start, root_end) = value_range(bytes, 0, None)?;
        let tail = skip_seps(bytes, root_end)?;
        if tail != bytes.len() {
            return Err(Error::TrailingCharacters { offset: tail });
        }
        return Ok(Some(LazyValue {
            bytes,
            start: root_start,
            end: root_end,
        }));
    };
    let mut ranges = ContainerRanges::new();
    let (root_start, root_end) = value_range(bytes, 0, Some(&mut ranges))?;
    let tail = skip_seps(bytes, root_end)?;
    if tail != bytes.len() {
        return Err(Error::TrailingCharacters { offset: tail });
    }
    let level = Level::new();
    let found = dispatch!(
        level,
        simd => locate_impl(simd, bytes, root_start, rest, last, &ranges)
    )?;
    Ok(found.map(|(start, end)| LazyValue { bytes, start, end }))
}

/// Resolve the remaining path segments from the root container at
/// `root_start`, reusing the recorded container extents.
#[allow(clippy::inline_always)]
#[inline(always)]
fn locate_impl<S: Simd>(
    simd: S,
    bytes: &[u8],
    root_start: usize,
    rest: &[&str],
    last: &str,
    ranges: &ContainerRanges,
) -> Result<Option<(usize, usize)>> {
    let mut start = root_start;
    for &segment in rest {
        let Some(child_start) = descend_start_impl(simd, bytes, start, segment, Some(ranges))?
        else {
            return Ok(None);
        };
        start = child_start;
    }
    descend_impl(simd, bytes, start, last, Some(ranges))
}

/// Descend one path segment into the container at `start` and return the
/// whole range of the selected child. The container sits inside a document
/// the root walk validated, so member values are located by [`value_end_impl`]
/// without re-running the structural state machine; only the keys compared
/// against `segment` are fully parsed.
#[allow(clippy::inline_always)]
#[inline(always)]
fn descend_impl<S: Simd>(
    simd: S,
    bytes: &[u8],
    start: usize,
    segment: &str,
    ranges: Option<&ContainerRanges>,
) -> Result<Option<(usize, usize)>> {
    match bytes[start] {
        b'{' => object_member_impl(simd, bytes, start, segment, ranges),
        b'[' if !segment.is_empty() && segment.bytes().all(|b| b.is_ascii_digit()) => {
            // Saturating parse: an index past `usize::MAX` cannot exist in a
            // document bounded by the input length anyway.
            let index = segment.parse::<usize>().unwrap_or(usize::MAX);
            array_element_impl(simd, bytes, start, index, ranges)
        },
        _ => Ok(None),
    }
}

/// Like [`descend_impl`], but returns only the selected child's start offset.
/// Intermediate path segments never need the child's end; for arrays this
/// skips the [`value_end_impl`] scan of the selected element.
#[allow(clippy::inline_always)]
#[inline(always)]
fn descend_start_impl<S: Simd>(
    simd: S,
    bytes: &[u8],
    start: usize,
    segment: &str,
    ranges: Option<&ContainerRanges>,
) -> Result<Option<usize>> {
    match bytes[start] {
        b'{' => Ok(object_member_impl(simd, bytes, start, segment, ranges)?.map(|(s, _)| s)),
        b'[' if !segment.is_empty() && segment.bytes().all(|b| b.is_ascii_digit()) => {
            let index = segment.parse::<usize>().unwrap_or(usize::MAX);
            array_element_start_impl(simd, bytes, start, index, ranges)
        },
        _ => Ok(None),
    }
}

/// Iterate the members of the object at `start` and return the
/// range of the member matching `key` — the last match, mirroring the
/// DOM's duplicate-key semantics. Every key is fully validated and
/// unescaped (they are all compared against `key`); member values are
/// only located ([`value_end_impl`]), their grammar left to the accessors.
#[allow(clippy::inline_always)]
#[inline(always)]
fn object_member_impl<S: Simd>(
    simd: S,
    bytes: &[u8],
    start: usize,
    key: &str,
    ranges: Option<&ContainerRanges>,
) -> Result<Option<(usize, usize)>> {
    let mut entry = skip_seps_next_simd(simd, bytes, start + 1)?;
    let mut found = None;
    while let Some((b, i)) = entry {
        if b == b'}' {
            break;
        }
        // The key: stage-2 parsing gives the exact DOM spelling semantics.
        // Clean quoted keys compare their raw content directly; every other
        // spelling (escapes, line breaks) goes through the full parse.
        let matched;
        let key_end = match b {
            b'"' | b'\'' => {
                let close = clean_string_end(bytes, i, b);
                if close == usize::MAX {
                    let (s, e) = stage2::parse_string(bytes, i)?;
                    matched = s.as_str() == key;
                    e
                } else {
                    matched = range_eq_key(bytes, i + 1, close, key);
                    close + 1
                }
            },
            _ => {
                if matches!(b, b'+' | b'-' | b'.' | b'0'..=b'9') {
                    return Err(syntax("expected identifier or string key", i));
                }
                let e = token_end_simd(simd, bytes, i);
                matched = stage2::parse_identifier(bytes, i, e)?.as_str() == key;
                e
            },
        };
        let Some((colon, colon_i)) = skip_seps_next_simd(simd, bytes, key_end)? else {
            return Err(syntax("expected ':'", bytes.len()));
        };
        if colon != b':' {
            return Err(syntax("expected ':'", colon_i));
        }
        let Some((_, value_i)) = skip_seps_next_simd(simd, bytes, colon_i + 1)? else {
            return Err(syntax("expected value", bytes.len()));
        };
        let vend = value_end_impl(simd, bytes, value_i, ranges)?;
        if matched {
            found = Some((value_i, vend));
        }
        // Validated by the walk: `,` continues, `}` (possibly after a
        // trailing comma) ends the member list. A directly following
        // separator skips the separator scan.
        let (next_b, next_i) = match bytes.get(vend) {
            Some(&b',') => (b',', vend),
            Some(&b'}') => break,
            _ => match skip_seps_next_simd(simd, bytes, vend)? {
                Some(entry) => entry,
                None => break,
            },
        };
        match next_b {
            b',' => entry = skip_seps_next_simd(simd, bytes, next_i + 1)?,
            b'}' => break,
            _ => return Err(syntax("expected ',' or '}'", next_i)),
        }
    }
    Ok(found)
}

/// Start offset of the element at `index` of the array at `start`,
/// skipping preceding elements with [`value_end_impl`]. Elements are not
/// grammar-validated here; the accessors own that.
#[allow(clippy::inline_always)]
#[inline(always)]
fn array_element_start_impl<S: Simd>(
    simd: S,
    bytes: &[u8],
    start: usize,
    index: usize,
    ranges: Option<&ContainerRanges>,
) -> Result<Option<usize>> {
    let mut entry = skip_seps_next_simd(simd, bytes, start + 1)?;
    let mut n = 0;
    while let Some((b, i)) = entry {
        if b == b']' {
            break;
        }
        if n == index {
            return Ok(Some(i));
        }
        let vend = value_end_impl(simd, bytes, i, ranges)?;
        n += 1;
        // Validated by the walk: `,` continues, `]` (possibly after a
        // trailing comma) ends the element list.
        let Some((next_b, next_i)) = skip_seps_next_simd(simd, bytes, vend)? else {
            break;
        };
        match next_b {
            b',' => entry = skip_seps_next_simd(simd, bytes, next_i + 1)?,
            b']' => break,
            _ => return Err(syntax("expected ',' or ']'", next_i)),
        }
    }
    Ok(None)
}

/// Locate the element at `index` of the array at `start`, with its whole
/// range. Elements are only located ([`value_end_impl`]); their grammar is
/// left to the accessors.
#[allow(clippy::inline_always)]
#[inline(always)]
fn array_element_impl<S: Simd>(
    simd: S,
    bytes: &[u8],
    start: usize,
    index: usize,
    ranges: Option<&ContainerRanges>,
) -> Result<Option<(usize, usize)>> {
    Ok(
        match array_element_start_impl(simd, bytes, start, index, ranges)? {
            Some(start) => Some((start, value_end_impl(simd, bytes, start, ranges)?)),
            None => None,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get_ok<'a>(src: &'a str, path: &[&str]) -> Option<LazyValue<'a>> {
        get(src, path).unwrap()
    }

    #[test]
    fn num_start_table_matches_number_module() {
        for b in 0..=u8::MAX {
            assert_eq!(
                NUM_START[b as usize],
                crate::parser::number::is_num_start(b),
                "byte {b:#04x}"
            );
        }
    }

    fn get_err(src: &str, path: &[&str]) -> Error {
        get(src, path).unwrap_err()
    }

    /// The lazy path must agree with the DOM on every valid document: raw
    /// kinds, typed accessors and `to_value` all match a full parse.
    #[test]
    fn agrees_with_dom() {
        let src = r#"{
            // comment
            a: 1, b: 'x', "c d": [true, null, -2.5e3,], 'e': { f: "\u0041\n" },
        }"#;
        let dom = crate::from_str(src).unwrap();
        assert_eq!(
            get_ok(src, &["a"]).and_then(|v| v.as_i64().unwrap()),
            dom.get("a").and_then(Value::as_i64)
        );
        assert_eq!(
            get_ok(src, &["b"])
                .and_then(|v| v.as_str().unwrap())
                .as_deref(),
            dom.get("b").and_then(|v| v.as_str())
        );
        assert_eq!(
            get_ok(src, &["c d", "3"]).and_then(|v| v.as_f64().unwrap()),
            dom.get("c d").unwrap().get_index(3).and_then(Value::as_f64)
        );
        assert_eq!(
            get_ok(src, &["e", "f"])
                .and_then(|v| v.as_str().unwrap())
                .as_deref(),
            dom.get("e").unwrap().get("f").and_then(|v| v.as_str())
        );
        assert_eq!(get_ok(src, &[]).unwrap().to_value().unwrap(), dom);
    }

    #[test]
    fn paths_and_misses() {
        let src = "{a: [1, {b: 2,},],}";
        assert_eq!(get_ok(src, &["a", "1", "b"]).unwrap().raw(), "2");
        assert_eq!(get_ok(src, &["a", "0"]).unwrap().raw(), "1");
        assert!(get_ok(src, &["a", "2"]).is_none());
        assert!(get_ok(src, &["b"]).is_none());
        // Array indices are decimal digits only.
        assert!(get_ok(src, &["a", "x"]).is_none());
        // A numeric key on an array, a string index on an object.
        assert!(get_ok(src, &["0"]).is_none());
        assert!(get_ok(src, &["a", "0", "b"]).is_none());
        // The root itself.
        assert_eq!(get_ok(src, &[]).unwrap().raw(), src);
    }

    /// Duplicate keys keep the last value, like the DOM.
    #[test]
    fn duplicate_keys_take_last_value() {
        let src = "{a: 1, b: 2, a: 3}";
        assert_eq!(get_ok(src, &["a"]).unwrap().raw(), "3");
        let dom = crate::from_str(src).unwrap();
        assert_eq!(
            get_ok(src, &["a"]).unwrap().to_value().unwrap(),
            *dom.get("a").unwrap()
        );
    }

    /// Leading zeros in an index segment still address the element, and an
    /// out-of-range index is a miss, not an error.
    #[test]
    fn array_index_segments() {
        assert_eq!(get_ok("[10, 20]", &["0"]).unwrap().raw(), "10");
        assert_eq!(get_ok("[10, 20]", &["01"]).unwrap().raw(), "20");
        assert!(get_ok("[10, 20]", &["2"]).is_none());
        assert!(get_ok("[10, 20]", &["999999999999999999999999"]).is_none());
    }

    #[test]
    fn scalar_root() {
        assert_eq!(get_ok("42", &[]).unwrap().as_u64().unwrap(), Some(42));
        assert_eq!(get_ok(" -7 ", &[]).unwrap().as_i64().unwrap(), Some(-7));
        assert!(get_ok("true", &[]).unwrap().as_bool().unwrap().unwrap());
        assert!(get_ok("null", &[]).unwrap().is_null());
        assert_eq!(get_ok("'-0'", &[]).unwrap().raw(), "'-0'");
        assert_eq!(
            get_ok("'a\\nb'", &[])
                .unwrap()
                .as_str()
                .unwrap()
                .unwrap()
                .as_str(),
            "a\nb"
        );
        // NaN/Infinity are numbers: bare tokens the number predicate must
        // classify (found by the lazy_parity fuzz target).
        assert!(get_ok("NaN", &[]).unwrap().is_number());
        assert!(get_ok("-Infinity", &[]).unwrap().is_number());
        assert!(get_ok("[NaN, 1, Infinity]", &["2"]).unwrap().is_number());
        assert!(
            get_ok("NaN", &[])
                .unwrap()
                .as_f64()
                .unwrap()
                .unwrap()
                .is_nan()
        );
        assert_eq!(
            get_ok("[Infinity]", &["0"])
                .unwrap()
                .as_f64()
                .unwrap()
                .unwrap(),
            f64::INFINITY
        );
        // Keywords and strings are not numbers.
        assert!(!get_ok("null", &[]).unwrap().is_number());
        assert!(!get_ok("true", &[]).unwrap().is_number());
        assert!(!get_ok("'NaN'", &[]).unwrap().is_number());
    }

    /// Structure errors mirror the DOM parser's.
    #[test]
    fn structure_errors() {
        use crate::Error::*;
        let syn = |m: &str, o: usize| Syntax {
            message: m.into(),
            offset: o,
        };
        assert_eq!(get_err("", &[]), UnexpectedEof { offset: 0 });
        assert_eq!(get_err(" // c", &[]), UnexpectedEof { offset: 5 });
        assert_eq!(get_err("[1", &[]), UnexpectedEof { offset: 2 });
        assert_eq!(get_err("{a:1", &[]), UnexpectedEof { offset: 4 });
        assert_eq!(get_err("{a:", &[]), UnexpectedEof { offset: 3 });
        assert_eq!(get_err("null,", &[]), TrailingCharacters { offset: 4 });
        assert_eq!(get_err("1 2", &[]), TrailingCharacters { offset: 2 });
        assert_eq!(get_err("{a}", &[]), syn("expected ':'", 2));
        assert_eq!(get_err("{a:}", &[]), syn("expected value", 3));
        assert_eq!(get_err("[1 2]", &[]), syn("expected ',' or ']'", 3));
        assert_eq!(get_err("{a:1 2}", &[]), syn("expected ',' or '}'", 5));
        assert_eq!(get_err("{a:1,,}", &[]), UnexpectedChar {
            byte: b',',
            offset: 5
        });
        assert_eq!(get_err("[1}]", &[]), UnexpectedChar {
            byte: b'}',
            offset: 2
        });
        // Descending into a scalar is a miss, not an error.
        assert!(get_ok("[1]", &["0", "x"]).is_none());
        assert_eq!(
            get_err("{1:2}", &[]),
            syn("expected identifier or string key", 1)
        );
        assert_eq!(get_err("'abc", &[]), UnterminatedString { offset: 0 });
        assert_eq!(get_err("/* x", &[]), UnterminatedComment { offset: 0 });
        assert_eq!(get_err("/", &[]), UnexpectedChar {
            byte: b'/',
            offset: 0
        });
    }

    /// Illegal bytes error with the DOM parser's kind and offset in every
    /// position the walk reaches: token position, member key and trailing
    /// garbage all match `from_str`.
    #[test]
    fn illegal_bytes_match_dom() {
        let cases = [
            "!",
            "null!",
            "1 !",
            "{a:1, !: 2}",
            "{!: 1}",
            "[1, @]",
            "{a: (1)}",
        ];
        for src in cases {
            let dom = crate::from_str(src).unwrap_err();
            assert_eq!(get_err(src, &[]), dom, "root walk: {src}");
            assert_eq!(get_err(src, &["a"]), dom, "descend: {src}");
        }
        // A structural error before the illegal byte wins the single-pass
        // walk; the DOM parser's full stage-1 scan reports the byte. Both
        // reject the document.
        assert_eq!(
            get_err("[1 2 !]", &[]),
            crate::from_str("[1 2]").unwrap_err()
        );
    }

    /// Directly adjacent separators in compact documents take the fused
    /// root-walk transitions and must match the DOM and descent errors.
    #[test]
    fn compact_direct_separators_match_dom() {
        let src = r#"{a:1,b:"x",c:[2,{d:3}],e:'y',f:null}"#;
        let dom = crate::from_str(src).unwrap();
        assert_eq!(get_ok(src, &["a"]).unwrap().raw(), "1");
        assert_eq!(get_ok(src, &["b"]).unwrap().raw(), r#""x""#);
        assert_eq!(get_ok(src, &["c", "1", "d"]).unwrap().raw(), "3");
        assert_eq!(get_ok(src, &["e"]).unwrap().raw(), "'y'");
        assert!(get_ok(src, &["f"]).unwrap().is_null());
        assert_eq!(get_ok(src, &[]).unwrap().to_value().unwrap(), dom);
        for bad in [r"{a:1,,}", r"{a:1 b:2}", r"{a:1]}", r#"{"a"1}"#] {
            let dom_err = crate::from_str(bad).unwrap_err();
            assert_eq!(get_err(bad, &[]), dom_err, "root {bad}");
            assert_eq!(get_err(bad, &["a"]), dom_err, "descend {bad}");
        }
    }

    /// Deep nesting hits the depth limit instead of overflowing the stack
    /// (the walk is iterative; sonic-rs's recursive `skip_one` overflows).
    #[test]
    fn depth_limit_is_reported_not_blown() {
        let deep = format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
        assert!(get(&deep, &[]).is_ok());
        let deeper = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
        assert_eq!(get_err(&deeper, &[]), Error::DepthLimitExceeded {
            limit: MAX_DEPTH,
            offset: MAX_DEPTH,
        });
    }

    /// Skipped members are located structurally only: an invalid escape in
    /// a non-matching string is not reported, while the accessed value's
    /// grammar is validated by its accessors.
    #[test]
    fn skipped_members_skip_grammar() {
        let src = r#"{ bad: "\x4", good: 1 }"#;
        assert_eq!(get_ok(src, &["good"]).unwrap().raw(), "1");
        // The accessed value is validated when read.
        assert!(matches!(
            get_ok(src, &["bad"]).unwrap().as_str(),
            Err(Error::InvalidEscape { offset: 8 })
        ));
        // Keys are compared with full validation: an invalid key escape is
        // an error even on a miss.
        assert!(matches!(
            get_err(r"{ 'a\x4': 1 }", &["z"]),
            Error::InvalidEscape { offset: 4 }
        ));
    }

    /// Raw strings borrow from the input; escapes on the accessed value
    /// materialize exactly like the DOM path.
    #[test]
    fn string_access_matches_dom() {
        let src = r#"{ clean: 'abc', dirty: "a\nb" }"#;
        assert!(matches!(
            get_ok(src, &["clean"]).unwrap().as_str().unwrap(),
            Some(Str::Static(_))
        ));
        assert!(matches!(
            get_ok(src, &["dirty"]).unwrap().as_str().unwrap(),
            Some(Str::Dynamic(_))
        ));
        // Line continuations and comments inside the walk.
        let messy = "{ a: 'x\\\n y', /* c */ b: 1 }";
        assert_eq!(
            get_ok(messy, &["a"])
                .unwrap()
                .as_str()
                .unwrap()
                .unwrap()
                .as_str(),
            "x y"
        );
    }

    /// Unicode whitespace and comments are separator classes in every walk
    /// position, matching the DOM parser's stage-1 separators.
    #[test]
    fn unicode_whitespace_and_comments_skip() {
        let src = "\u{feff}{\u{00a0}a\u{2028}:\u{3000}1, // c\n b: [true, null]}";
        assert_eq!(get_ok(src, &["a"]).unwrap().raw(), "1");
        assert_eq!(
            get_ok(src, &["b", "0"]).unwrap().as_bool().unwrap(),
            Some(true)
        );
        assert_eq!(
            get_ok(src, &[]).unwrap().to_value().unwrap(),
            crate::from_str(src).unwrap()
        );
    }

    /// The whole range of a located value is exact: comments and
    /// whitespace around it stay outside, everything inside stays in.
    #[test]
    fn raw_ranges_are_exact() {
        let src = "{ a: [1, 2, /*c*/ 3], b: 'x' }";
        assert_eq!(get_ok(src, &["a"]).unwrap().raw(), "[1, 2, /*c*/ 3]");
        assert_eq!(get_ok(src, &["b"]).unwrap().raw(), "'x'");
        assert_eq!(
            get_ok(src, &["a"]).unwrap().to_value().unwrap(),
            crate::from_str("[1,2,3]").unwrap()
        );
    }

    /// Clean quoted keys compare raw content without unescaping; escaped,
    /// long and non-ASCII keys keep matching the DOM spelling, and key
    /// grammar errors stay exact on misses.
    #[test]
    fn clean_quoted_keys_match_dom() {
        for len in [0usize, 1, 7, 8, 15, 16, 17, 31, 32, 65] {
            let key: String = (0..len)
                .map(|i| char::from(b'a' + u8::try_from(i % 26).unwrap()))
                .collect();
            let src = format!("{{ \"{key}\": 1, other: 2 }}");
            assert_eq!(get_ok(&src, &[&key]).unwrap().raw(), "1", "len {len}");
            assert!(get_ok(&src, &[&key, "x"]).is_none());
        }
        let src = r#"{ "a\nb": 1, 'c\'d': 2, "éλ": 3 }"#;
        assert_eq!(get_ok(src, &["a\nb"]).unwrap().raw(), "1");
        assert_eq!(get_ok(src, &["c'd"]).unwrap().raw(), "2");
        assert_eq!(get_ok(src, &["éλ"]).unwrap().raw(), "3");
        // A raw newline in a quoted key is rejected even when the path misses.
        let bad = "{ \"a\nb\": 1 }";
        assert_eq!(get_err(bad, &["x"]), crate::from_str(bad).unwrap_err());
    }

    /// Identifiers with `\uXXXX` escapes match their decoded spelling.
    #[test]
    fn escaped_identifier_keys() {
        let src = r"{ a\u0062c: 1, plain: 2 }";
        assert_eq!(get_ok(src, &["abc"]).unwrap().raw(), "1");
        assert_eq!(get_ok(src, &["plain"]).unwrap().raw(), "2");
        assert!(get_ok(src, &["a"]).is_none());
    }

    /// SWAR whitespace skipping handles runs crossing its word boundaries
    /// and stops on illegal control bytes.
    #[test]
    fn whitespace_runs_skip() {
        for gap in [
            "",
            " ",
            "\t",
            " \n\t",
            "       ",
            "        ",
            " \t\r\n \t\r\n \t\r\n ",
        ] {
            let src = format!("{{a{gap}:{gap}1,{gap}b:[{gap}2{gap},]}}");
            assert_eq!(get_ok(&src, &["a"]).unwrap().raw(), "1", "gap {gap:?}");
            assert_eq!(get_ok(&src, &["b", "0"]).unwrap().raw(), "2", "gap {gap:?}");
        }
        assert_eq!(get_err("{\x08a:1}", &[]), Error::UnexpectedChar {
            byte: 0x08,
            offset: 1,
        });
    }

    /// Intermediate array path segments skip the selected element's end
    /// scan; the final range and misses must still match one-shot descent.
    #[test]
    fn nested_array_paths_keep_exact_ranges() {
        let src = r"{a: [[1, 2], [3, {b: 'x\u0041'}], 4]}";
        assert_eq!(get_ok(src, &["a", "0", "1"]).unwrap().raw(), "2");
        assert_eq!(
            get_ok(src, &["a", "1", "1", "b"])
                .unwrap()
                .as_str()
                .unwrap()
                .as_deref(),
            Some("xA")
        );
        assert_eq!(get_ok(src, &["a", "2"]).unwrap().raw(), "4");
        assert!(get_ok(src, &["a", "1", "0", "x"]).is_none());
        assert!(get_ok(src, &["a", "3"]).is_none());
    }

    /// Recorded container extents must follow duplicate keys, comments and
    /// nesting exactly like the method form, which scans without them.
    #[test]
    fn recorded_container_ranges_follow_nesting() {
        let src = r"{ a: { x: 1 }, b: [1, 2], a: { y: [3, /* c */ { z: 'last' },], } }";
        let one = get_ok(src, &["a", "y", "1", "z"]).unwrap();
        assert_eq!(one.raw(), "'last'");
        let root = get_ok(src, &[]).unwrap();
        let via = root
            .get("a")
            .unwrap()
            .unwrap()
            .get("y")
            .unwrap()
            .unwrap()
            .get("1")
            .unwrap()
            .unwrap()
            .get("z")
            .unwrap()
            .unwrap();
        assert_eq!(via, one);
        assert_eq!(get_ok(src, &["a", "y", "0"]).unwrap().raw(), "3");
        assert_eq!(get_ok(src, &["b", "1"]).unwrap().raw(), "2");
        assert!(get_ok(src, &["a", "y", "2"]).is_none());
        let dup = r"{ a: { z: 1 }, a: { y: 2 } }";
        assert!(get_ok(dup, &["a", "z"]).is_none());
        assert_eq!(get_ok(dup, &["a", "y"]).unwrap().raw(), "2");
    }

    /// The method form of descent (`value.get("a")?.get("1")`) must agree
    /// with the one-shot `get`: same located range, same misses, same key
    /// grammar errors.
    #[test]
    fn method_get_matches_one_shot() {
        let src = r"{ a: [1, { b: 2, }], c: 'x' }";
        let root = get_ok(src, &[]).unwrap();
        let via_methods = root
            .get("a")
            .unwrap()
            .unwrap()
            .get("1")
            .unwrap()
            .unwrap()
            .get("b")
            .unwrap()
            .unwrap();
        assert_eq!(via_methods.raw(), "2");
        assert_eq!(via_methods, get_ok(src, &["a", "1", "b"]).unwrap());
        assert_eq!(via_methods.to_value().unwrap(), Value::U64(2));
        // Misses stay misses: absent key, out-of-range index, a scalar
        // segment on an array, an index on an object.
        assert!(root.get("z").unwrap().is_none());
        assert!(root.get("a").unwrap().unwrap().get("9").unwrap().is_none());
        assert!(root.get("a").unwrap().unwrap().get("x").unwrap().is_none());
        assert!(root.get("0").unwrap().is_none());
        // Key grammar errors surface through the method form as well.
        assert!(matches!(
            get(r"{ 'a\x4': 1 }", &[]).unwrap().unwrap().get("z"),
            Err(Error::InvalidEscape { offset: 4 })
        ));
    }

    /// Whitespace runs longer than a SIMD vector (and crossing vector
    /// boundaries) must skip exactly like the scalar scanner, mixed with
    /// Unicode whitespace and comments.
    #[test]
    fn long_whitespace_runs_cross_vector_boundaries() {
        for pad in [1usize, 15, 16, 31, 32, 33, 64, 65, 100] {
            for ws in [" ", "\t", "\n", "\r", "\u{000b}", "\u{000c}"] {
                let gap = ws.repeat(pad);
                let src = format!("{gap}{{a{gap}:{gap}[{gap}1{gap},{gap}2{gap}]{gap}}}{gap}");
                assert_eq!(
                    get_ok(&src, &["a", "1"]).unwrap().raw(),
                    "2",
                    "pad {pad} ws {ws:?}"
                );
                assert_eq!(
                    get_ok(&src, &[]).unwrap().to_value().unwrap(),
                    crate::from_str(&src).unwrap()
                );
            }
        }
        let gap: String = (0..9).map(|_| " \t\u{00a0}\u{2028}").collect();
        let src = format!("{gap}[{gap}true{gap},{gap}null{gap}/* c */{gap}]{gap}");
        assert_eq!(get_ok(&src, &["1"]).unwrap().raw(), "null");
    }

    /// Long numeric, identifier and mixed tokens must locate their exact end
    /// across vector boundaries, including token bytes outside the numeric
    /// fast set and non-ASCII token continuations.
    #[test]
    fn long_tokens_cross_vector_boundaries() {
        for len in [1usize, 15, 16, 31, 32, 33, 63, 64, 65, 100] {
            let digits: String = (0..len)
                .map(|i| char::from(b'0' + u8::try_from(i % 10).unwrap()))
                .collect();
            let word: String = (0..len)
                .map(|i| char::from(b'a' + u8::try_from(i % 26).unwrap()))
                .collect();
            let src = format!("[{digits}, 7]");
            assert_eq!(get_ok(&src, &["0"]).unwrap().raw(), digits);
            assert_eq!(get_ok(&src, &["1"]).unwrap().raw(), "7");
            let obj = format!("{{{word}: {digits}}}");
            assert_eq!(get_ok(&obj, &[&word]).unwrap().raw(), digits);
            let mixed = format!("[{digits}x, 1]");
            assert_eq!(get_ok(&mixed, &["1"]).unwrap().raw(), "1");
            let unicode = format!("[{digits}é, 1]");
            assert_eq!(get_ok(&unicode, &["1"]).unwrap().raw(), "1");
        }
    }

    /// Method-form descent skips unrecorded containers and long tokens with
    /// the same SIMD scanners as the root walk, across vector boundaries.
    #[test]
    fn method_get_skips_long_runs() {
        let ident = "a".repeat(70);
        let num = "1".repeat(70);
        let pad = " ".repeat(70);
        let src = format!(
            "[{ident}{pad}, {pad}{num}, {{a: [{num}, {ident},], {pad}// c\n b: true}}, 42]"
        );
        let root = get_ok(&src, &[]).unwrap();
        assert_eq!(root.get("0").unwrap().unwrap().raw(), ident);
        assert_eq!(root.get("1").unwrap().unwrap().raw(), num);
        let nested = root.get("2").unwrap().unwrap();
        assert_eq!(
            nested
                .get("a")
                .unwrap()
                .unwrap()
                .get("1")
                .unwrap()
                .unwrap()
                .raw(),
            ident
        );
        assert!(
            nested
                .get("b")
                .unwrap()
                .unwrap()
                .as_bool()
                .unwrap()
                .unwrap()
        );
        assert_eq!(root.get("3").unwrap().unwrap().raw(), "42");
    }

    /// The SIMD scan helpers agree with their scalar counterparts at the
    /// scalar fallback level.
    #[test]
    fn simd_scanners_match_scalar_at_fallback_level() {
        use fearless_simd::dispatch;

        let level = Level::fallback();
        let mut ws = vec![b' '; 70];
        ws.extend_from_slice(b"\t\r\n\x0c");
        let ws_end = ws.len();
        ws.push(b']');
        let mut num = vec![b'0'; 70];
        num.push(b']');
        let mut mixed = b"1234567890123456789012345678901234567890x".to_vec();
        mixed.push(b',');
        let mut ident = vec![b'a'; 70];
        ident.push(b',');
        let mut unicode = vec![b'1'; 35];
        unicode.extend_from_slice("é".as_bytes());
        unicode.push(b']');
        let short = b"'a\\'b'";
        let bracket_quotes = b"\"[]{}'\"x";
        let mut long = vec![b'"'];
        long.extend_from_slice(&[b'a'; 35]);
        long.extend_from_slice(b"\\'");
        long.extend_from_slice(&[b'b'; 35]);
        long.push(b'"');
        let long_end = long.len();
        long.push(b'x');
        dispatch!(level, simd => {
            assert_eq!(skip_ascii_ws_simd(simd, &ws, 0), ws_end);
            assert_eq!(num_token_end_simd(simd, &num, 0), num.len() - 1);
            assert_eq!(token_end_simd(simd, &mixed, 0), mixed.len() - 1);
            assert_eq!(token_end_simd(simd, &ident, 0), ident.len() - 1);
            assert_eq!(num_token_end_simd(simd, &unicode, 0), 37);
            assert_eq!(string_end_simd(simd, short, 0, b'\'').unwrap(), short.len());
            assert_eq!(string_end_simd(simd, bracket_quotes, 0, b'"').unwrap(), 7);
            assert_eq!(string_end_simd(simd, &long, 0, b'"').unwrap(), long_end);
        });
    }

    /// Skipped container extents follow brackets through strings, escapes and
    /// comments, matching the root walk's recorded ranges and the DOM.
    #[test]
    fn method_get_skips_strings_and_comments_in_containers() {
        let src = r#"{ a: [1, "]}", /* ] {\" */ { x: ']' }, [[2]], 3 ], b: { y: [4,] } }"#;
        let root = get_ok(src, &[]).unwrap();
        let array = root.get("a").unwrap().unwrap();
        assert_eq!(array.get("1").unwrap().unwrap().raw(), "\"]}\"");
        assert_eq!(array.get("2").unwrap().unwrap().raw(), "{ x: ']' }");
        assert_eq!(array.get("3").unwrap().unwrap().raw(), "[[2]]");
        assert_eq!(array.get("4").unwrap().unwrap().raw(), "3");
        assert!(array.get("5").unwrap().is_none());
        assert_eq!(
            root.get("b")
                .unwrap()
                .unwrap()
                .get("y")
                .unwrap()
                .unwrap()
                .raw(),
            "[4,]"
        );
        let src = "{ a: [1, /* ] \" */ 2, // }\n 'x]' , 3] }";
        let array = get_ok(src, &[]).unwrap().get("a").unwrap().unwrap();
        assert_eq!(array.get("2").unwrap().unwrap().raw(), "'x]'");
        assert_eq!(array.get("3").unwrap().unwrap().raw(), "3");
        assert!(array.get("4").unwrap().is_none());
        assert_eq!(get_ok(src, &["a", "2"]).unwrap().raw(), "'x]'");
    }

    /// Method-form descent scans skipped container extents: bracket-only
    /// vectors batch their depth change, while vectors carrying quotes,
    /// comments or the closing bracket find the exact extents.
    #[test]
    fn method_get_scans_batched_container_extents() {
        let inner = "[1, 2], ".repeat(12);
        let src = format!("{{ a: [{inner}{{b: [3, 4]}}], c: 5 }}");
        let root = get_ok(&src, &[]).unwrap();
        let a = root.get("a").unwrap().unwrap();
        assert_eq!(a.raw(), format!("[{inner}{{b: [3, 4]}}]"));
        assert_eq!(a.get("12").unwrap().unwrap().raw(), "{b: [3, 4]}");
        // Many closers in one vector still end at the matching bracket.
        let deep = format!("{}1{}", "[[".repeat(20), "]]".repeat(20));
        let src = format!("{{ x: {deep}, y: 2 }}");
        let root = get_ok(&src, &[]).unwrap();
        assert_eq!(root.get("x").unwrap().unwrap().raw(), deep);
        // Quotes and comments inside the extent keep the per-lane scan.
        let mixed = r#"[["a]b", /* } ] */ "[c", ']'], {k: "}"}]"#;
        let src = format!("{{ x: {mixed}, y: 3 }}");
        let root = get_ok(&src, &[]).unwrap();
        let x = root.get("x").unwrap().unwrap();
        assert_eq!(x.raw(), mixed);
        assert_eq!(x.get("1").unwrap().unwrap().raw(), r#"{k: "}"}"#);
    }

    /// Error values and offsets after long whitespace/token runs still match
    /// the DOM parser.
    #[test]
    fn long_run_errors_match_dom() {
        let pad = " ".repeat(70);
        for src in [
            format!("[{pad}1{pad}2]"),
            format!("[{pad}1{pad}, !]"),
            format!("[{pad}@]"),
            format!("{{a: \"{pad}"),
            format!("[{pad}1e999{pad}, @]"),
            format!("[{pad}]"),
            format!("[{pad}1{pad}]"),
        ] {
            let dom = crate::from_str(&src);
            let root = get(&src, &[]);
            let descend = get(&src, &["a"]);
            match (&dom, &root, &descend) {
                (Err(e), Err(r), Err(d)) => {
                    assert_eq!(r, e, "root src {src:?}");
                    assert_eq!(d, e, "descend src {src:?}");
                },
                (Ok(_), Ok(_), Ok(_)) => {},
                other => panic!("status mismatch for {src:?}: {other:?}"),
            }
        }
    }

    /// The word-at-a-time comment scanner matches stage 1's canonical
    /// `skip_comment` on boundary alignments, terminators, non-terminator
    /// `0xE2` bytes and unterminated forms.
    #[test]
    fn comment_fast_matches_stage1() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 7;
            state ^= state >> 9;
            state
        };
        let alphabet = [
            b'a', b' ', b'\n', b'\r', b'*', b'/', 0xe2, 0x80, 0xa8, 0xa9, 0x99, 0x00, 0x0b, 0xc3,
            0xa9,
        ];
        let alphabet_len = u64::try_from(alphabet.len()).unwrap();
        for len in 0..48 {
            for kind in *b"/*" {
                for align in 0..9 {
                    let mut bytes = vec![b' '; align];
                    bytes.push(b'/');
                    bytes.push(kind);
                    for _ in 0..len {
                        bytes.push(
                            alphabet
                                [usize::try_from(next() % alphabet_len).unwrap() % alphabet.len()],
                        );
                    }
                    assert_eq!(
                        skip_comment_fast(&bytes, align),
                        skip_comment(&bytes, align),
                        "{bytes:?}"
                    );
                }
            }
        }
        for pad in 0..16 {
            let mut line = b"//".to_vec();
            line.extend_from_slice(&vec![b'a'; pad]);
            line.extend_from_slice(&[0xe2, 0x80, 0xa8, b'x']);
            assert_eq!(skip_comment_fast(&line, 0), Ok(2 + pad + 3));

            let mut block = b"/*".to_vec();
            block.extend_from_slice(&vec![b' '; pad]);
            block.extend_from_slice(b"*/tail");
            assert_eq!(skip_comment_fast(&block, 0), Ok(2 + pad + 2));
        }
    }

    /// Comments around the scanner's word boundaries and line terminators
    /// locate members and report errors exactly like the DOM parser, in both
    /// the root walk and skipped-container extents.
    #[test]
    fn comment_boundaries_match_dom() {
        for comment in [
            "// x\n",
            "//x\u{2028}",
            "//x\u{2029}",
            "// x\r",
            "// \u{00e9}\u{2019} x\n",
            "/**/",
            "/* * */",
            "/* * / */",
            "/*\u{00e9}*/",
            "/* span */",
        ] {
            let src = format!("{comment} {{ a: 1 }}");
            assert_eq!(get_ok(&src, &["a"]).unwrap().raw(), "1", "{comment:?}");
            assert_eq!(
                get_ok(&src, &[]).unwrap().to_value().unwrap(),
                crate::from_str(&src).unwrap(),
                "{comment:?}"
            );
            let nested = format!("[1, {comment} 2]");
            assert_eq!(get_ok(&nested, &["1"]).unwrap().raw(), "2", "{comment:?}");
        }
        for bad in ["/*/", "/* x", "/*", "/", " [[/*"] {
            let src = format!("{bad} 1");
            assert_eq!(
                get_err(&src, &[]),
                crate::from_str(&src).unwrap_err(),
                "{bad:?}"
            );
            assert_eq!(
                get_err(&src, &["a"]),
                crate::from_str(&src).unwrap_err(),
                "{bad:?}"
            );
        }
    }
}
