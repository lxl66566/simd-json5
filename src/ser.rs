//! JSON5 serialization.
//!
//! Output is strict JSON extended with the JSON5 literals `NaN`, `Infinity`
//! and `-Infinity` for non-finite floats. Keys stay double-quoted; strings are
//! emitted as UTF-8 with only the mandatory escapes (`"`, `\`, control
//! characters below `0x20`).
//!
//! On the serde path, map keys must be string-like: `Some(inner)` option keys
//! forward to the inner value, while `None` and other non-string keys are
//! rejected with an error.
//!
//! Pretty output uses two-space indentation and `": "` after keys, byte
//! compatible with `serde_json::to_string_pretty` on JSON-representable
//! values. Floats format through zmij (ECMAScript `Number::toString` style,
//! `1e+300`), so the compatibility holds for the serde_json versions that
//! use zmij (>= 1.0.147); older ryu-based versions print `1e300`.

// inline(always) on the string scan and its helpers is load-bearing: the
// generic SIMD kernel folds into dispatch's feature-enabled closure and the
// hot Vec string path folds into the writer loops.
#![allow(clippy::inline_always)]

use core::{mem::MaybeUninit, ptr};

#[cfg(target_arch = "aarch64")]
use fearless_simd::Neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use fearless_simd::WasmSimd128;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Avx2, Avx512, Sse2, Sse4_2};
use fearless_simd::{Level, Simd, prelude::*, u8x16};

use crate::value::{MAX_DEPTH, Map, Value};

/// Per-byte escape classification for string contents.
///
/// - `0`: pass the byte through raw (everything `>= 0x20`, which covers all multi-byte UTF-8
///   sequences and U+2028/U+2029);
/// - `1..=7`: index into [`SHORT_ESCAPES`] (`\"` `\\` `\b` `\t` `\n` `\f` `\r`);
/// - `8`: other C0 control, emitted as `\u00XX`.
static ESCAPE: [u8; 256] = build_escape_table();

/// Escape characters for classes `1..=7`: quote, backslash, b, t, n, f, r.
/// Index 0 is unused padding so class numbers index directly.
const SHORT_ESCAPES: [u8; 8] = *b"\x00\"\\btnfr";

/// Hex digits for `\u00XX` escapes.
const HEX: [u8; 16] = *b"0123456789abcdef";

/// Per-byte escape output. Bytes `0..len` hold the escaped form (the raw byte
/// for class 0), byte 7 holds `len`. [`escape_byte`] stores the whole word
/// with one unaligned write, so the caller reserves 8 bytes of slack.
static ESCAPE_SEQ: [u64; 256] = build_escape_seq();

const fn build_escape_seq() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut idx = 0usize;
    let mut byte = 0u8;
    loop {
        let class = ESCAPE[idx];
        let mut bytes = [0u8; 8];
        let len: u8 = if class == 0 {
            bytes[0] = byte;
            1
        } else if class == CLASS_UNICODE {
            bytes[0] = b'\\';
            bytes[1] = b'u';
            bytes[2] = b'0';
            bytes[3] = b'0';
            bytes[4] = HEX[idx >> 4];
            bytes[5] = HEX[idx & 0x0f];
            6
        } else {
            bytes[0] = b'\\';
            bytes[1] = SHORT_ESCAPES[class as usize];
            2
        };
        bytes[7] = len;
        table[idx] = u64::from_le_bytes(bytes);
        if idx == 255 {
            break table;
        }
        idx += 1;
        byte = byte.wrapping_add(1);
    }
}

/// Class of an arbitrary C0 control byte that has no short escape.
const CLASS_UNICODE: u8 = 8;

/// Output bytes each escape class adds on top of the input byte it
/// replaces: 0 for passthrough, 1 for the two-byte short escapes, 5 for
/// the six-byte `\u00XX` form. [`escaped_len`] sizes its exact reserve
/// with this table.
const ESCAPE_EXPANSION: [usize; 9] = [0, 1, 1, 1, 1, 1, 1, 1, 5];

/// Indent run for pretty mode: two spaces per level, covering every nesting
/// depth the parser accepts ([`MAX_DEPTH`]); deeper hand-built indentation
/// falls back to writing the remainder byte by byte.
const SPACE_CACHE: [u8; 2 * MAX_DEPTH] = [b' '; 2 * MAX_DEPTH];

const fn build_escape_table() -> [u8; 256] {
    let mut table = [0; 256];
    table[b'"' as usize] = 1;
    table[b'\\' as usize] = 2;
    table[0x08] = 3; // \b
    table[b'\t' as usize] = 4;
    table[b'\n' as usize] = 5;
    table[0x0c] = 6; // \f
    table[b'\r' as usize] = 7;
    let mut byte = 0usize;
    while byte < 0x20 {
        if table[byte] == 0 {
            table[byte] = CLASS_UNICODE;
        }
        byte += 1;
    }
    table
}

/// Output target of [`Writer`]: an owned buffer (DOM and serde entry points)
/// or a streaming formatter adapter (the `Display` impl).
trait Sink {
    fn push(&mut self, byte: u8);

    fn extend(&mut self, bytes: &[u8]);

    /// Write `sep` followed by `bytes`. Sinks with a cursor fuse both into
    /// one reserved write; the default keeps the two-step behavior.
    #[inline]
    fn extend_separated(&mut self, sep: u8, bytes: &[u8]) {
        self.push(sep);
        self.extend(bytes);
    }

    /// Write `sep` followed by a single byte. Sinks with a cursor fuse both
    /// into one reserved write; the default keeps the two-step behavior.
    #[inline]
    fn push_separated(&mut self, sep: u8, byte: u8) {
        self.push(sep);
        self.push(byte);
    }

    /// Write a single byte into the slack reserved by the immediately
    /// preceding [`Sink::write_key`] or [`Sink::write_key_separated`] call.
    /// Sinks without reserved slack keep the checked `push` behavior.
    #[inline]
    fn push_after_key(&mut self, byte: u8) {
        self.push(byte);
    }

    /// Write `bytes` (at most 5) into the slack reserved by the immediately
    /// preceding [`Sink::write_key`] or [`Sink::write_key_separated`] call.
    /// Sinks without reserved slack keep the checked `extend` behavior.
    #[inline]
    fn extend_after_key(&mut self, bytes: &[u8]) {
        self.extend(bytes);
    }

    /// Write the bytes of a formatted finite f64 (at most 24 bytes). Sinks
    /// that know the bound skip their longer-slice copy branches.
    #[inline]
    fn extend_float(&mut self, bytes: &[u8]) {
        self.extend(bytes);
    }

    /// Write a signed integer in decimal. Sinks with a formatted-value memo
    /// reuse repeated digits.
    #[inline]
    fn extend_i64(&mut self, value: i64) {
        let mut buffer = itoa::Buffer::new();
        self.extend(buffer.format(value).as_bytes());
    }

    /// Write an unsigned integer in decimal.
    #[inline]
    fn extend_u64(&mut self, value: u64) {
        let mut buffer = itoa::Buffer::new();
        self.extend(buffer.format(value).as_bytes());
    }

    /// Write `bytes` as a quoted, escaped string. Returns `false` when the
    /// sink cannot write directly; the caller then appends through `push` and
    /// `extend`.
    fn write_string(&mut self, bytes: &[u8]) -> bool {
        let _ = bytes;
        false
    }

    /// Write `sep`, `bytes` and `close`. Sinks with a cursor fuse all three
    /// into one reserved write; the default keeps the three-step behavior.
    #[inline]
    fn extend_separated_closed(&mut self, sep: u8, bytes: &[u8], close: u8) {
        self.extend_separated(sep, bytes);
        self.push(close);
    }

    /// Write `sep`, `open` and `bytes`. Sinks with a cursor fuse all three
    /// into one reserved write; the default keeps the three-step behavior.
    #[inline]
    fn extend_separated_opened(&mut self, sep: u8, open: u8, bytes: &[u8]) {
        self.push(sep);
        self.push(open);
        self.extend(bytes);
    }

    /// Write `sep`, `open`, `first`, `sep2`, `second` and `close`. Sinks with
    /// a cursor fuse all six into one reserved write; the default keeps the
    /// step-by-step behavior.
    #[inline]
    fn extend_separated_pair(
        &mut self,
        sep: u8,
        open: u8,
        first: &[u8],
        sep2: u8,
        second: &[u8],
        close: u8,
    ) {
        self.push(sep);
        self.push(open);
        self.extend(first);
        self.push(sep2);
        self.extend(second);
        self.push(close);
    }

    /// Write `sep` followed by `bytes` as a quoted, escaped string. Returns
    /// `false` when the sink cannot write directly; the caller then writes
    /// `sep` and the string separately.
    fn write_string_separated(&mut self, sep: u8, bytes: &[u8]) -> bool {
        let _ = (sep, bytes);
        false
    }

    /// Write an object key as a quoted, escaped string followed by the compact
    /// `:` separator. Returns `false` when the sink cannot write directly; the
    /// caller then writes the key and separator separately.
    fn write_key(&mut self, bytes: &[u8]) -> bool {
        let _ = bytes;
        false
    }

    /// Write `sep` followed by an object key and its `:` separator. Returns
    /// `false` when the sink cannot write directly; the caller then writes
    /// `sep`, the key and the separator separately.
    fn write_key_separated(&mut self, sep: u8, bytes: &[u8]) -> bool {
        let _ = (sep, bytes);
        false
    }

    /// Write an opening container byte followed by an object key and its `:`
    /// separator. Returns `false` when the sink cannot write directly; the
    /// caller then writes the opener and the key separately.
    #[cfg(feature = "serde")]
    fn write_key_opened(&mut self, open: u8, bytes: &[u8]) -> bool {
        let _ = (open, bytes);
        false
    }
}

/// Owned byte buffer written through a cursor into the allocation's spare
/// capacity. Per-token writes advance the cursor without reloading the `Vec`
/// length; the length is committed only when the buffer grows or is extracted.
struct VecSink {
    buf: Vec<u8>,
    /// Next write position inside `buf`'s allocation.
    ptr: *mut u8,
    /// One past the end of `buf`'s allocation.
    end: *mut u8,
    /// Clean-string kernel selected once for the current CPU.
    clean: CleanFn,
    /// Formatted integers written so far, indexed by the value's low bits.
    int_cache: IntCache,
}

/// Direct-mapped memo of formatted unsigned and non-negative decimal digits
/// for the owned sink.
///
/// Documents that reference repeated identifiers format the same integer
/// many times; once a value is seen twice its digits are cached and later
/// occurrences copy them instead of running the integer formatter again.
const INT_CACHE_LEN: usize = 512;
/// Low-bit slot mask matching `INT_CACHE_LEN - 1`.
const INT_CACHE_MASK: u64 = INT_CACHE_LEN as u64 - 1;

/// Slot length marking a value that has been seen once but has no cached
/// digits yet.
const INT_SEEN_ONLY: u8 = u8::MAX;

/// Cached digit bytes per slot. Longer decimal values keep the seen-only
/// state and format on every occurrence.
const INT_CACHE_DIGITS: usize = 16;

struct IntCache {
    /// `0` is empty, [`INT_SEEN_ONLY`] is seen once, and `1..=16` is the
    /// cached digit count.
    lens: [u8; INT_CACHE_LEN],
    keys: [MaybeUninit<u64>; INT_CACHE_LEN],
    digits: [[MaybeUninit<u8>; INT_CACHE_DIGITS]; INT_CACHE_LEN],
}

impl IntCache {
    fn new() -> Self {
        Self {
            lens: [0; INT_CACHE_LEN],
            keys: [MaybeUninit::uninit(); INT_CACHE_LEN],
            digits: [[MaybeUninit::uninit(); INT_CACHE_DIGITS]; INT_CACHE_LEN],
        }
    }
}

/// Sequential identifiers spread across the low table bits; only the low
/// nine bits select the slot, keeping the lookup to one mask.
#[inline(always)]
fn int_cache_slot(value: u64) -> usize {
    usize::try_from(value & INT_CACHE_MASK).unwrap_or(0)
}

impl VecSink {
    fn new(capacity: usize, clean: CleanFn) -> Self {
        let mut buf = Vec::with_capacity(capacity);
        let ptr: *mut u8 = buf.as_mut_ptr();
        // SAFETY: `ptr` is the allocation start and `capacity` stays in bounds.
        let end = unsafe { ptr.add(buf.capacity()) };
        Self {
            buf,
            ptr,
            end,
            clean,
            int_cache: IntCache::new(),
        }
    }

    /// Write the decimal digits of `value`. A cached formatting of the same
    /// value is copied directly; other values fall back to the out-of-line
    /// formatter.
    #[inline(always)]
    fn write_u64(&mut self, value: u64) {
        let slot = int_cache_slot(value);
        let len = self.int_cache.lens[slot];
        if len != 0 && len != INT_SEEN_ONLY {
            // SAFETY: non-empty slots always store a key.
            if unsafe { self.int_cache.keys[slot].assume_init() } == value {
                let digits = usize::from(len);
                // The cached digits occupy a full 16-byte slot; the bytes
                // past `digits` land in the output's slack and are either
                // overwritten later or excluded from the committed length.
                if self.remaining() < INT_CACHE_DIGITS {
                    self.grow(INT_CACHE_DIGITS);
                }
                let src = self.int_cache.digits[slot].as_ptr().cast::<u8>();
                // SAFETY: cached slots have all 16 bytes initialized (digits
                // then space padding), `grow` only reallocates the output
                // vector, and the cursor has room for 16 bytes.
                unsafe {
                    let head = src.cast::<u64>().read_unaligned();
                    let tail = src.add(8).cast::<u64>().read_unaligned();
                    self.ptr.cast::<u64>().write_unaligned(head);
                    self.ptr.add(8).cast::<u64>().write_unaligned(tail);
                    self.ptr = self.ptr.add(digits);
                }
                return;
            }
        }
        self.write_u64_miss(value);
    }

    /// Out-of-line formatting and memo update for [`VecSink::write_u64`]
    /// misses. The second sighting of a value stores its digits for reuse.
    #[inline(never)]
    fn write_u64_miss(&mut self, value: u64) {
        let slot = int_cache_slot(value);
        let cache_digits = self.int_cache.lens[slot] == INT_SEEN_ONLY
            // SAFETY: the seen-only state always stored a key.
            && unsafe { self.int_cache.keys[slot].assume_init() } == value;
        self.int_cache.keys[slot].write(value);
        if !cache_digits {
            self.int_cache.lens[slot] = INT_SEEN_ONLY;
        }
        let mut buffer = itoa::Buffer::new();
        let bytes = buffer.format(value).as_bytes();
        self.extend(bytes);
        if cache_digits && bytes.len() <= INT_CACHE_DIGITS {
            self.int_cache.lens[slot] = u8::try_from(bytes.len()).unwrap_or(INT_SEEN_ONLY);
            // SAFETY: `bytes.len() <= INT_CACHE_DIGITS`, and the slot has room
            // for `INT_CACHE_DIGITS` bytes. Fill the whole slot with spaces
            // first so hit copies can read it without a length branch.
            unsafe {
                let dst = self.int_cache.digits[slot].as_mut_ptr().cast::<u8>();
                dst.cast::<u64>().write_unaligned(0x2020_2020_2020_2020);
                dst.add(8)
                    .cast::<u64>()
                    .write_unaligned(0x2020_2020_2020_2020);
                copy_bytes(dst, bytes);
            }
        }
    }

    /// Format a negative `i64` through the uncached path. Kept out of line so
    /// the memoized non-negative arms stay small in the writer loops.
    #[inline(never)]
    fn write_i64_uncached(&mut self, value: i64) {
        let mut buffer = itoa::Buffer::new();
        self.extend(buffer.format(value).as_bytes());
    }

    /// Write a signed integer: non-negative values share the unsigned memo,
    /// negative values format through the uncached path.
    #[inline(always)]
    fn write_i64(&mut self, value: i64) {
        if value >= 0 {
            self.write_u64(value.cast_unsigned());
        } else {
            self.write_i64_uncached(value);
        }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.end.addr() - self.ptr.addr()
    }

    /// Sync the written prefix into `buf.len()` and grow the allocation.
    #[cold]
    fn grow(&mut self, additional: usize) {
        let base = self.buf.as_mut_ptr();
        // SAFETY: `ptr` lies inside the allocation and every byte before it
        // was written by the cursor.
        let written = self.ptr.addr() - base.addr();
        // SAFETY: `buf[..written]` is initialized.
        unsafe { self.buf.set_len(written) };
        self.buf.reserve(additional);
        let base = self.buf.as_mut_ptr();
        // SAFETY: `written` bytes were preserved and `capacity` is the new end.
        unsafe {
            self.ptr = base.add(written);
            self.end = base.add(self.buf.capacity());
        }
    }

    /// Reload the cursor and end pointers after a `Vec` operation moved them.
    #[cold]
    fn reload_cursor(&mut self) {
        let base = self.buf.as_mut_ptr();
        let len = self.buf.len();
        // SAFETY: `[..len]` is initialized and `capacity` bounds the end.
        unsafe {
            self.ptr = base.add(len);
            self.end = base.add(self.buf.capacity());
        }
    }

    /// Commit the cursor as the `Vec` length and reload it after an append
    /// through the `Vec` API.
    #[cold]
    fn write_dirty_append(&mut self, bytes: &[u8]) {
        let base = self.buf.as_mut_ptr();
        // SAFETY: `ptr` lies inside the allocation and every byte before it
        // was written by the cursor.
        let start = self.ptr.addr() - base.addr();
        // SAFETY: `buf[..start]` is initialized.
        unsafe { self.buf.set_len(start) };
        write_escaped_append(&mut self.buf, bytes);
        // Keep slack for the colon and a following container opener or short
        // literal so `push_after_key` / `extend_after_key` stay sound after
        // the overflow fallback.
        self.buf.reserve(7);
        self.reload_cursor();
    }

    /// Route a dirty string to the compact short-suffix writer or the general
    /// path.
    #[inline(always)]
    fn write_dirty_dispatch(&mut self, bytes: &[u8], prefix: usize) {
        let len = bytes.len();
        if len <= ESCAPE_DIRECT_MAX && len - prefix < 32 {
            self.write_dirty_short(bytes, prefix);
        } else {
            self.write_dirty(bytes, prefix);
        }
    }

    /// Escape a dirty string whose suffix after `prefix` is shorter than one
    /// SWAR word and whose length fits the direct worst-case reservation.
    #[cold]
    fn write_dirty_short(&mut self, bytes: &[u8], prefix: usize) {
        let len = bytes.len();
        // The extra 8 bytes cover the full-word stores of `escape_byte`.
        let need = prefix + (len - prefix) * 6 + 2 + 8;
        let p = self.ptr;
        if self.end.addr() - p.addr() < need {
            self.write_dirty_short_grow(bytes, prefix, need);
            return;
        }
        // SAFETY: the cursor has room for the worst-case `need` bytes.
        unsafe {
            let w = escape_short_suffix(p.add(1 + prefix), bytes, prefix);
            *w = b'"';
            self.ptr = w.add(1);
        }
    }

    /// Grow fallback for [`write_dirty_short`], kept out of line so the fast
    /// path does not preserve locals across a grow call.
    #[cold]
    #[inline(never)]
    fn write_dirty_short_grow(&mut self, bytes: &[u8], prefix: usize, need: usize) {
        self.grow(need);
        let p = self.ptr;
        // SAFETY: the grown allocation has room for `need` bytes; the scan's
        // speculative quote and clean prefix were lost when growth moved the
        // allocation.
        unsafe {
            *p = b'"';
            if prefix != 0 {
                copy_bytes(p.add(1), &bytes[..prefix]);
            }
            let w = escape_short_suffix(p.add(1 + prefix), bytes, prefix);
            *w = b'"';
            self.ptr = w.add(1);
        }
    }

    /// Escape a dirty string that needs the exact-size reservation or the
    /// SWAR tail path. The opening quote and `prefix` clean bytes were already
    /// speculatively written at the cursor by the caller.
    #[cold]
    fn write_dirty(&mut self, bytes: &[u8], prefix: usize) {
        let len = bytes.len();
        // The extra 8 bytes cover the full-word stores of `escape_byte`.
        let need = if len <= ESCAPE_DIRECT_MAX {
            prefix + (len - prefix) * 6 + 2 + 8
        } else {
            // Long dirty strings size the exact remaining output. A string
            // whose escaped length would overflow falls back to the append
            // path.
            let Some(need) = escaped_len(&bytes[prefix..])
                .and_then(|n| n.checked_add(prefix))
                .and_then(|n| n.checked_add(8))
            else {
                self.write_dirty_append(bytes);
                return;
            };
            need
        };
        let mut p = self.ptr;
        if self.end.addr() - p.addr() < need {
            self.grow(need);
            p = self.ptr;
            // SAFETY: the scan's speculative quote and clean prefix were lost
            // when growth moved the allocation; write them again.
            unsafe {
                *p = b'"';
                if prefix != 0 {
                    copy_bytes(p.add(1), &bytes[..prefix]);
                }
            }
        }
        // SAFETY: the cursor has room for the worst-case `need` bytes.
        unsafe {
            // The scan stopped at a dirty suffix: short suffixes escape
            // faster byte-wise than through the SWAR pre-scan.
            let start = p.add(1 + prefix);
            let w = if len - prefix < 32 {
                escape_short_suffix(start, bytes, prefix)
            } else {
                escape_tail(start, bytes, prefix, self.clean)
            };
            *w = b'"';
            self.ptr = w.add(1);
        }
    }

    #[inline]
    fn push(&mut self, byte: u8) {
        if self.ptr == self.end {
            self.grow(1);
        }
        // SAFETY: `ptr` has room for one byte after the check above.
        unsafe {
            *self.ptr = byte;
            self.ptr = self.ptr.add(1);
        }
    }

    #[inline]
    fn extend(&mut self, bytes: &[u8]) {
        let len = bytes.len();
        if self.remaining() < len {
            self.grow(len);
        }
        // SAFETY: the check above guarantees room for `bytes.len()` bytes,
        // and `bytes` cannot overlap the buffer's allocation.
        unsafe {
            copy_bytes(self.ptr, bytes);
            self.ptr = self.ptr.add(len);
        }
    }

    /// `bytes` comes from `zmij::Buffer::format_finite`, whose output fits the
    /// 24-byte buffer.
    #[inline]
    fn extend_float(&mut self, bytes: &[u8]) {
        let len = bytes.len();
        debug_assert!(len <= 24);
        if self.remaining() < len {
            self.grow(len);
        }
        // SAFETY: the check above guarantees room for `bytes.len()` bytes,
        // `bytes` cannot overlap the allocation, and `len <= 24`.
        unsafe {
            copy_bytes_up_to_24(self.ptr, bytes);
            self.ptr = self.ptr.add(len);
        }
    }

    #[inline]
    fn extend_separated(&mut self, sep: u8, bytes: &[u8]) {
        let len = bytes.len() + 1;
        if self.remaining() < len {
            self.grow(len);
        }
        // SAFETY: the check above guarantees room for the separator and
        // `bytes.len()` bytes, and `bytes` cannot overlap the allocation.
        unsafe {
            *self.ptr = sep;
            copy_bytes(self.ptr.add(1), bytes);
            self.ptr = self.ptr.add(len);
        }
    }

    #[inline]
    fn push_separated(&mut self, sep: u8, byte: u8) {
        if self.remaining() < 2 {
            self.grow(2);
        }
        // SAFETY: the check above guarantees room for both bytes.
        unsafe {
            *self.ptr = sep;
            *self.ptr.add(1) = byte;
            self.ptr = self.ptr.add(2);
        }
    }

    #[inline]
    fn extend_separated_closed(&mut self, sep: u8, bytes: &[u8], close: u8) {
        let len = bytes.len() + 2;
        if self.remaining() < len {
            self.grow(len);
        }
        // SAFETY: the check above guarantees room for the separator, `bytes`
        // and the closing byte, and `bytes` cannot overlap the allocation.
        unsafe {
            *self.ptr = sep;
            copy_bytes(self.ptr.add(1), bytes);
            *self.ptr.add(len - 1) = close;
            self.ptr = self.ptr.add(len);
        }
    }

    #[inline]
    fn extend_separated_opened(&mut self, sep: u8, open: u8, bytes: &[u8]) {
        let len = bytes.len() + 2;
        if self.remaining() < len {
            self.grow(len);
        }
        // SAFETY: the check above guarantees room for the separator, the
        // opening byte and `bytes`, and `bytes` cannot overlap the allocation.
        unsafe {
            *self.ptr = sep;
            *self.ptr.add(1) = open;
            copy_bytes(self.ptr.add(2), bytes);
            self.ptr = self.ptr.add(len);
        }
    }

    #[inline]
    fn extend_separated_pair(
        &mut self,
        sep: u8,
        open: u8,
        first: &[u8],
        sep2: u8,
        second: &[u8],
        close: u8,
    ) {
        let len = first.len() + second.len() + 4;
        if self.remaining() < len {
            self.grow(len);
        }
        debug_assert!(first.len() <= 24 && second.len() <= 24);
        // SAFETY: the check above guarantees room for the four separators and
        // both slices, which cannot overlap the allocation; the caller passes
        // formatted finite f64 values, which fit zmij's 24-byte buffer.
        unsafe {
            *self.ptr = sep;
            *self.ptr.add(1) = open;
            copy_bytes_up_to_24(self.ptr.add(2), first);
            *self.ptr.add(2 + first.len()) = sep2;
            copy_bytes_up_to_24(self.ptr.add(3 + first.len()), second);
            *self.ptr.add(len - 1) = close;
            self.ptr = self.ptr.add(len);
        }
    }

    #[inline(always)]
    fn push_after_key(&mut self, byte: u8) {
        // SAFETY: `write_key` / `write_key_separated` reserved `len + 10`
        // (`len + 11` with a leading separator) bytes and advanced by at most
        // `len + 4`, and the dirty path leaves the same slack; at least 7
        // bytes remain for this opening byte.
        unsafe {
            *self.ptr = byte;
            self.ptr = self.ptr.add(1);
        }
    }

    #[inline(always)]
    fn extend_after_key(&mut self, bytes: &[u8]) {
        debug_assert!(bytes.len() <= 5);
        // SAFETY: the key write leaves at least 6 spare bytes after its
        // separator, and `bytes` is one of the short literal spellings.
        unsafe {
            copy_bytes(self.ptr, bytes);
            self.ptr = self.ptr.add(bytes.len());
        }
    }

    /// Step the cursor back over the byte most recently written to this sink.
    ///
    /// # Safety
    ///
    /// The sink must have written at least one byte and must not have grown
    /// or reloaded the cursor since that write.
    #[cfg(feature = "serde")]
    #[inline(always)]
    unsafe fn pop_last_written(&mut self) {
        // SAFETY: the caller guarantees the cursor is past the allocation
        // start and the byte at `ptr - 1` was written by the sink.
        unsafe {
            self.ptr = self.ptr.sub(1);
        }
    }

    /// Write a quoted, possibly escaped string at the cursor. The caller must
    /// have reserved at least `bytes.len() + 9` free bytes.
    #[inline(always)]
    fn write_string_reserved(&mut self, bytes: &[u8]) {
        let len = bytes.len();
        // SAFETY: the caller reserved room for the clean write and the dirty
        // helper overwrites from the cursor onwards.
        let prefix = unsafe {
            *self.ptr = b'"';
            try_copy_clean(self.ptr.add(1), bytes, self.clean)
        };
        if prefix == CLEAN_STRING {
            // SAFETY: `try_copy_clean` initialized the string bytes; the
            // reserved byte after them holds the closing quote.
            unsafe {
                *self.ptr.add(len + 1) = b'"';
                self.ptr = self.ptr.add(len + 2);
            }
            return;
        }
        self.write_dirty_dispatch(bytes, prefix);
    }

    /// Write `sep` followed by a quoted, possibly escaped string at the
    /// cursor. The caller must have reserved at least `bytes.len() + 10` free
    /// bytes.
    #[inline(always)]
    fn write_string_separated_reserved(&mut self, sep: u8, bytes: &[u8]) {
        let len = bytes.len();
        let p = self.ptr;
        // SAFETY: the reservation covers the separator, the clean string and
        // the tail slack; the dirty helper overwrites from the quote onwards.
        unsafe {
            p.cast::<[u8; 2]>().write_unaligned([sep, b'"']);
            let quote = p.add(1);
            let prefix = try_copy_clean(p.add(2), bytes, self.clean);
            if prefix == CLEAN_STRING {
                *quote.add(len + 1) = b'"';
                self.ptr = quote.add(len + 2);
            } else {
                self.ptr = quote;
                self.write_dirty_dispatch(bytes, prefix);
            }
        }
    }

    /// Write an object key and its `:` separator at the cursor. The caller
    /// must have reserved at least `bytes.len() + 10` free bytes.
    #[inline(always)]
    fn write_key_reserved(&mut self, bytes: &[u8]) {
        let len = bytes.len();
        // SAFETY: the caller reserved room for the clean write below; the
        // dirty helper overwrites from the cursor and leaves enough slack for
        // the `:` separator.
        let prefix = unsafe {
            *self.ptr = b'"';
            try_copy_clean(self.ptr.add(1), bytes, self.clean)
        };
        if prefix == CLEAN_STRING {
            // SAFETY: `try_copy_clean` initialized the key bytes; the reserved
            // bytes after them hold the closing quote and the `:` separator as
            // one unaligned word.
            unsafe {
                self.ptr
                    .add(len + 1)
                    .cast::<[u8; 2]>()
                    .write_unaligned(*b"\":");
                self.ptr = self.ptr.add(len + 3);
            }
            return;
        }
        self.write_dirty_dispatch(bytes, prefix);
        // SAFETY: the dirty writers reserve 8 bytes past the closing quote.
        unsafe {
            *self.ptr = b':';
            self.ptr = self.ptr.add(1);
        }
    }

    /// Write `sep` followed by an object key and its `:` separator at the
    /// cursor. The caller must have reserved at least `bytes.len() + 11` free
    /// bytes.
    #[inline(always)]
    fn write_key_separated_reserved(&mut self, sep: u8, bytes: &[u8]) {
        let len = bytes.len();
        let p = self.ptr;
        // SAFETY: the reservation covers the separator, the clean key and
        // its `:` plus the tail slack; the dirty helper overwrites from the
        // quote onwards and leaves enough slack for the `:`.
        unsafe {
            p.cast::<[u8; 2]>().write_unaligned([sep, b'"']);
            let quote = p.add(1);
            let prefix = try_copy_clean(p.add(2), bytes, self.clean);
            if prefix == CLEAN_STRING {
                // The closing quote and `:` are adjacent in the reserved
                // slack; write both with one unaligned word store.
                quote
                    .add(len + 1)
                    .cast::<[u8; 2]>()
                    .write_unaligned(*b"\":");
                self.ptr = quote.add(len + 3);
            } else {
                self.ptr = quote;
                self.write_dirty_dispatch(bytes, prefix);
                *self.ptr = b':';
                self.ptr = self.ptr.add(1);
            }
        }
    }

    /// Write an opening container byte followed by an object key and its `:`
    /// separator at the cursor. The caller must have reserved at least
    /// `bytes.len() + 11` free bytes.
    #[cfg(feature = "serde")]
    #[inline(always)]
    fn write_key_opened_reserved(&mut self, open: u8, bytes: &[u8]) {
        self.write_key_separated_reserved(open, bytes);
    }

    fn into_vec(mut self) -> Vec<u8> {
        let base = self.buf.as_mut_ptr();
        // SAFETY: every byte up to `ptr` was written by the cursor.
        let len = self.ptr.addr() - base.addr();
        // SAFETY: `buf[..len]` is initialized.
        unsafe { self.buf.set_len(len) };
        self.buf
    }
}

impl Sink for VecSink {
    #[inline]
    fn push(&mut self, byte: u8) {
        Self::push(self, byte);
    }

    #[inline]
    fn extend(&mut self, bytes: &[u8]) {
        Self::extend(self, bytes);
    }

    #[inline]
    fn extend_separated(&mut self, sep: u8, bytes: &[u8]) {
        Self::extend_separated(self, sep, bytes);
    }

    #[inline]
    fn push_separated(&mut self, sep: u8, byte: u8) {
        Self::push_separated(self, sep, byte);
    }

    #[inline]
    fn extend_separated_closed(&mut self, sep: u8, bytes: &[u8], close: u8) {
        Self::extend_separated_closed(self, sep, bytes, close);
    }

    #[inline]
    fn extend_separated_opened(&mut self, sep: u8, open: u8, bytes: &[u8]) {
        Self::extend_separated_opened(self, sep, open, bytes);
    }

    #[inline]
    fn extend_separated_pair(
        &mut self,
        sep: u8,
        open: u8,
        first: &[u8],
        sep2: u8,
        second: &[u8],
        close: u8,
    ) {
        Self::extend_separated_pair(self, sep, open, first, sep2, second, close);
    }

    #[inline]
    fn push_after_key(&mut self, byte: u8) {
        Self::push_after_key(self, byte);
    }

    #[inline]
    fn extend_after_key(&mut self, bytes: &[u8]) {
        Self::extend_after_key(self, bytes);
    }

    #[inline]
    fn extend_float(&mut self, bytes: &[u8]) {
        Self::extend_float(self, bytes);
    }

    #[inline(always)]
    fn extend_i64(&mut self, value: i64) {
        self.write_i64(value);
    }

    #[inline(always)]
    fn extend_u64(&mut self, value: u64) {
        self.write_u64(value);
    }

    #[inline(always)]
    fn write_string(&mut self, bytes: &[u8]) -> bool {
        // Quote, clean form and the padded tail word the short-string scan
        // may store after the quote.
        let need = bytes.len() + 9;
        if self.remaining() < need {
            self.grow(need);
        }
        self.write_string_reserved(bytes);
        true
    }

    #[inline(always)]
    fn write_string_separated(&mut self, sep: u8, bytes: &[u8]) -> bool {
        // `sep` plus the quoted string and its padded tail word.
        let need = bytes.len() + 10;
        if self.remaining() < need {
            self.grow(need);
        }
        self.write_string_separated_reserved(sep, bytes);
        true
    }

    #[inline(always)]
    fn write_key(&mut self, bytes: &[u8]) -> bool {
        let len = bytes.len();
        // Clean key, closing quote and `:` plus one padded tail word.
        let need = len + 10;
        if self.remaining() < need {
            self.grow(need);
        }
        Self::write_key_reserved(self, bytes);
        true
    }

    #[inline(always)]
    fn write_key_separated(&mut self, sep: u8, bytes: &[u8]) -> bool {
        let len = bytes.len();
        // `sep` in front of the clean key, closing quote and `:` plus one
        // padded tail word.
        let need = len + 11;
        if self.remaining() < need {
            self.grow(need);
        }
        self.write_key_separated_reserved(sep, bytes);
        true
    }

    #[cfg(feature = "serde")]
    #[inline(always)]
    fn write_key_opened(&mut self, open: u8, bytes: &[u8]) -> bool {
        let len = bytes.len();
        // `open` in front of the clean key, closing quote and `:` plus one
        // padded tail word.
        let need = len + 11;
        if self.remaining() < need {
            self.grow(need);
        }
        Self::write_key_opened_reserved(self, open, bytes);
        true
    }
}

/// Minimal sink for the overflow fallback of [`VecSink::write_dirty_append`],
/// which already holds a committed `Vec`.
impl Sink for Vec<u8> {
    fn push(&mut self, byte: u8) {
        Vec::push(self, byte);
    }

    fn extend(&mut self, bytes: &[u8]) {
        Vec::extend_from_slice(self, bytes);
    }

    fn extend_separated(&mut self, sep: u8, bytes: &[u8]) {
        Vec::push(self, sep);
        Vec::extend_from_slice(self, bytes);
    }
}

/// Return value of the clean string scan when no byte needs escaping.
const CLEAN_STRING: usize = usize::MAX;

impl<S: Sink + ?Sized> Sink for &mut S {
    #[inline]
    fn push(&mut self, byte: u8) {
        (**self).push(byte);
    }

    #[inline]
    fn extend(&mut self, bytes: &[u8]) {
        (**self).extend(bytes);
    }

    #[inline]
    fn extend_separated(&mut self, sep: u8, bytes: &[u8]) {
        (**self).extend_separated(sep, bytes);
    }

    #[inline]
    fn push_separated(&mut self, sep: u8, byte: u8) {
        (**self).push_separated(sep, byte);
    }

    #[inline]
    fn extend_separated_closed(&mut self, sep: u8, bytes: &[u8], close: u8) {
        (**self).extend_separated_closed(sep, bytes, close);
    }

    #[inline]
    fn extend_separated_opened(&mut self, sep: u8, open: u8, bytes: &[u8]) {
        (**self).extend_separated_opened(sep, open, bytes);
    }

    #[inline]
    fn extend_separated_pair(
        &mut self,
        sep: u8,
        open: u8,
        first: &[u8],
        sep2: u8,
        second: &[u8],
        close: u8,
    ) {
        (**self).extend_separated_pair(sep, open, first, sep2, second, close);
    }

    #[inline]
    fn push_after_key(&mut self, byte: u8) {
        (**self).push_after_key(byte);
    }

    #[inline]
    fn extend_after_key(&mut self, bytes: &[u8]) {
        (**self).extend_after_key(bytes);
    }

    #[inline]
    fn extend_float(&mut self, bytes: &[u8]) {
        (**self).extend_float(bytes);
    }

    #[inline]
    fn extend_i64(&mut self, value: i64) {
        (**self).extend_i64(value);
    }

    #[inline]
    fn extend_u64(&mut self, value: u64) {
        (**self).extend_u64(value);
    }

    #[inline]
    fn write_string(&mut self, bytes: &[u8]) -> bool {
        (**self).write_string(bytes)
    }

    #[inline]
    fn write_string_separated(&mut self, sep: u8, bytes: &[u8]) -> bool {
        (**self).write_string_separated(sep, bytes)
    }

    #[inline]
    fn write_key(&mut self, bytes: &[u8]) -> bool {
        (**self).write_key(bytes)
    }

    #[inline]
    fn write_key_separated(&mut self, sep: u8, bytes: &[u8]) -> bool {
        (**self).write_key_separated(sep, bytes)
    }

    #[cfg(feature = "serde")]
    #[inline]
    fn write_key_opened(&mut self, open: u8, bytes: &[u8]) -> bool {
        (**self).write_key_opened(open, bytes)
    }
}

/// Growable output buffer. Growth is amortized through `Vec` doubling; the
/// writer never shrinks or reallocates per token.
///
/// Recursion depth follows the DOM. The parser caps nesting at
/// [`crate::MAX_DEPTH`], so parser-produced values cannot overflow the stack;
/// hand-built values deeper than that are the caller's responsibility (the
/// same holds for `Drop` and `PartialEq` on the DOM).
struct Writer<W: Sink = VecSink, const PRETTY: bool = false> {
    out: W,
    indent: usize,
}

impl<W: Sink, const PRETTY: bool> Writer<W, PRETTY> {
    #[inline(always)]
    fn write_value(&mut self, value: &Value<'_>) {
        if let Value::Object(members) = value {
            self.out.push(b'{');
            self.write_object_items(members);
            return;
        }
        match value {
            Value::Null => self.out.extend(b"null"),
            Value::Bool(true) => self.out.extend(b"true"),
            Value::Bool(false) => self.out.extend(b"false"),
            Value::I64(n) => {
                let mut buffer = itoa::Buffer::new();
                self.out.extend(buffer.format(*n).as_bytes());
            },
            Value::U64(n) => {
                let mut buffer = itoa::Buffer::new();
                self.out.extend(buffer.format(*n).as_bytes());
            },
            Value::F64(n) => self.write_f64(*n),
            Value::Str(s) => self.write_escaped(s.as_str()),
            Value::Array(items) => {
                self.out.push(b'[');
                self.write_array_items(items);
            },
            Value::Object(_) => unreachable!(),
        }
    }

    /// Write an array's items between the already-written brackets.
    fn write_array_items(&mut self, items: &[Value<'_>]) {
        if PRETTY {
            let mut first = true;
            for item in items {
                self.before_item(first);
                first = false;
                self.write_value(item);
            }
            self.after_items(first, b']');
        } else {
            let Some((first, rest)) = items.split_first() else {
                self.out.push(b']');
                return;
            };
            if let Value::F64(n) = first {
                self.write_f64(*n);
                let Some((last, middle)) = rest.split_last() else {
                    self.out.push(b']');
                    return;
                };
                for item in middle {
                    if let Value::F64(n) = item {
                        self.write_f64_separated(*n, b',');
                    } else {
                        self.out.push(b',');
                        self.write_value_outlined(item);
                    }
                }
                if let Value::F64(n) = last {
                    self.write_f64_separated_closed(*n, b',', b']');
                } else {
                    self.out.push(b',');
                    self.write_value_outlined(last);
                    self.out.push(b']');
                }
            } else {
                self.write_value(first);
                for item in rest {
                    if let Value::Object(members) = item {
                        self.out.push_separated(b',', b'{');
                        self.write_object_items(members);
                    } else {
                        match item {
                            Value::Array(sub) => {
                                if let [Value::F64(a), Value::F64(b)] = sub.as_slice() {
                                    self.write_f64_pair_separated(*a, *b);
                                } else {
                                    self.out.push_separated(b',', b'[');
                                    self.write_array_items(sub);
                                }
                            },
                            Value::Null => self.out.extend_separated(b',', b"null"),
                            Value::Bool(true) => self.out.extend_separated(b',', b"true"),
                            Value::Bool(false) => self.out.extend_separated(b',', b"false"),
                            Value::I64(n) => {
                                let mut buffer = itoa::Buffer::new();
                                self.out
                                    .extend_separated(b',', buffer.format(*n).as_bytes());
                            },
                            Value::U64(n) => {
                                let mut buffer = itoa::Buffer::new();
                                self.out
                                    .extend_separated(b',', buffer.format(*n).as_bytes());
                            },
                            Value::F64(n) => self.write_f64_separated(*n, b','),
                            Value::Str(s) => {
                                self.write_escaped_separated(s.as_str(), b',');
                            },
                            Value::Object(_) => unreachable!(),
                        }
                    }
                }
                self.out.push(b']');
            }
        }
    }

    /// Out-of-line [`write_value`] for the rare non-float element of an
    /// array that starts with a float; keeps the fast loop small.
    #[inline(never)]
    fn write_value_outlined(&mut self, value: &Value<'_>) {
        self.write_value(value);
    }

    /// [`write_value`] for a compact object value right after its key write:
    /// container openers go into the slack the key reserved for the `:`
    /// separator.
    #[inline(always)]
    fn write_object_value(&mut self, value: &Value<'_>) {
        if let Value::Object(members) = value {
            self.out.push_after_key(b'{');
            self.write_object_items(members);
            return;
        }
        match value {
            Value::Null => self.out.extend_after_key(b"null"),
            Value::Bool(true) => self.out.extend_after_key(b"true"),
            Value::Bool(false) => self.out.extend_after_key(b"false"),
            Value::I64(n) => self.out.extend_i64(*n),
            Value::U64(n) => self.out.extend_u64(*n),
            Value::F64(n) => self.write_f64(*n),
            Value::Str(s) => self.write_escaped(s.as_str()),
            Value::Array(items) => {
                if items.is_empty() {
                    self.out.extend_after_key(b"[]");
                } else {
                    self.out.push_after_key(b'[');
                    self.write_array_items(items);
                }
            },
            Value::Object(_) => unreachable!(),
        }
    }

    /// Write an object's entries between the already-written braces.
    fn write_object_items(&mut self, members: &Map<'_>) {
        if PRETTY {
            let mut first = true;
            for (key, item) in members {
                self.before_item(first);
                first = false;
                self.write_escaped(key.as_str());
                self.write_key_value_separator();
                self.write_value(item);
            }
            self.after_items(first, b'}');
        } else {
            let mut iter = members.iter();
            if let Some((key, item)) = iter.next() {
                if self.out.write_key(key.as_str().as_bytes()) {
                    self.write_object_value(item);
                } else {
                    self.write_escaped(key.as_str());
                    self.out.push(b':');
                    self.write_value(item);
                }
                for (key, item) in iter {
                    if self.out.write_key_separated(b',', key.as_str().as_bytes()) {
                        self.write_object_value(item);
                    } else {
                        self.out.push(b',');
                        self.write_escaped(key.as_str());
                        self.out.push(b':');
                        self.write_value(item);
                    }
                }
            }
            self.out.push(b'}');
        }
    }

    /// Emit the separator before a container item. The first item opens the
    /// indent level (pretty mode); later items get a comma. Shared by the DOM
    /// writer and the serde serializer so both produce identical bytes.
    /// Callers track firstness themselves (`first` is true until the first
    /// item is written).
    fn before_item(&mut self, first: bool) {
        if PRETTY {
            if first {
                self.indent += 1;
            } else {
                self.out.push(b',');
            }
            self.newline_indent();
        } else if !first {
            self.out.push(b',');
        }
    }

    /// Close a container after its items. Empty containers close inline
    /// (pretty mode emits no newline inside them).
    fn after_items(&mut self, first: bool, close: u8) {
        if PRETTY && !first {
            self.indent -= 1;
            self.newline_indent();
        }
        self.out.push(close);
    }

    /// `:` after a key, followed by a space in pretty mode.
    fn write_key_value_separator(&mut self) {
        self.out.push(b':');
        if PRETTY {
            self.out.push(b' ');
        }
    }

    /// Write an object key and the separator that follows it, in one reserved
    /// write on the compact path.
    fn write_key_with_separator(&mut self, key: &str) {
        if !PRETTY && self.out.write_key(key.as_bytes()) {
            return;
        }
        self.write_escaped(key);
        self.write_key_value_separator();
    }

    /// Write an opening container byte followed by an object key and its
    /// separator, fusing both into one reserved write on the compact path.
    #[cfg(feature = "serde")]
    fn write_key_opened_with_separator(&mut self, open: u8, key: &str) {
        if !PRETTY && self.out.write_key_opened(open, key.as_bytes()) {
            return;
        }
        self.out.push(open);
        self.write_key_with_separator(key);
    }

    /// Open an externally tagged variant wrapper: `{"name":` in compact mode,
    /// `{\n<indent>"name": ` in pretty mode. Closed by [`end_variant`].
    // Only the serde Serializer reaches these; the DOM path never emits
    // variants.
    #[cfg(feature = "serde")]
    fn begin_variant(&mut self, name: &str) {
        self.out.push(b'{');
        if PRETTY {
            self.indent += 1;
            self.newline_indent();
        }
        self.write_key_with_separator(name);
    }

    /// Close the wrapper opened by [`begin_variant`].
    #[cfg(feature = "serde")]
    fn end_variant(&mut self) {
        if PRETTY {
            self.indent -= 1;
            self.newline_indent();
        }
        self.out.push(b'}');
    }

    /// Newline plus two spaces per indent level. Only called from the pretty
    /// instantiation.
    fn newline_indent(&mut self) {
        self.out.push(b'\n');
        let width = 2 * self.indent;
        let cached = width.min(SPACE_CACHE.len());
        self.out.extend(&SPACE_CACHE[..cached]);
        for _ in 0..width - cached {
            self.out.push(b' ');
        }
    }

    /// Non-finite floats use the JSON5 literals; zmij only sees finite values
    /// because it would emit `NaN`/`inf` otherwise.
    #[inline(always)]
    fn write_f64(&mut self, n: f64) {
        if finite_f64(n) {
            let mut buffer = zmij::Buffer::new();
            self.out.extend_float(buffer.format_finite(n).as_bytes());
        } else {
            self.write_nonfinite(n);
        }
    }

    /// [`write_f64`] with a separator byte written together with the number.
    #[inline(always)]
    fn write_f64_separated(&mut self, n: f64, sep: u8) {
        if finite_f64(n) {
            let mut buffer = zmij::Buffer::new();
            self.out
                .extend_separated(sep, buffer.format_finite(n).as_bytes());
        } else {
            self.write_nonfinite_separated(n, sep);
        }
    }

    /// [`write_f64_separated`] with a closing bracket after the number.
    #[inline(always)]
    fn write_f64_separated_closed(&mut self, n: f64, sep: u8, close: u8) {
        if finite_f64(n) {
            let mut buffer = zmij::Buffer::new();
            self.out
                .extend_separated_closed(sep, buffer.format_finite(n).as_bytes(), close);
        } else {
            self.write_nonfinite_separated(n, sep);
            self.out.push(close);
        }
    }

    /// [`write_f64`] with `sep` and an opening bracket in front of the number.
    #[inline(always)]
    fn write_f64_separated_opened(&mut self, n: f64, sep: u8, open: u8) {
        if finite_f64(n) {
            let mut buffer = zmij::Buffer::new();
            self.out
                .extend_separated_opened(sep, open, buffer.format_finite(n).as_bytes());
        } else {
            self.out.push(sep);
            self.out.push(open);
            self.write_nonfinite(n);
        }
    }

    /// Write a two-float array body as `,open,a,sep,b]` in one reserved
    /// write. Non-finite values fall back to the individual writers.
    #[inline(always)]
    fn write_f64_pair_separated(&mut self, a: f64, b: f64) {
        if finite_f64(a) && finite_f64(b) {
            let mut buffer_a = zmij::Buffer::new();
            let first = buffer_a.format_finite(a).as_bytes();
            let mut buffer_b = zmij::Buffer::new();
            let second = buffer_b.format_finite(b).as_bytes();
            self.out
                .extend_separated_pair(b',', b'[', first, b',', second, b']');
        } else {
            self.write_f64_separated_opened(a, b',', b'[');
            self.write_f64_separated_closed(b, b',', b']');
        }
    }

    /// JSON5 spellings for NaN and the infinities; kept out of the finite
    /// float path.
    #[cold]
    fn write_nonfinite(&mut self, n: f64) {
        if n.is_nan() {
            self.out.extend(b"NaN");
        } else if n.is_sign_negative() {
            self.out.extend(b"-Infinity");
        } else {
            self.out.extend(b"Infinity");
        }
    }

    #[cold]
    fn write_nonfinite_separated(&mut self, n: f64, sep: u8) {
        if n.is_nan() {
            self.out.extend_separated(sep, b"NaN");
        } else if n.is_sign_negative() {
            self.out.extend_separated(sep, b"-Infinity");
        } else {
            self.out.extend_separated(sep, b"Infinity");
        }
    }

    /// Finite f32 values take zmij's f32 path: widening to f64 first would
    /// print the shortest f64 representation of the widened value (`0.1f32`
    /// as `0.10000000149011612`) instead of the shortest f32 one (`0.1`),
    /// diverging from serde_json. Non-finite values keep the f64 literal
    /// handling.
    #[cfg_attr(not(feature = "serde"), allow(dead_code))]
    #[inline]
    fn write_f32(&mut self, n: f32) {
        if n.abs() <= f32::MAX {
            let mut buffer = zmij::Buffer::new();
            self.out.extend(buffer.format_finite(n).as_bytes());
        } else {
            self.write_f64(f64::from(n));
        }
    }

    #[inline(always)]
    fn write_escaped(&mut self, s: &str) {
        let bytes = s.as_bytes();
        if self.out.write_string(bytes) {
            return;
        }
        // Streaming sinks keep a fixed-size buffer and append through the
        // checked push/extend path.
        if !needs_escape(bytes) {
            self.out.push(b'"');
            self.out.extend(bytes);
            self.out.push(b'"');
            return;
        }
        write_escaped_append(&mut self.out, bytes);
    }

    /// [`write_escaped`] with a leading separator written in the same reserved
    /// write as the opening quote. `sep` must be nonzero.
    #[inline(always)]
    fn write_escaped_separated(&mut self, s: &str, sep: u8) {
        if self.out.write_string_separated(sep, s.as_bytes()) {
            return;
        }
        self.out.push(sep);
        self.write_escaped(s);
    }
}

/// Copy `bytes` to `out` raw when they need no escaping.
///
/// Returns [`CLEAN_STRING`] with the raw bytes written; the caller writes the
/// quotes and any separator around them. Otherwise returns the number of
/// clean prefix bytes written and the caller continues escaping from there.
/// Dirty speculative bytes written past the prefix are overwritten by the
/// escape writer, which never shrinks the output.
///
/// # Safety
///
/// `out` must have room for `bytes.len().max(8)` bytes (the padded short
/// word).
#[inline(always)]
unsafe fn try_copy_clean(out: *mut u8, bytes: &[u8], simd_clean: CleanFn) -> usize {
    // SAFETY: the caller reserves room for every store below.
    unsafe {
        let len = bytes.len();
        if len < 8 {
            copy_clean_short(out, bytes)
        } else if len < SIMD_CLEAN_MIN {
            copy_clean_mid(out, bytes)
        } else {
            #[cfg(target_arch = "x86_64")]
            if len < 32 {
                return copy_clean_wide(out, bytes);
            }
            simd_clean(out, bytes)
        }
    }
}

/// Dangerous-byte bits of a 16-byte vector: bit `i` is set when lane `i` is
/// below `0x20` or is `"` or `\`. Baseline SSE2 scans all 16 lanes at once.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn dangerous_lanes(v: core::arch::x86_64::__m128i) -> u32 {
    use core::arch::x86_64::{
        _mm_cmpeq_epi8, _mm_min_epu8, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8,
    };
    // SAFETY: SSE2 is part of the x86_64 baseline; every intrinsic above is
    // available without runtime detection.
    unsafe {
        let control = _mm_min_epu8(v, _mm_set1_epi8(0x1f));
        let escape = _mm_or_si128(
            _mm_or_si128(
                _mm_cmpeq_epi8(control, v),
                _mm_cmpeq_epi8(v, _mm_set1_epi8(b'"'.cast_signed())),
            ),
            _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\\'.cast_signed())),
        );
        _mm_movemask_epi8(escape).cast_unsigned()
    }
}

/// Clean scan and copy for strings shorter than one word: pad with spaces in
/// a local word so the tail takes the same byte test, then store the padded
/// word in the reserved tail slack. On dirty the first flagged byte index is
/// returned; otherwise returns [`CLEAN_STRING`].
///
/// # Safety
///
/// `out` must have room for 8 bytes and must not overlap `bytes`.
#[inline(always)]
unsafe fn copy_clean_short(out: *mut u8, bytes: &[u8]) -> usize {
    // SAFETY: the caller reserves the 8-byte store and `bytes.len() < 8`.
    unsafe {
        let mut chunk = [b' '; 8];
        copy_bytes(chunk.as_mut_ptr(), bytes);
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::{_mm_loadl_epi64, _mm_storel_epi64};
            // The load zero-fills the upper half; only the low eight lanes
            // hold string bytes, so the mask is masked down to them.
            let v = _mm_loadl_epi64(chunk.as_ptr().cast());
            _mm_storel_epi64(out.cast(), v);
            let mask = dangerous_lanes(v) & 0xff;
            if mask == 0 {
                CLEAN_STRING
            } else {
                mask.trailing_zeros() as usize
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            out.cast::<[u8; 8]>().write_unaligned(chunk);
            let mask = dangerous_mask(u64::from_le_bytes(chunk));
            if mask == 0 {
                CLEAN_STRING
            } else {
                (mask.trailing_zeros() as usize) >> 3
            }
        }
    }
}

/// Clean scan and copy for 8..=15 byte strings: cover the slice with the
/// first and the overlapping last eight-byte word, tested by one baseline
/// SSE2 compare on x86_64. On dirty the first flagged byte position is
/// returned; otherwise returns [`CLEAN_STRING`].
///
/// # Safety
///
/// `out` must have room for `bytes.len()` bytes and must not overlap `bytes`.
#[inline(always)]
unsafe fn copy_clean_mid(out: *mut u8, bytes: &[u8]) -> usize {
    // SAFETY: the string holds at least 8 bytes at both ends.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::{_mm_loadl_epi64, _mm_storel_epi64, _mm_unpacklo_epi64};
            let len = bytes.len();
            let src = bytes.as_ptr();
            let head = _mm_loadl_epi64(src.cast());
            let tail = _mm_loadl_epi64(src.add(len - 8).cast());
            _mm_storel_epi64(out.cast(), head);
            _mm_storel_epi64(out.add(len - 8).cast(), tail);
            // Low lane bits cover the head word, high lane bits the tail
            // word. Bytes shared by both words are reported by the head
            // mask first, so a clean head leaves only tail-only positions.
            let bits = dangerous_lanes(_mm_unpacklo_epi64(head, tail));
            if bits == 0 {
                CLEAN_STRING
            } else if bits & 0xff != 0 {
                (bits & 0xff).trailing_zeros() as usize
            } else {
                len - 8 + ((bits >> 8).trailing_zeros() as usize)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let len = bytes.len();
            let src = bytes.as_ptr();
            let head = src.cast::<[u8; 8]>().read_unaligned();
            out.cast::<[u8; 8]>().write_unaligned(head);
            let head_mask = dangerous_mask(u64::from_le_bytes(head));
            if head_mask != 0 {
                return (head_mask.trailing_zeros() as usize) >> 3;
            }
            if len == 8 {
                return CLEAN_STRING;
            }
            let tail = src.add(len - 8).cast::<[u8; 8]>().read_unaligned();
            out.add(len - 8).cast::<[u8; 8]>().write_unaligned(tail);
            let tail_mask = dangerous_mask(u64::from_le_bytes(tail));
            if tail_mask != 0 {
                return len - 8 + ((tail_mask.trailing_zeros() as usize) >> 3);
            }
            CLEAN_STRING
        }
    }
}

/// Clean scan and copy for 16..=31 byte strings: the first and the
/// overlapping last 16-byte word cover the slice, both checked by baseline
/// SSE2 in one compare each. On dirty the first flagged byte position is
/// returned; otherwise returns [`CLEAN_STRING`].
///
/// # Safety
///
/// `out` must have room for `bytes.len()` bytes and must not overlap `bytes`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn copy_clean_wide(out: *mut u8, bytes: &[u8]) -> usize {
    use core::arch::x86_64::{_mm_loadu_si128, _mm_storeu_si128};
    let len = bytes.len();
    let src = bytes.as_ptr();
    // SAFETY: `len` is 16..=31, so both 16-byte loads stay inside the slice
    // and both stores inside the caller's reservation.
    unsafe {
        let head = _mm_loadu_si128(src.cast());
        _mm_storeu_si128(out.cast(), head);
        let head_bits = dangerous_lanes(head);
        if head_bits != 0 {
            return head_bits.trailing_zeros() as usize;
        }
        if len == 16 {
            return CLEAN_STRING;
        }
        let tail = _mm_loadu_si128(src.add(len - 16).cast());
        _mm_storeu_si128(out.add(len - 16).cast(), tail);
        let tail_bits = dangerous_lanes(tail);
        if tail_bits != 0 {
            return len - 16 + tail_bits.trailing_zeros() as usize;
        }
        CLEAN_STRING
    }
}

/// Strings at least this long take the runtime-selected SIMD kernel: shorter
/// strings do not amortize the per-call feature dispatch. x86_64 scans
/// 16..=31 bytes inline with baseline SSE2 before falling back to the kernel.
const SIMD_CLEAN_MIN: usize = 16;

/// Type-erased clean-string kernel selected once per serialization.
type CleanFn = unsafe fn(*mut u8, &[u8]) -> usize;

/// Define a target-feature clean kernel together with a token-free entry
/// point whose address can be selected ahead of time.
macro_rules! define_clean_kernel {
    ($kernel:ident, $erased:ident, $token:ident) => {
        fearless_simd::kernel! {
            #[inline]
            fn $kernel(token: $token, out: *mut u8, bytes: &[u8]) -> usize {
                // SAFETY: the caller upholds `copy_clean_simd`'s bounds.
                unsafe { copy_clean_simd(token, out, bytes) }
            }
        }

        /// Wrapper dropping the proof token so callers dispatch once per
        /// serialization instead of per string.
        ///
        /// # Safety
        ///
        /// `out` must have room for `bytes.len()` bytes and must not overlap
        /// `bytes`.
        #[inline(always)]
        unsafe fn $erased(out: *mut u8, bytes: &[u8]) -> usize {
            // SAFETY: `select_clean_kernel` returns this wrapper only when the
            // runtime level proves the token's feature set is available.
            unsafe { $kernel($token::assume_supported(), out, bytes) }
        }
    };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
define_clean_kernel!(copy_clean_avx512, copy_clean_avx512_erased, Avx512);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
define_clean_kernel!(copy_clean_avx2, copy_clean_avx2_erased, Avx2);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
define_clean_kernel!(copy_clean_sse4_2, copy_clean_sse4_2_erased, Sse4_2);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
define_clean_kernel!(copy_clean_sse2, copy_clean_sse2_erased, Sse2);
#[cfg(target_arch = "aarch64")]
define_clean_kernel!(copy_clean_neon, copy_clean_neon_erased, Neon);
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
define_clean_kernel!(copy_clean_wasm, copy_clean_wasm_erased, WasmSimd128);

/// Select the clean-string kernel for the current CPU once per serialization.
fn select_clean_kernel(level: Level) -> CleanFn {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if level.as_avx512().is_some() {
            return copy_clean_avx512_erased;
        }
        if level.as_avx2().is_some() {
            return copy_clean_avx2_erased;
        }
        if level.as_sse4_2().is_some() {
            return copy_clean_sse4_2_erased;
        }
        if level.as_sse2().is_some() {
            return copy_clean_sse2_erased;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if level.as_neon().is_some() {
            return copy_clean_neon_erased;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if level.as_wasm_simd128().is_some() {
            return copy_clean_wasm_erased;
        }
    }
    let _ = level;
    copy_clean_swar
}

/// SIMD clean scan and copy over native-width chunks and one overlapping
/// native-width tail chunk, or over 16-byte chunks when the slice is shorter
/// than one native chunk. `bytes` must be at least 16 bytes long.
///
/// # Safety
///
/// `out` must have room for `bytes.len()` bytes and must not overlap `bytes`.
#[inline(always)]
unsafe fn copy_clean_simd<S: Simd>(simd: S, out: *mut u8, bytes: &[u8]) -> usize {
    let len = bytes.len();
    let width = <S::u8s as SimdBase<S>>::LEN;
    // SAFETY: every slice load and store stays inside the caller's bounds.
    unsafe {
        if len >= width {
            let ctrl = <S::u8s as SimdBase<S>>::splat(simd, 0x20);
            let quote = <S::u8s as SimdBase<S>>::splat(simd, b'"');
            let backslash = <S::u8s as SimdBase<S>>::splat(simd, b'\\');
            let mut i = 0;
            while len - i >= width {
                let v =
                    <S::u8s as SimdBase<S>>::from_slice(simd, bytes.get_unchecked(i..i + width));
                let mask = (v.simd_lt(ctrl) | v.simd_eq(quote) | v.simd_eq(backslash)).to_bitmask();
                let chunk = *v;
                ptr::copy_nonoverlapping(chunk.as_ref().as_ptr(), out.add(i), width);
                if mask != 0 {
                    return i + mask.trailing_zeros() as usize;
                }
                i += width;
            }
            if i < len {
                // Bytes before `i` are already known clean, so an overlapping
                // full-width tail can only flag a byte from `i` onwards.
                let start = len - width;
                let v = <S::u8s as SimdBase<S>>::from_slice(simd, bytes.get_unchecked(start..len));
                let mask = (v.simd_lt(ctrl) | v.simd_eq(quote) | v.simd_eq(backslash)).to_bitmask();
                let chunk = *v;
                ptr::copy_nonoverlapping(chunk.as_ref().as_ptr(), out.add(start), width);
                if mask != 0 {
                    return start + mask.trailing_zeros() as usize;
                }
            }
        } else {
            // Shorter than one native chunk: scan in 16-byte chunks first,
            // then one overlapping final 16-byte chunk.
            let ctrl16 = simd.splat_u8x16(0x20);
            let quote16 = simd.splat_u8x16(b'"');
            let backslash16 = simd.splat_u8x16(b'\\');
            let mut i = 0;
            while len - i >= 16 {
                let v = u8x16::from_slice(simd, bytes.get_unchecked(i..i + 16));
                let mask =
                    (v.simd_lt(ctrl16) | v.simd_eq(quote16) | v.simd_eq(backslash16)).to_bitmask();
                let chunk: [u8; 16] = v.into();
                ptr::copy_nonoverlapping(chunk.as_ptr(), out.add(i), 16);
                if mask != 0 {
                    return i + mask.trailing_zeros() as usize;
                }
                i += 16;
            }
            if i < len {
                let start = len - 16;
                let v = u8x16::from_slice(simd, bytes.get_unchecked(start..len));
                let mask =
                    (v.simd_lt(ctrl16) | v.simd_eq(quote16) | v.simd_eq(backslash16)).to_bitmask();
                let chunk: [u8; 16] = v.into();
                ptr::copy_nonoverlapping(chunk.as_ptr(), out.add(start), 16);
                if mask != 0 {
                    return start + mask.trailing_zeros() as usize;
                }
            }
        }
    }
    CLEAN_STRING
}

/// SWAR clean scan and copy for short strings and fallback targets.
///
/// # Safety
///
/// `out` must have room for `bytes.len().max(8)` bytes and must not overlap
/// `bytes`.
#[inline(always)]
unsafe fn copy_clean_swar(out: *mut u8, bytes: &[u8]) -> usize {
    // SAFETY: the caller reserves room for every store below.
    unsafe {
        let len = bytes.len();
        let src = bytes.as_ptr();
        let mut i = 0;
        while i + 8 <= len {
            let word = u64::from_le_bytes(*(src.add(i).cast::<[u8; 8]>()));
            if dangerous_mask(word) != 0 {
                return i;
            }
            ptr::copy_nonoverlapping(src.add(i), out.add(i), 8);
            i += 8;
        }
        if i < len {
            if len >= 8 {
                // The overlapping final word covers the partial tail; bytes
                // already checked clean are re-tested harmlessly.
                let word = u64::from_le_bytes(*(src.add(len - 8).cast::<[u8; 8]>()));
                if dangerous_mask(word) != 0 {
                    return i;
                }
                ptr::copy_nonoverlapping(src.add(len - 8), out.add(len - 8), 8);
            } else {
                // Shorter than one word: pad with spaces so the tail takes the
                // same SWAR test, and store the padded word in the reserved
                // tail slack.
                let mut chunk = [b' '; 8];
                copy_bytes(chunk.as_mut_ptr(), bytes);
                if dangerous_mask(u64::from_le_bytes(chunk)) != 0 {
                    return 0;
                }
                ptr::copy_nonoverlapping(chunk.as_ptr(), out, 8);
            }
        }
        CLEAN_STRING
    }
}

/// Escape `bytes` through the checked `push`/`extend` path, both quotes
/// included. Used by streaming sinks and for strings whose escaped length
/// would overflow `usize`.
fn write_escaped_append<S: Sink + ?Sized>(out: &mut S, bytes: &[u8]) {
    out.push(b'"');
    let mut start = 0;
    let mut i = 0;
    while i + 8 <= bytes.len() {
        // SWAR pre-check on whole words: a word without any byte in
        // {< 0x20, '"', '\\'} is copied as one slice when it is finally
        // flushed. UTF-8 continuation bytes are >= 0x80, so the < 0x20 test
        // never trips mid-codepoint and words are safe to skip across. A
        // flagged word falls back to the byte-wise pass below.
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        if dangerous_mask(w) != 0 {
            start = escape_range(out, bytes, i, i + 8, start);
        }
        i += 8;
    }
    start = escape_range(out, bytes, i, bytes.len(), start);
    out.extend(&bytes[start..]);
    out.push(b'"');
}

/// Dirty strings up to this length reserve their worst-case expansion once
/// instead of sizing the exact output first.
const ESCAPE_DIRECT_MAX: usize = 512;

/// Escape `bytes[from..]` to `w`, returning the advanced pointer. `bytes[..from]`
/// is assumed already written raw directly before `w`.
///
/// Runs of clean bytes are copied with `clean` and every flagged byte is
/// escaped with the table writer; the short tail below one SIMD chunk is
/// escaped byte-wise.
///
/// # Safety
///
/// `w` must point into a region with room for at most `(bytes.len() - from) * 6 + 8`
/// more bytes, and `w - from` must be a valid raw region endpoint.
#[inline]
unsafe fn escape_tail(mut w: *mut u8, bytes: &[u8], from: usize, clean: CleanFn) -> *mut u8 {
    let len = bytes.len();
    let mut i = from;
    // SAFETY: every read stays inside `bytes`, and each write stays inside
    // the caller's worst-case expansion bound; the clean kernel writes only
    // within the suffix it is handed.
    unsafe {
        if len - i >= SIMD_CLEAN_MIN {
            // The scan stopped at a flagged byte; emit it before handing the
            // rest to the clean kernel so its first chunk is not rescanned.
            w = escape_byte(w, bytes[i]);
            i += 1;
        }
        while len - i >= SIMD_CLEAN_MIN {
            let n = clean(w, &bytes[i..]);
            if n == CLEAN_STRING {
                return w.add(len - i);
            }
            w = w.add(n);
            i += n;
            w = escape_byte(w, bytes[i]);
            i += 1;
        }
        if i < len {
            w = escape_short_suffix(w, bytes, i);
        }
        w
    }
}

/// SWAR mask of whole words: nonzero when the word holds any byte in
/// {< 0x20, `"` `\`}. UTF-8 continuation bytes are >= 0x80, so the
/// control-character test never trips mid-codepoint. Its borrow chain can
/// flag a clean byte following a control byte, which only occurs in a word
/// already marked dirty.
#[inline]
fn dangerous_mask(word: u64) -> u64 {
    (word.wrapping_sub(0x2020_2020_2020_2020) & !word & 0x8080_8080_8080_8080)
        | has_zero(word ^ 0x2222_2222_2222_2222)
        | has_zero(word ^ 0x5c5c_5c5c_5c5c_5c5c)
}

/// Whether `bytes` contains any byte the serializer escapes.
#[inline]
fn needs_escape(bytes: &[u8]) -> bool {
    let len = bytes.len();
    let mut i = 0;
    while i + 8 <= len {
        if dangerous_mask(u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap())) != 0 {
            return true;
        }
        i += 8;
    }
    if i == len {
        return false;
    }
    if len >= 8 {
        // The overlapping final word covers the partial tail without a
        // separate short-buffer copy.
        return dangerous_mask(u64::from_le_bytes(bytes[len - 8..].try_into().unwrap())) != 0;
    }
    // Shorter than one word: pad with spaces (never escaped) so it takes the
    // same SWAR test instead of a per-byte table scan.
    let mut chunk = [b' '; 8];
    // SAFETY: `chunk` holds `len` bytes and `bytes` has length `len`.
    unsafe { copy_bytes(chunk.as_mut_ptr(), bytes) };
    dangerous_mask(u64::from_le_bytes(chunk)) != 0
}

/// Exact number of bytes the escaping writer produces for `bytes`, both
/// quotes included, or `None` when the sum overflows `usize`. Whole clean
/// words add their length through the same SWAR test [`needs_escape`] uses;
/// flagged words and the tail pay the per-byte expansion table.
#[inline(never)]
fn escaped_len(bytes: &[u8]) -> Option<usize> {
    let mut len = bytes.len().checked_add(2)?;
    let mut i = 0;
    while i + 8 <= bytes.len() {
        if dangerous_mask(u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap())) != 0 {
            for &b in &bytes[i..i + 8] {
                len = len.checked_add(ESCAPE_EXPANSION[usize::from(ESCAPE[usize::from(b)])])?;
            }
        }
        i += 8;
    }
    for &b in &bytes[i..] {
        len = len.checked_add(ESCAPE_EXPANSION[usize::from(ESCAPE[usize::from(b)])])?;
    }
    Some(len)
}

/// Copy `src` to `dst`, using word-sized overlapping accesses for short
/// slices to avoid a libc memcpy call; longer slices fall back to memcpy.
///
/// # Safety
///
/// `dst` must have room for `src.len()` bytes and must not overlap `src`.
#[inline(always)]
unsafe fn copy_bytes(dst: *mut u8, src: &[u8]) {
    let n = src.len();
    let s = src.as_ptr();
    // SAFETY: every read stays within `src` and every write within `dst`.
    unsafe {
        if n <= 16 {
            if n >= 8 {
                let head = s.cast::<u64>().read_unaligned();
                let tail = s.add(n - 8).cast::<u64>().read_unaligned();
                dst.cast::<u64>().write_unaligned(head);
                dst.add(n - 8).cast::<u64>().write_unaligned(tail);
            } else if n >= 4 {
                let head = s.cast::<u32>().read_unaligned();
                let tail = s.add(n - 4).cast::<u32>().read_unaligned();
                dst.cast::<u32>().write_unaligned(head);
                dst.add(n - 4).cast::<u32>().write_unaligned(tail);
            } else if n >= 2 {
                let head = s.cast::<u16>().read_unaligned();
                let tail = s.add(n - 2).cast::<u16>().read_unaligned();
                dst.cast::<u16>().write_unaligned(head);
                dst.add(n - 2).cast::<u16>().write_unaligned(tail);
            } else if n == 1 {
                *dst = *s;
            }
        } else if n <= 24 {
            // `[0, 16)` and `[n - 8, n)` cover the whole slice.
            let head0 = s.cast::<u64>().read_unaligned();
            let head1 = s.add(8).cast::<u64>().read_unaligned();
            let tail = s.add(n - 8).cast::<u64>().read_unaligned();
            dst.cast::<u64>().write_unaligned(head0);
            dst.add(8).cast::<u64>().write_unaligned(head1);
            dst.add(n - 8).cast::<u64>().write_unaligned(tail);
        } else if n <= 32 {
            // `[0, 16)` and `[n - 16, n)` cover the whole slice.
            let head0 = s.cast::<u64>().read_unaligned();
            let head1 = s.add(8).cast::<u64>().read_unaligned();
            let tail0 = s.add(n - 16).cast::<u64>().read_unaligned();
            let tail1 = s.add(n - 8).cast::<u64>().read_unaligned();
            dst.cast::<u64>().write_unaligned(head0);
            dst.add(8).cast::<u64>().write_unaligned(head1);
            dst.add(n - 16).cast::<u64>().write_unaligned(tail0);
            dst.add(n - 8).cast::<u64>().write_unaligned(tail1);
        } else {
            ptr::copy_nonoverlapping(s, dst, n);
        }
    }
}

/// Copy `src` to `dst` for slices of at most 24 bytes, using overlapping word
/// accesses. Formatted finite f64 values fit zmij's 24-byte buffer.
///
/// # Safety
///
/// `dst` must have room for `src.len()` bytes and must not overlap `src`;
/// `src.len()` must be at most 24.
#[inline(always)]
unsafe fn copy_bytes_up_to_24(dst: *mut u8, src: &[u8]) {
    let n = src.len();
    let s = src.as_ptr();
    // SAFETY: every read stays within `src` and every write within `dst`.
    unsafe {
        if n <= 16 {
            if n >= 8 {
                let head = s.cast::<u64>().read_unaligned();
                let tail = s.add(n - 8).cast::<u64>().read_unaligned();
                dst.cast::<u64>().write_unaligned(head);
                dst.add(n - 8).cast::<u64>().write_unaligned(tail);
            } else if n >= 4 {
                let head = s.cast::<u32>().read_unaligned();
                let tail = s.add(n - 4).cast::<u32>().read_unaligned();
                dst.cast::<u32>().write_unaligned(head);
                dst.add(n - 4).cast::<u32>().write_unaligned(tail);
            } else if n >= 2 {
                let head = s.cast::<u16>().read_unaligned();
                let tail = s.add(n - 2).cast::<u16>().read_unaligned();
                dst.cast::<u16>().write_unaligned(head);
                dst.add(n - 2).cast::<u16>().write_unaligned(tail);
            } else if n == 1 {
                *dst = *s;
            }
        } else {
            // `[0, 16)` and `[n - 8, n)` cover the whole slice.
            let head0 = s.cast::<u64>().read_unaligned();
            let head1 = s.add(8).cast::<u64>().read_unaligned();
            let tail = s.add(n - 8).cast::<u64>().read_unaligned();
            dst.cast::<u64>().write_unaligned(head0);
            dst.add(8).cast::<u64>().write_unaligned(head1);
            dst.add(n - 8).cast::<u64>().write_unaligned(tail);
        }
    }
}

/// Escape `bytes[from..]` byte-wise to `w`, returning the advanced pointer.
///
/// # Safety
///
/// `w` must point into a region with room for `(bytes.len() - from) * 6 + 8`
/// bytes.
#[inline]
unsafe fn escape_short_suffix(mut w: *mut u8, bytes: &[u8], from: usize) -> *mut u8 {
    let mut src = unsafe { bytes.as_ptr().add(from) };
    let mut remaining = bytes.len() - from;
    // SAFETY: every read stays inside `bytes`; `escape_byte`'s bound covers
    // the writes.
    unsafe {
        while remaining >= 4 {
            w = escape_byte(w, *src);
            w = escape_byte(w, *src.add(1));
            w = escape_byte(w, *src.add(2));
            w = escape_byte(w, *src.add(3));
            src = src.add(4);
            remaining -= 4;
        }
        while remaining > 0 {
            w = escape_byte(w, *src);
            src = src.add(1);
            remaining -= 1;
        }
    }
    w
}

/// Escape one byte to `w` and return the advanced pointer.
///
/// # Safety
///
/// `w` must point into a region with room for 8 bytes.
#[inline]
unsafe fn escape_byte(w: *mut u8, byte: u8) -> *mut u8 {
    // SAFETY: the caller reserves the full 8-byte table store.
    unsafe {
        let entry = ESCAPE_SEQ[usize::from(byte)];
        w.cast::<u64>().write_unaligned(entry.to_le());
        w.add((entry >> 56) as usize)
    }
}

/// Finite test for the float writers: `abs(n) <= MAX` holds for finite values
/// only, since NaN fails the comparison and both infinities exceed the bound.
#[inline(always)]
fn finite_f64(n: f64) -> bool {
    n.abs() <= f64::MAX
}

/// Nonzero in the high bit of every byte that is zero in `x`, the SWAR
/// zero-byte test (`x - 0x01..` borrows through zero bytes). A byte flagged
/// only by an incoming borrow sits above a true zero, so `== 0` is exact for
/// "no dangerous byte" and false positives merely trigger the byte-wise
/// fallback.
const fn has_zero(x: u64) -> u64 {
    x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080
}

/// Byte-wise escape pass over `bytes[from..to]`, appending to `out` and
/// returning the first offset not yet flushed (an escape at `i` flushes
/// through `i`, so the new `start` is `i + 1`).
fn escape_range<S: Sink + ?Sized>(
    out: &mut S,
    bytes: &[u8],
    from: usize,
    to: usize,
    start: usize,
) -> usize {
    let mut start = start;
    for i in from..to {
        let byte = bytes[i];
        let class = ESCAPE[usize::from(byte)];
        if class == 0 {
            continue;
        }
        out.extend(&bytes[start..i]);
        out.push(b'\\');
        match class {
            CLASS_UNICODE => {
                out.extend(b"u00");
                out.push(HEX[usize::from(byte >> 4)]);
                out.push(HEX[usize::from(byte & 0x0f)]);
            },
            short => out.push(SHORT_ESCAPES[usize::from(short)]),
        }
        start = i + 1;
    }
    start
}

/// Chunk size the streaming sink hands to the formatter: 1 KiB keeps the
/// sink's stack frame around a kilobyte (the walk it serves is iterative)
/// while quartering the formatter-call rate of a 256-byte buffer.
const STREAM_CHUNK: usize = 1024;

/// Streaming sink for the `Display` impl: forwards serializer output to a
/// formatter in fixed-size chunks instead of materializing the whole
/// document. Chunks may split a multi-byte sequence; `flush` hands only
/// complete sequences to `write_str`, keeping an incomplete tail buffered,
/// so every `&str` passed to the formatter is valid without assuming chunk
/// boundaries land between code points.
pub(crate) struct FormatterSink<'f, 'a> {
    f: &'f mut core::fmt::Formatter<'a>,
    buf: [u8; STREAM_CHUNK],
    len: usize,
    failed: bool,
}

impl Sink for FormatterSink<'_, '_> {
    fn push(&mut self, byte: u8) {
        // After a failed `flush` the buffer stays full (`len == buf.len()`);
        // writing on would index out of bounds. Drop the bytes instead:
        // `finish` reports the failure once the walk completes.
        if self.failed {
            return;
        }
        if self.len == self.buf.len() {
            self.flush();
            if self.failed {
                return;
            }
        }
        self.buf[self.len] = byte;
        self.len += 1;
    }

    fn extend(&mut self, mut bytes: &[u8]) {
        // Same as `push`: once failed, `buf.len() - len == 0` would make
        // every iteration copy zero bytes and loop forever.
        if self.failed {
            return;
        }
        while !bytes.is_empty() {
            let take = core::cmp::min(bytes.len(), self.buf.len() - self.len);
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
            bytes = &bytes[take..];
            if self.len == self.buf.len() {
                self.flush();
                if self.failed {
                    return;
                }
            }
        }
    }
}

impl<'f, 'a> FormatterSink<'f, 'a> {
    pub(crate) fn new(f: &'f mut core::fmt::Formatter<'a>) -> Self {
        Self {
            f,
            buf: [0; STREAM_CHUNK],
            len: 0,
            failed: false,
        }
    }

    /// Write the longest complete-UTF-8 prefix of the buffer; an incomplete
    /// trailing sequence stays buffered for the next chunk.
    fn flush(&mut self) {
        if self.failed {
            return;
        }
        let complete: &str = match core::str::from_utf8(&self.buf[..self.len]) {
            Ok(s) => s,
            Err(e) => match core::str::from_utf8(&self.buf[..e.valid_up_to()]) {
                // The buffer starts at a code-point boundary of a stream that
                // is valid UTF-8 overall (see `write_bytes`), so the only
                // possible error is a sequence cut at the buffer end; its
                // bytes stay buffered for the next chunk.
                Ok(prefix) if e.error_len().is_none() => prefix,
                // Unreachable for this writer; fail the stream rather than
                // emit invalid text.
                _ => {
                    self.failed = true;
                    return;
                },
            },
        };
        if self.f.write_str(complete).is_err() {
            self.failed = true;
            return;
        }
        let written = complete.len();
        self.buf.copy_within(written..self.len, 0);
        self.len -= written;
    }

    /// Flush the final chunk; with the stream complete, the buffer drains
    /// entirely.
    pub(crate) fn finish(mut self) -> core::fmt::Result {
        self.flush();
        if self.failed || self.len != 0 {
            Err(core::fmt::Error)
        } else {
            Ok(())
        }
    }
}

/// Serialize `value` into `f` chunk by chunk (the `Display` path): compact
/// layout, or pretty under the alternate flag (`{:#}`), byte-identical to
/// [`to_string`] / [`to_string_pretty`]. The output is valid UTF-8 by
/// construction (see [`write_bytes`]).
pub(crate) fn write_streaming_with<const PRETTY: bool>(
    value: &Value<'_>,
    sink: &mut FormatterSink,
) {
    let mut writer = Writer::<_, PRETTY> {
        out: sink,
        indent: 0,
    };
    writer.write_value(value);
}

pub(crate) fn write_streaming(
    value: &Value<'_>,
    f: &mut core::fmt::Formatter<'_>,
) -> core::fmt::Result {
    // Read before the sink borrows the formatter.
    let pretty = f.alternate();
    let mut sink = FormatterSink::new(f);
    if pretty {
        write_streaming_with::<true>(value, &mut sink);
    } else {
        write_streaming_with::<false>(value, &mut sink);
    }
    sink.finish()
}

/// Serialize into a byte buffer. The output is valid UTF-8 by construction:
/// passthrough only copies whole input bytes (input strings are valid UTF-8
/// and no escape can split a multi-byte sequence), and every synthesized
/// escape is ASCII.
fn write_bytes(value: &Value<'_>, pretty: bool) -> Vec<u8> {
    if pretty {
        write_bytes_with::<true>(value)
    } else {
        write_bytes_with::<false>(value)
    }
}

fn write_bytes_with<const PRETTY: bool>(value: &Value<'_>) -> Vec<u8> {
    let mut writer = Writer::<_, PRETTY> {
        // serde_json's `to_vec` starts at 128 as well: covers small documents
        // outright; a full-size hint is not available here (the DOM does not
        // remember its source size), so larger outputs keep growing by doubling.
        out: VecSink::new(128, select_clean_kernel(Level::new())),
        indent: 0,
    };
    writer.write_value(value);
    writer.out.into_vec()
}

/// Turn serialization output into a `String`: the shared tail of the text
/// entry points here and in the typed facade.
pub(crate) fn bytes_to_string(bytes: Vec<u8>) -> String {
    // SAFETY: the writer's output is valid UTF-8 by construction on both the
    // DOM and the typed path (see `write_bytes`): passthrough copies whole
    // bytes of input strings and chars (valid UTF-8 by type, and no escape
    // can split a multi-byte sequence), every synthesized escape is ASCII,
    // and `serialize_bytes` rejects arbitrary bytes instead of writing them.
    unsafe { String::from_utf8_unchecked(bytes) }
}

/// Serialize to compact JSON5 text.
///
/// ```
/// use simd_json5::{Map, Value, to_string};
///
/// let mut object = Map::new();
/// object.insert("a".into(), Value::I64(1));
/// object.insert("b".into(), Value::F64(f64::INFINITY));
/// assert_eq!(to_string(&Value::Object(object)), r#"{"a":1,"b":Infinity}"#);
/// ```
#[must_use]
pub fn to_string(value: &Value<'_>) -> String {
    bytes_to_string(write_bytes(value, false))
}

/// Serialize to pretty-printed JSON5 text: two-space indentation, `": "` after
/// keys, newline after every container item.
///
/// ```
/// use simd_json5::{Map, Value, to_string_pretty};
///
/// let mut object = Map::new();
/// object.insert("a".into(), Value::I64(1));
/// assert_eq!(to_string_pretty(&Value::Object(object)), "{\n  \"a\": 1\n}");
/// ```
#[must_use]
pub fn to_string_pretty(value: &Value<'_>) -> String {
    bytes_to_string(write_bytes(value, true))
}

/// Serialize to compact JSON5 bytes.
#[must_use]
pub fn to_vec(value: &Value<'_>) -> Vec<u8> {
    write_bytes(value, false)
}

/// serde integration (feature `serde`): the [`serde::Serializer`] driving the
/// same [`Writer`] as the DOM entry points, producing byte-identical output.
#[cfg(feature = "serde")]
pub(crate) mod serde_impls {
    use serde::{
        Serialize,
        ser::{self, Error as _, Impossible},
    };

    use super::{Sink, VecSink, Writer};
    use crate::{
        Error, Result,
        value::{Map, Str, Value},
    };

    /// Map key and serialization failures onto [`Error::Custom`], matching the
    /// `serde::ser::Error` protocol.
    impl ser::Error for Error {
        fn custom<T: core::fmt::Display>(msg: T) -> Self {
            Self::Custom(msg.to_string().into_boxed_str())
        }
    }

    /// Serialize `value` through the serde machinery into a byte buffer.
    pub(crate) fn to_bytes<T>(value: &T, pretty: bool) -> Result<Vec<u8>>
    where
        T: ?Sized + Serialize,
    {
        if pretty {
            to_bytes_with::<T, true>(value)
        } else {
            to_bytes_with::<T, false>(value)
        }
    }

    fn to_bytes_with<T, const PRETTY: bool>(value: &T) -> Result<Vec<u8>>
    where
        T: ?Sized + Serialize,
    {
        let mut writer = Writer::<VecSink, PRETTY> {
            // Same starting capacity as `write_bytes` / serde_json's `to_vec`.
            out: VecSink::new(128, super::select_clean_kernel(super::Level::new())),
            indent: 0,
        };
        value.serialize(Serializer {
            writer: &mut writer,
        })?;
        Ok(writer.out.into_vec())
    }

    /// The serde serializer. Errors abort the whole serialization; partial
    /// output is discarded together with the writer.
    pub(crate) struct Serializer<'w, const PRETTY: bool> {
        writer: &'w mut Writer<VecSink, PRETTY>,
    }

    macro_rules! forward_int {
        ($($method:ident($ty:ty)),* $(,)?) => {
            $(fn $method(self, v: $ty) -> Result<()> {
                self.serialize_i64(i64::from(v))
            })*
        };
    }

    macro_rules! forward_uint {
        ($($method:ident($ty:ty)),* $(,)?) => {
            $(fn $method(self, v: $ty) -> Result<()> {
                self.serialize_u64(u64::from(v))
            })*
        };
    }

    impl<'w, const PRETTY: bool> serde::Serializer for Serializer<'w, PRETTY> {
        type Error = Error;
        type Ok = ();
        type SerializeMap = MapCompound<'w, PRETTY>;
        type SerializeSeq = SeqCompound<'w, PRETTY>;
        type SerializeStruct = MapCompound<'w, PRETTY>;
        type SerializeStructVariant = MapCompound<'w, PRETTY>;
        type SerializeTuple = SeqCompound<'w, PRETTY>;
        type SerializeTupleStruct = SeqCompound<'w, PRETTY>;
        type SerializeTupleVariant = SeqCompound<'w, PRETTY>;

        forward_int!(serialize_i8(i8), serialize_i16(i16), serialize_i32(i32),);

        forward_uint!(serialize_u8(u8), serialize_u16(u16), serialize_u32(u32),);

        #[inline(always)]
        fn serialize_i64(self, v: i64) -> Result<()> {
            self.writer.out.extend_i64(v);
            Ok(())
        }

        #[inline(always)]
        fn serialize_u64(self, v: u64) -> Result<()> {
            self.writer.out.extend_u64(v);
            Ok(())
        }

        #[inline(always)]
        fn serialize_i128(self, v: i128) -> Result<()> {
            let mut buffer = itoa::Buffer::new();
            self.writer.out.extend(buffer.format(v).as_bytes());
            Ok(())
        }

        #[inline(always)]
        fn serialize_u128(self, v: u128) -> Result<()> {
            let mut buffer = itoa::Buffer::new();
            self.writer.out.extend(buffer.format(v).as_bytes());
            Ok(())
        }

        #[inline(always)]
        fn serialize_f32(self, v: f32) -> Result<()> {
            self.writer.write_f32(v);
            Ok(())
        }

        #[inline(always)]
        fn serialize_f64(self, v: f64) -> Result<()> {
            self.writer.write_f64(v);
            Ok(())
        }

        #[inline(always)]
        fn serialize_bool(self, v: bool) -> Result<()> {
            self.writer.out.extend(if v {
                &b"true"[..]
            } else {
                &b"false"[..]
            });
            Ok(())
        }

        #[inline(always)]
        fn serialize_char(self, v: char) -> Result<()> {
            let mut buffer = [0; 4];
            self.writer.write_escaped(v.encode_utf8(&mut buffer));
            Ok(())
        }

        #[inline(always)]
        fn serialize_str(self, v: &str) -> Result<()> {
            self.writer.write_escaped(v);
            Ok(())
        }

        fn serialize_bytes(self, _v: &[u8]) -> Result<()> {
            Err(Error::custom("binary data is not supported"))
        }

        fn serialize_none(self) -> Result<()> {
            self.serialize_unit()
        }

        #[inline(always)]
        fn serialize_some<T>(self, value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            value.serialize(self)
        }

        #[inline(always)]
        fn serialize_unit(self) -> Result<()> {
            self.writer.out.extend(b"null");
            Ok(())
        }

        fn serialize_unit_struct(self, _name: &'static str) -> Result<()> {
            self.serialize_unit()
        }

        /// Externally tagged unit variants serialize as the variant name.
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _index: u32,
            variant: &'static str,
        ) -> Result<()> {
            self.writer.write_escaped(variant);
            Ok(())
        }

        fn serialize_newtype_struct<T>(self, _name: &'static str, value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            value.serialize(self)
        }

        /// Externally tagged newtype variants serialize as a single-key map.
        fn serialize_newtype_variant<T>(
            self,
            _name: &'static str,
            _index: u32,
            variant: &'static str,
            value: &T,
        ) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            self.writer.begin_variant(variant);
            value.serialize(Serializer {
                writer: self.writer,
            })?;
            self.writer.end_variant();
            Ok(())
        }

        fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq> {
            if len == Some(0) {
                self.writer.out.push_separated(b'[', b']');
                let mut seq = self.seq_compound(false);
                seq.phase = SeqPhase::Preclosed;
                return Ok(seq);
            }
            self.writer.out.push(b'[');
            Ok(self.seq_compound(false))
        }

        fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple> {
            self.writer.out.push(b'[');
            Ok(self.seq_compound(false))
        }

        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleStruct> {
            self.writer.out.push(b'[');
            Ok(self.seq_compound(false))
        }

        /// Externally tagged tuple variants serialize as `{"name": [..]}`.
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _index: u32,
            variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleVariant> {
            self.writer.begin_variant(variant);
            self.writer.out.push(b'[');
            Ok(self.seq_compound(true))
        }

        fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap> {
            if PRETTY {
                self.writer.out.push(b'{');
            }
            Ok(self.map_compound(false))
        }

        fn serialize_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStruct> {
            if PRETTY {
                self.writer.out.push(b'{');
            }
            Ok(self.map_compound(false))
        }

        /// Externally tagged struct variants serialize as `{"name": {..}}`.
        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _index: u32,
            variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStructVariant> {
            self.writer.begin_variant(variant);
            if PRETTY {
                self.writer.out.push(b'{');
            }
            Ok(self.map_compound(true))
        }
    }

    impl<'w, const PRETTY: bool> Serializer<'w, PRETTY> {
        fn seq_compound(self, variant: bool) -> SeqCompound<'w, PRETTY> {
            SeqCompound {
                writer: self.writer,
                phase: SeqPhase::First,
                variant,
            }
        }

        fn map_compound(self, variant: bool) -> MapCompound<'w, PRETTY> {
            MapCompound {
                writer: self.writer,
                state: MapState::First,
                variant,
            }
        }
    }

    /// Progress of a sequence body. A length hint of zero writes `[]` eagerly
    /// and reopens it when a late element arrives.
    #[derive(Clone, Copy)]
    enum SeqPhase {
        Preclosed,
        First,
        Rest,
    }

    /// Array-like containers: sequences, tuples, tuple structs and (with
    /// `variant`) externally tagged tuple variants.
    pub(crate) struct SeqCompound<'w, const PRETTY: bool> {
        writer: &'w mut Writer<VecSink, PRETTY>,
        phase: SeqPhase,
        variant: bool,
    }

    impl<const PRETTY: bool> ser::SerializeSeq for SeqCompound<'_, PRETTY> {
        type Error = Error;
        type Ok = ();

        fn serialize_element<T>(&mut self, value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            match self.phase {
                SeqPhase::Preclosed => {
                    // SAFETY: `serialize_seq` wrote `]` last and nothing
                    // touched the sink since.
                    unsafe { self.writer.out.pop_last_written() };
                    self.writer.before_item(true);
                    self.phase = SeqPhase::Rest;
                },
                SeqPhase::First => {
                    self.writer.before_item(true);
                    self.phase = SeqPhase::Rest;
                },
                SeqPhase::Rest => self.writer.before_item(false),
            }
            value.serialize(Serializer {
                writer: self.writer,
            })
        }

        fn end(self) -> Result<()> {
            match self.phase {
                SeqPhase::Preclosed => {},
                SeqPhase::First => self.writer.after_items(true, b']'),
                SeqPhase::Rest => self.writer.after_items(false, b']'),
            }
            self.close_variant();
            Ok(())
        }
    }

    impl<const PRETTY: bool> ser::SerializeTuple for SeqCompound<'_, PRETTY> {
        type Error = Error;
        type Ok = ();

        fn serialize_element<T>(&mut self, value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            ser::SerializeSeq::serialize_element(self, value)
        }

        fn end(self) -> Result<()> {
            ser::SerializeSeq::end(self)
        }
    }

    impl<const PRETTY: bool> ser::SerializeTupleStruct for SeqCompound<'_, PRETTY> {
        type Error = Error;
        type Ok = ();

        fn serialize_field<T>(&mut self, value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            ser::SerializeSeq::serialize_element(self, value)
        }

        fn end(self) -> Result<()> {
            ser::SerializeSeq::end(self)
        }
    }

    impl<const PRETTY: bool> ser::SerializeTupleVariant for SeqCompound<'_, PRETTY> {
        type Error = Error;
        type Ok = ();

        fn serialize_field<T>(&mut self, value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            ser::SerializeSeq::serialize_element(self, value)
        }

        fn end(self) -> Result<()> {
            ser::SerializeSeq::end(self)
        }
    }

    impl<const PRETTY: bool> SeqCompound<'_, PRETTY> {
        /// Close the `{"name":` wrapper opened by `begin_variant`.
        fn close_variant(self) {
            if self.variant {
                self.writer.end_variant();
            }
        }
    }

    /// SerializeMap protocol state: keys and values must strictly alternate.
    /// Hand-written `Serialize` impls can break the alternation (two keys in
    /// a row, a value without a key, ending on a bare key); these are
    /// rejected instead of silently producing malformed JSON5 such as
    /// `{"a"1}` or `{"a":1:2}`. Derived impls always alternate.
    #[derive(Clone, Copy)]
    enum MapState {
        /// No entry written yet; the container is still empty.
        First,
        /// A key was written and awaits its value.
        KeyWritten,
        /// The key's value was written; the entry is complete.
        ValueWritten,
    }

    /// Object-like containers: maps, structs and (with `variant`) externally
    /// tagged struct variants.
    pub(crate) struct MapCompound<'w, const PRETTY: bool> {
        writer: &'w mut Writer<VecSink, PRETTY>,
        state: MapState,
        variant: bool,
    }

    impl<const PRETTY: bool> ser::SerializeMap for MapCompound<'_, PRETTY> {
        type Error = Error;
        type Ok = ();

        fn serialize_key<T>(&mut self, key: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            let first = self.begin_entry()?;
            key.serialize(KeySerializer {
                writer: self.writer,
                opened: !PRETTY && first,
            })?;
            self.state = MapState::KeyWritten;
            Ok(())
        }

        fn serialize_value<T>(&mut self, value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            if !matches!(self.state, MapState::KeyWritten) {
                return Err(Error::custom(
                    "serialize_value called without serialize_key",
                ));
            }
            value.serialize(Serializer {
                writer: self.writer,
            })?;
            self.state = MapState::ValueWritten;
            Ok(())
        }

        fn serialize_entry<K, V>(&mut self, key: &K, value: &V) -> Result<()>
        where
            K: ?Sized + Serialize,
            V: ?Sized + Serialize,
        {
            let first = self.begin_entry()?;
            key.serialize(KeySerializer {
                writer: self.writer,
                opened: !PRETTY && first,
            })?;
            value.serialize(Serializer {
                writer: self.writer,
            })?;
            self.state = MapState::ValueWritten;
            Ok(())
        }

        fn end(self) -> Result<()> {
            self.close()
        }
    }

    impl<const PRETTY: bool> ser::SerializeStruct for MapCompound<'_, PRETTY> {
        type Error = Error;
        type Ok = ();

        fn serialize_field<T>(&mut self, key: &'static str, value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            let first = self.begin_entry()?;
            if !PRETTY && first {
                self.writer.write_key_opened_with_separator(b'{', key);
            } else {
                self.writer.write_key_with_separator(key);
            }
            value.serialize(Serializer {
                writer: self.writer,
            })?;
            self.state = MapState::ValueWritten;
            Ok(())
        }

        fn end(self) -> Result<()> {
            self.close()
        }
    }

    impl<const PRETTY: bool> ser::SerializeStructVariant for MapCompound<'_, PRETTY> {
        type Error = Error;
        type Ok = ();

        fn serialize_field<T>(&mut self, key: &'static str, value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            ser::SerializeStruct::serialize_field(self, key, value)
        }

        fn end(self) -> Result<()> {
            ser::SerializeStruct::end(self)
        }
    }

    impl<const PRETTY: bool> MapCompound<'_, PRETTY> {
        /// Emit the separator before an entry's key: the first entry opens
        /// the indent level, later entries get a comma. A key written while
        /// the previous key still awaits its value breaks the alternation and
        /// is rejected.
        fn begin_entry(&mut self) -> Result<bool> {
            match self.state {
                MapState::KeyWritten => Err(Error::custom(
                    "serialize_key called twice before serialize_value",
                )),
                state => {
                    let first = matches!(state, MapState::First);
                    self.writer.before_item(first);
                    Ok(first)
                },
            }
        }

        /// Close the container. An entry whose key never got its value is
        /// rejected; an empty container closes inline (pretty mode emits no
        /// newline inside it).
        fn close(self) -> Result<()> {
            match self.state {
                MapState::KeyWritten => {
                    Err(Error::custom("map ended with a key missing its value"))
                },
                state => {
                    if PRETTY {
                        self.writer
                            .after_items(matches!(state, MapState::First), b'}');
                    } else if matches!(state, MapState::First) {
                        self.writer.out.push_separated(b'{', b'}');
                    } else {
                        self.writer.out.push(b'}');
                    }
                    self.close_variant();
                    Ok(())
                },
            }
        }

        /// Close the `{"name":` wrapper opened by `begin_variant`.
        fn close_variant(self) {
            if self.variant {
                self.writer.end_variant();
            }
        }
    }

    /// Key-only serializer. Map keys are restricted to strings and string-like
    /// scalars (chars, unit variant names); everything else is rejected
    /// through [`Error::Custom`]. Option keys forward through `Some` to the
    /// inner value; `None` has no JSON5 key representation and is rejected
    /// like the other non-strings.
    struct KeySerializer<'w, const PRETTY: bool> {
        writer: &'w mut Writer<VecSink, PRETTY>,
        opened: bool,
    }

    fn unsupported_key<T>() -> Result<T> {
        Err(Error::custom("map keys must be strings"))
    }

    /// Rejects every non-string key type with the same message.
    macro_rules! reject {
        ($($method:ident($($arg:ty),*)),* $(,)?) => {
            $(fn $method(self, $(_: $arg),*) -> Result<()> {
                unsupported_key()
            })*
        };
    }

    impl<const PRETTY: bool> KeySerializer<'_, PRETTY> {
        fn write_key(self, key: &str) {
            if self.opened {
                self.writer.write_key_opened_with_separator(b'{', key);
            } else {
                self.writer.write_key_with_separator(key);
            }
        }
    }

    impl<const PRETTY: bool> serde::Serializer for KeySerializer<'_, PRETTY> {
        type Error = Error;
        type Ok = ();
        type SerializeMap = Impossible<(), Error>;
        type SerializeSeq = Impossible<(), Error>;
        type SerializeStruct = Impossible<(), Error>;
        type SerializeStructVariant = Impossible<(), Error>;
        type SerializeTuple = Impossible<(), Error>;
        type SerializeTupleStruct = Impossible<(), Error>;
        type SerializeTupleVariant = Impossible<(), Error>;

        reject!(
            serialize_bool(bool),
            serialize_i8(i8),
            serialize_i16(i16),
            serialize_i32(i32),
            serialize_i64(i64),
            serialize_i128(i128),
            serialize_u8(u8),
            serialize_u16(u16),
            serialize_u32(u32),
            serialize_u64(u64),
            serialize_u128(u128),
            serialize_f32(f32),
            serialize_f64(f64),
            serialize_bytes(&[u8]),
        );

        fn serialize_str(self, v: &str) -> Result<()> {
            self.write_key(v);
            Ok(())
        }

        fn serialize_char(self, v: char) -> Result<()> {
            let mut buffer = [0; 4];
            self.write_key(v.encode_utf8(&mut buffer));
            Ok(())
        }

        /// Enum keys serialize as the variant name.
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _index: u32,
            variant: &'static str,
        ) -> Result<()> {
            self.write_key(variant);
            Ok(())
        }

        fn serialize_none(self) -> Result<()> {
            unsupported_key()
        }

        /// `Some(inner)` keys serialize as the inner value, so maps keyed by
        /// option types work whenever the inner values are string-like.
        fn serialize_some<T>(self, value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            value.serialize(self)
        }

        fn serialize_unit(self) -> Result<()> {
            unsupported_key()
        }

        fn serialize_unit_struct(self, _name: &'static str) -> Result<()> {
            unsupported_key()
        }

        fn serialize_newtype_struct<T>(self, _name: &'static str, _value: &T) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            unsupported_key()
        }

        fn serialize_newtype_variant<T>(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _value: &T,
        ) -> Result<()>
        where
            T: ?Sized + Serialize,
        {
            unsupported_key()
        }

        fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq> {
            unsupported_key()
        }

        fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple> {
            unsupported_key()
        }

        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleStruct> {
            unsupported_key()
        }

        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleVariant> {
            unsupported_key()
        }

        fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap> {
            unsupported_key()
        }

        fn serialize_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStruct> {
            unsupported_key()
        }

        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStructVariant> {
            unsupported_key()
        }
    }

    impl Serialize for Str<'_> {
        fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            serializer.serialize_str(self.as_str())
        }
    }

    /// The DOM serializes through the same wire format as
    /// [`crate::ser::to_string`]; routing it through any serde serializer
    /// (including serde_json's) yields the identical DOM representation for
    /// JSON-representable values. Non-finite floats differ: serde_json
    /// renders them as `null`, this crate as the JSON5 literals. Floats
    /// format through zmij (ECMAScript `Number::toString` style), so byte
    /// identity against serde_json holds from its zmij switch (1.0.147)
    /// onward; older ryu-based versions print `1e300` for `1e+300`.
    impl Serialize for Value<'_> {
        /// Inlines the scalar dispatch so only nested containers pay a call;
        /// the bulk of a document is scalars at the innermost loop level.
        #[inline(always)]
        fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            if let Value::Object(members) = self {
                return serialize_object(members, serializer);
            }
            match self {
                Value::Null => serializer.serialize_unit(),
                Value::Bool(b) => serializer.serialize_bool(*b),
                Value::I64(n) => serializer.serialize_i64(*n),
                Value::U64(n) => serializer.serialize_u64(*n),
                Value::F64(n) => serializer.serialize_f64(*n),
                Value::Str(s) => serializer.serialize_str(s.as_str()),
                Value::Array(items) if items.is_empty() => {
                    use serde::ser::SerializeSeq as _;
                    serializer.serialize_seq(Some(0))?.end()
                },
                Value::Array(items) => serialize_array(items, serializer),
                Value::Object(_) => unreachable!(),
            }
        }
    }

    fn serialize_array<S>(
        items: &[Value<'_>],
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeSeq as _;
        let mut seq = serializer.serialize_seq(Some(items.len()))?;
        for item in items {
            seq.serialize_element(item)?;
        }
        seq.end()
    }

    fn serialize_object<S>(members: &Map<'_>, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeMap as _;
        let mut map = serializer.serialize_map(Some(members.len()))?;
        for (key, value) in members {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

#[cfg(all(test, feature = "serde"))]
mod serde_tests {
    use std::collections::BTreeMap;

    use serde::Serialize;

    use super::serde_impls::to_bytes;

    fn compact<T: ?Sized + Serialize>(value: &T) -> String {
        String::from_utf8(to_bytes(value, false).unwrap()).unwrap()
    }

    fn pretty<T: ?Sized + Serialize>(value: &T) -> String {
        String::from_utf8(to_bytes(value, true).unwrap()).unwrap()
    }

    #[derive(Serialize)]
    struct Nested {
        name: &'static str,
        tags: Vec<&'static str>,
        empty: Vec<u8>,
        point: Option<(i32, i32)>,
        missing: Option<u8>,
    }

    #[derive(Serialize)]
    enum Shape {
        Unit,
        Newtype(f64),
        Tuple(f64, f64),
        Struct { radius: u32 },
    }

    #[derive(Serialize)]
    struct Unit;

    #[derive(Serialize)]
    struct Newtype(i64);

    #[derive(Serialize)]
    struct TupleStruct(char, bool);

    #[test]
    fn structs_and_scalars() {
        let value = Nested {
            name: "a\"b",
            tags: vec!["x", "y"],
            empty: vec![],
            point: Some((1, -2)),
            missing: None,
        };
        assert_eq!(
            compact(&value),
            r#"{"name":"a\"b","tags":["x","y"],"empty":[],"point":[1,-2],"missing":null}"#
        );
        assert_eq!(compact(&Unit), "null");
        assert_eq!(compact(&Newtype(i64::MIN)), "-9223372036854775808");
        assert_eq!(compact(&TupleStruct('é', true)), r#"["é",true]"#);
        assert_eq!(
            compact(&u128::MAX),
            "340282366920938463463374607431768211455"
        );
        assert_eq!(compact(&(-1.5f32)), "-1.5");
        // f32 takes zmij's f32 path: `0.1f32` stays `0.1`, not the widened
        // `0.10000000149011612`.
        assert_eq!(compact(&0.1f32), "0.1");
        assert_eq!(compact(&f32::NAN), "NaN");
        assert_eq!(compact(&f32::NEG_INFINITY), "-Infinity");
    }

    #[test]
    fn enum_forms() {
        assert_eq!(compact(&Shape::Unit), r#""Unit""#);
        assert_eq!(compact(&Shape::Newtype(0.5)), r#"{"Newtype":0.5}"#);
        assert_eq!(compact(&Shape::Tuple(1.0, 2.0)), r#"{"Tuple":[1.0,2.0]}"#);
        assert_eq!(
            compact(&Shape::Struct { radius: 3 }),
            r#"{"Struct":{"radius":3}}"#
        );
    }

    #[test]
    fn non_finite_literals() {
        assert_eq!(compact(&f64::NAN), "NaN");
        assert_eq!(compact(&f64::INFINITY), "Infinity");
        assert_eq!(compact(&f64::NEG_INFINITY), "-Infinity");
        assert_eq!(compact(&vec![f64::NAN]), "[NaN]");
    }

    #[test]
    fn pretty_layout() {
        assert_eq!(pretty(&Vec::<u8>::new()), "[]");
        assert_eq!(
            pretty(&Shape::Struct { radius: 3 }),
            "{\n  \"Struct\": {\n    \"radius\": 3\n  }\n}"
        );
        assert_eq!(
            pretty(&Shape::Tuple(1.0, 2.0)),
            "{\n  \"Tuple\": [\n    1.0,\n    2.0\n  ]\n}"
        );
        assert_eq!(pretty(&Shape::Unit), "\"Unit\"");
        let mut map = BTreeMap::new();
        map.insert("k", vec![1]);
        map.insert("empty", vec![]);
        assert_eq!(
            pretty(&map),
            "{\n  \"empty\": [],\n  \"k\": [\n    1\n  ]\n}"
        );
    }

    #[test]
    fn map_keys() {
        let mut map = BTreeMap::new();
        map.insert("k", 1);
        assert_eq!(compact(&map), r#"{"k":1}"#);
        let mut int_keyed = BTreeMap::new();
        int_keyed.insert(7u64, "v");
        let error = to_bytes(&int_keyed, false).unwrap_err();
        assert!(
            matches!(error, crate::Error::Custom(ref message) if &**message == "map keys must be strings"),
            "unexpected error: {error:?}"
        );
    }

    /// Hand-written `Serialize` impls can break the SerializeMap key→value
    /// alternation; every violation pattern must surface an error instead of
    /// silently producing malformed JSON5 such as `{"a"1}` or `{"a":1:2}`.
    /// Derived impls and correct hand-written alternation are unaffected.
    #[test]
    fn map_protocol_violations_rejected() {
        use serde::ser::SerializeMap as _;

        enum Violation {
            KeyAfterKey,
            ValueWithoutKey,
            ValueAfterValue,
            DanglingKey,
        }

        impl Serialize for Violation {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                let mut map = serializer.serialize_map(None)?;
                match self {
                    // Every violating call returns early through `?` (or is
                    // `end` itself), so the trailing `end()` is reached only
                    // if the serializer wrongly accepted the violation.
                    Self::KeyAfterKey => {
                        map.serialize_key("a")?;
                        map.serialize_key("b")?;
                        map.end()
                    },
                    Self::ValueWithoutKey => {
                        map.serialize_value(&1)?;
                        map.end()
                    },
                    Self::ValueAfterValue => {
                        map.serialize_key("a")?;
                        map.serialize_value(&1)?;
                        map.serialize_value(&2)?;
                        map.end()
                    },
                    Self::DanglingKey => {
                        map.serialize_key("a")?;
                        map.end()
                    },
                }
            }
        }

        // Correct hand-written alternation still passes in both layouts,
        // mixing serialize_entry with the key/value pair.
        struct WellFormed;
        impl Serialize for WellFormed {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("a", &1)?;
                map.serialize_key("b")?;
                map.serialize_value(&vec![2])?;
                map.end()
            }
        }

        // An empty map closes in the first protocol state.
        struct EmptyMap;
        impl Serialize for EmptyMap {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                serializer.serialize_map(Some(0))?.end()
            }
        }

        let cases = [
            (
                Violation::KeyAfterKey,
                "serialize_key called twice before serialize_value",
            ),
            (
                Violation::ValueWithoutKey,
                "serialize_value called without serialize_key",
            ),
            (
                Violation::ValueAfterValue,
                "serialize_value called without serialize_key",
            ),
            (
                Violation::DanglingKey,
                "map ended with a key missing its value",
            ),
        ];
        for (value, expected) in cases {
            let error = to_bytes(&value, false).unwrap_err();
            assert!(
                matches!(error, crate::Error::Custom(ref message) if &**message == expected),
                "{expected}: unexpected error: {error:?}"
            );
        }

        assert_eq!(compact(&WellFormed), r#"{"a":1,"b":[2]}"#);
        assert_eq!(
            pretty(&WellFormed),
            "{\n  \"a\": 1,\n  \"b\": [\n    2\n  ]\n}"
        );
        assert_eq!(compact(&EmptyMap), "{}");
        assert_eq!(pretty(&EmptyMap), "{}");
    }

    /// A sequence declared with length hint zero pre-closes to `[]`; a late
    /// element reopens it so hand-written impls that lie about the hint still
    /// produce the same bytes as the generic path.
    #[test]
    fn zero_length_seq_hint_reopens() {
        struct LyingSeq;
        impl Serialize for LyingSeq {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                use serde::ser::SerializeSeq as _;
                let mut seq = serializer.serialize_seq(Some(0))?;
                seq.serialize_element(&1)?;
                seq.serialize_element(&2)?;
                seq.end()
            }
        }

        assert_eq!(compact(&LyingSeq), "[1,2]");
        assert_eq!(pretty(&LyingSeq), "[\n  1,\n  2\n]");
        assert_eq!(compact(&Vec::<u8>::new()), "[]");
        assert_eq!(pretty(&Vec::<u8>::new()), "[]");
        let nested = vec![1u8, 2];
        assert_eq!(
            compact(&BTreeMap::from([
                ("empty", Vec::<u8>::new()),
                ("full", nested.clone())
            ])),
            r#"{"empty":[],"full":[1,2]}"#
        );
        assert_eq!(
            pretty(&BTreeMap::from([
                ("empty", Vec::<u8>::new()),
                ("full", nested)
            ])),
            "{\n  \"empty\": [],\n  \"full\": [\n    1,\n    2\n  ]\n}"
        );
    }

    /// Option keys: `Some(inner)` forwards to the inner value; `None` has no
    /// JSON5 key representation and is rejected like other non-strings.
    #[test]
    fn option_map_keys() {
        let mut keys = BTreeMap::new();
        keys.insert(Some("k"), 1);
        keys.insert(Some("z"), 2);
        assert_eq!(compact(&keys), r#"{"k":1,"z":2}"#);
        assert_eq!(pretty(&keys), "{\n  \"k\": 1,\n  \"z\": 2\n}");

        let mut char_key = BTreeMap::new();
        char_key.insert(Some('c'), 1);
        assert_eq!(compact(&char_key), r#"{"c":1}"#);

        let mut with_none = BTreeMap::new();
        with_none.insert(Some("k"), 1);
        with_none.insert(None, 2);
        let error = to_bytes(&with_none, false).unwrap_err();
        assert!(
            matches!(error, crate::Error::Custom(ref message) if &**message == "map keys must be strings"),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn bytes_rejected() {
        // `&[u8]` serializes as a number sequence; `serialize_bytes` is only
        // reached by manual impls (or serde_bytes), so drive it directly.
        struct RawBytes;
        impl Serialize for RawBytes {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                serializer.serialize_bytes(b"x")
            }
        }

        let error = to_bytes(&RawBytes, false).unwrap_err();
        assert!(
            matches!(error, crate::Error::Custom(ref message) if &**message == "binary data is not supported"),
            "unexpected error: {error:?}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CLASS_UNICODE, ESCAPE, ESCAPE_EXPANSION, HEX, SHORT_ESCAPES, copy_bytes,
        copy_bytes_up_to_24, escape_tail, escaped_len, to_vec,
    };
    use crate::value::{Str, Value};

    /// Byte-wise reference encoder for the escaping tests.
    fn reference_escape(bytes: &[u8]) -> Vec<u8> {
        let mut out = vec![b'"'];
        for &b in bytes {
            let class = ESCAPE[usize::from(b)];
            if class == 0 {
                out.push(b);
            } else if class == CLASS_UNICODE {
                out.extend_from_slice(b"\\u00");
                out.push(HEX[usize::from(b >> 4)]);
                out.push(HEX[usize::from(b & 0x0f)]);
            } else {
                out.push(b'\\');
                out.push(SHORT_ESCAPES[usize::from(class)]);
            }
        }
        out.push(b'"');
        out
    }

    /// The expansion table must agree with the per-byte encoder for every
    /// byte value and class.
    #[test]
    fn expansion_table_matches_escape_lengths() {
        let mut buf = [0u8; 8];
        for b in 0..=u8::MAX {
            // SAFETY: `buf` holds the 8-byte table store.
            let written = unsafe { super::escape_byte(buf.as_mut_ptr(), b) };
            let out_len = written.addr() - buf.as_ptr().addr();
            assert_eq!(
                out_len,
                1 + ESCAPE_EXPANSION[usize::from(ESCAPE[usize::from(b)])],
                "byte {b:#04x}"
            );
        }
    }

    /// The sizing scan must equal the serialized byte count exactly across
    /// every escape class, word alignment and distribution, so the reserve
    /// it drives can never be short (or padded).
    #[test]
    fn escaped_len_matches_serialized_output() {
        let mut cases = vec![
            String::new(),
            String::from("plain"),
            String::from("\"\\ \t\n\u{8}\u{c}\r"),
            String::from("\u{0}\u{1}\u{1f}"),
            // Every C0 control byte back to back.
            (0u8..0x20).map(char::from).collect(),
            String::from("é\"é\\é\u{7}é"),
        ];
        for n in 0..24 {
            // Short and six-byte escapes at every alignment in and around
            // the 8-byte SWAR words.
            cases.push(format!("{}\"{}", "a".repeat(n), "b".repeat(16)));
            cases.push(format!("{}\u{5}{}", "a".repeat(16), "b".repeat(n)));
        }
        // Extreme distributions: one escape in a long string, every byte a
        // six-byte escape.
        cases.push(format!("{}\"{}", "a".repeat(1 << 16), "b".repeat(1 << 16)));
        cases.push("\u{1}".repeat(1 << 12));
        for s in &cases {
            assert_eq!(
                escaped_len(s.as_bytes()),
                Some(to_vec(&Value::Str(Str::Static(s))).len()),
                "{s:?}"
            );
        }
    }

    /// The inline short copy must copy every length exactly, including the
    /// overlapping word and half-word paths, without touching guard bytes.
    #[test]
    fn copy_bytes_copies_exact_lengths() {
        const GUARD: u8 = 0xa5;
        let src: Vec<u8> = (0..120u8).collect();
        for n in 0..=96 {
            for src_off in [0usize, 1, 7, 8] {
                let slice = &src[src_off..src_off + n];
                let mut dst = [GUARD; 128];
                // SAFETY: `dst[8..]` holds at least `n` bytes.
                unsafe { copy_bytes(dst.as_mut_ptr().add(8), slice) };
                assert_eq!(&dst[8..8 + n], slice, "n={n} src_off={src_off}");
                assert!(dst[..8].iter().all(|&b| b == GUARD));
                assert!(dst[8 + n..].iter().all(|&b| b == GUARD));
            }
        }
    }

    /// The 24-byte float copy helper must copy every length exactly without
    /// touching guard bytes on either side.
    #[test]
    fn copy_bytes_up_to_24_copies_exact_lengths() {
        const GUARD: u8 = 0xa5;
        let src: Vec<u8> = (0..40u8).collect();
        for n in 0..=24 {
            for src_off in [0usize, 1, 7, 8] {
                let slice = &src[src_off..src_off + n];
                let mut dst = [GUARD; 48];
                // SAFETY: `dst[8..]` holds at least `n` bytes and `n <= 24`.
                unsafe { copy_bytes_up_to_24(dst.as_mut_ptr().add(8), slice) };
                assert_eq!(&dst[8..8 + n], slice, "n={n} src_off={src_off}");
                assert!(dst[..8].iter().all(|&b| b == GUARD));
                assert!(dst[8 + n..].iter().all(|&b| b == GUARD));
            }
        }
    }

    /// Serialized strings must match the byte-wise reference across every
    /// escape class, length and word alignment, including the SIMD clean path
    /// for multibyte UTF-8 and the prefix-resuming dirty path.
    #[test]
    fn serialized_strings_match_reference() {
        let mut cases = vec![
            String::new(),
            String::from("plain"),
            String::from("\"\\ \t\n\u{8}\u{c}\r"),
            String::from("\u{0}\u{1}\u{1f}"),
            // Every C0 control byte back to back.
            (0u8..0x20).map(char::from).collect(),
            String::from("é\"é\\é\u{7}é"),
        ];
        for n in 0..72 {
            // Short and six-byte escapes at every alignment in and around the
            // 8-, 16- and 32-byte scan chunks.
            cases.push(format!("{}\"{}", "a".repeat(n), "b".repeat(20)));
            cases.push(format!("{}\u{5}{}", "a".repeat(24), "b".repeat(n)));
            cases.push("é".repeat(n));
            cases.push(format!("{}x{}", "é".repeat(n), "y".repeat(n % 9)));
        }
        // Lengths around the direct worst-case reservation and short-suffix
        // dispatch boundaries.
        for n in [255, 256, 257, 511, 512, 513] {
            cases.push(format!("{}\"", "a".repeat(n)));
            cases.push(format!("{}\"{}", "a".repeat(n), "b".repeat(40)));
        }
        // Extreme distributions: one escape late in a long string, every byte a
        // six-byte escape.
        cases.push(format!("{}\"{}", "a".repeat(1 << 12), "b".repeat(1 << 12)));
        cases.push("\u{1}".repeat(1 << 10));
        for s in &cases {
            let bytes = s.as_bytes();
            let expected = reference_escape(bytes);
            assert_eq!(to_vec(&Value::Str(Str::Static(s))), expected, "{s:?}");
            // Resume the escaping core after each clean word prefix the clean
            // scan can hand off.
            let first_dirty = bytes
                .iter()
                .position(|&b| ESCAPE[usize::from(b)] != 0)
                .unwrap_or(bytes.len());
            for from in (0..=first_dirty).step_by(8) {
                let mut out = Vec::with_capacity(expected.len());
                out.push(b'"');
                out.extend_from_slice(&bytes[..from]);
                out.reserve((bytes.len() - from) * 6 + 8);
                // SAFETY: the reserve covers the worst-case expansion, and the
                // pointer is taken after the reserve.
                let w = unsafe {
                    escape_tail(
                        out.as_mut_ptr().add(out.len()),
                        bytes,
                        from,
                        super::copy_clean_swar,
                    )
                };
                // SAFETY: `escape_tail` initialized bytes up to `w`.
                unsafe { out.set_len(w.addr() - out.as_ptr().addr()) };
                out.push(b'"');
                assert_eq!(out, expected, "{s:?} from={from}");
            }
        }
    }
}
