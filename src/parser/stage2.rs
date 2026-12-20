//! Stage 2: semantic parser over the structural index produced by stage 1.
//!
//! Walks the index with an explicit container stack (no recursion), enforces
//! JSON5 grammar and container shape, and builds a [`Value`] borrowing from
//! the input bytes.
//!
//! Everything between index entries is separators (whitespace or comments),
//! already classified by stage 1, so only bytes at entry offsets plus string
//! and token bodies are inspected here.

use crate::{
    Error, Result,
    parser::{
        number,
        stage1::{CLASSES, Span, class, decode_seq, is_unicode_whitespace, token_end},
    },
    value::{MAX_DEPTH, Map, Str, Value},
};

/// Object member state machine.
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

enum Frame<'a> {
    Array {
        items: Vec<Value<'a>>,
        after_element: bool,
    },
    Object {
        map: Map<'a>,
        state: ObjState,
        pending_key: Option<Str<'a>>,
    },
}

/// Syntax-error constructor. Cold: keeps error paths out of the hot loop's
/// instruction stream.
#[cold]
fn syntax(message: &str, offset: usize) -> Error {
    Error::Syntax {
        message: message.into(),
        offset,
    }
}

/// Dense handler class for each input byte at an index entry: structural and
/// quote bytes map to 0..=6, everything else (token starts and high-bit
/// leads) to class 7. Keeping every table value inside the arm range lets the
/// dispatch use a single jump table.
const BYTE_CLASS_DEFAULT: u8 = 7;
const BYTE_CLASS: [u8; 256] = build_byte_class();

const fn build_byte_class() -> [u8; 256] {
    let mut t = [BYTE_CLASS_DEFAULT; 256];
    t[b'[' as usize] = 0;
    t[b'{' as usize] = 1;
    t[b'}' as usize] = 2;
    t[b']' as usize] = 3;
    t[b',' as usize] = 4;
    t[b':' as usize] = 5;
    t[b'"' as usize] = 6;
    t[b'\'' as usize] = 6;
    t
}

/// Build a DOM from the structural `index` and the clean-string `spans` of
/// stage 1 over `bytes`.
///
/// Arrays grow from empty and no container is sized from the
/// [`super::container_counts`] hints: pre-sizing from those hints was tried
/// in five variants (exact hints, min-filtered, power-of-two-rounded,
/// threshold-gated, pooled table) and each one benched DOM citm_catalog
/// 22-27% slower than the grow path when measured right after another
/// document in the same process (first-in-process the same builds won
/// 5-15%), while the serde path using the identical hints and table never
/// showed the effect. Objects instead start from a fixed capacity of 8:
/// that covers typical objects without a table resize while the entries
/// allocation stays in the allocator's small-chunk fast path, whereas
/// larger fixed capacities (14) regressed citm_catalog and json5.
pub(crate) fn build<'a>(bytes: &'a [u8], index: &[u32], spans: &[Span]) -> Result<Value<'a>> {
    // Clean-span cursor: spans are ordered by opening offset and every
    // string open consumes at most the head.
    let mut spans = spans;
    let Some(&first) = index.first() else {
        return Err(Error::UnexpectedEof {
            offset: bytes.len(),
        });
    };
    // Stage-1 entries are always valid input positions (< bytes.len()); the
    // widening cast is lossless (usize is at least 32 bits).
    let first_off = first as usize;
    debug_assert!(first_off < bytes.len());
    let first_b = unsafe { *bytes.get_unchecked(first_off) };
    // Typical documents nest shallower than this; one upfront allocation
    // covers the whole walk.
    let mut stack: Vec<Frame<'a>> = Vec::with_capacity(16);
    // The root scalar cases finish immediately; containers push their first
    // frame below and enter the nested walk.
    match first_b {
        b'}' => {
            return Err(Error::UnexpectedChar {
                byte: b'}',
                offset: first_off,
            });
        },
        b']' => {
            return Err(Error::UnexpectedChar {
                byte: b']',
                offset: first_off,
            });
        },
        b',' => {
            return Err(Error::UnexpectedChar {
                byte: b',',
                offset: first_off,
            });
        },
        b':' => {
            return Err(Error::UnexpectedChar {
                byte: b':',
                offset: first_off,
            });
        },
        b'"' | b'\'' => {
            let s = parse_string_spanned(bytes, first_off, &mut spans)?;
            return finish_root(index, 1, Value::Str(s));
        },
        b'[' | b'{' => {},
        _ => {
            let v = parse_bare_value(bytes, first_off, first_b)?;
            return finish_root(index, 1, v);
        },
    }
    if first_b == b'[' {
        stack.push(Frame::Array {
            items: Vec::new(),
            after_element: false,
        });
    } else {
        stack.push(Frame::Object {
            map: Map::with_capacity(8),
            state: ObjState::KeyOrClose,
            pending_key: None,
        });
    }
    // Pointer to the innermost frame, kept in step with `stack`: pushes
    // refresh it after possible reallocation, pops step it back. The nested
    // walk always runs with at least one frame on the stack, so the per-entry
    // frame lookup never reloads the vector length or recomputes the element
    // offset.
    let mut top = unsafe { stack.as_mut_ptr().add(stack.len() - 1) };
    let len = index.len();
    let mut idx = 1_usize;
    while idx < len {
        // SAFETY: `idx < len` stays inside the index slice.
        let off = index[idx] as usize;
        idx += 1;
        // SAFETY: `off` is a stage-1 entry over this same `bytes`.
        debug_assert!(off < bytes.len());
        let b = unsafe { *bytes.get_unchecked(off) };
        let class = BYTE_CLASS[b as usize];
        // SAFETY: every BYTE_CLASS entry is in 0..=7, so the dispatch jump
        // table needs no range check.
        unsafe { core::hint::assert_unchecked(class <= 7) };
        match class {
            0 => {
                // SAFETY: `top` points at the live innermost frame.
                check_value_position(unsafe { &*top }, off)?;
                let depth = stack.len();
                if depth >= MAX_DEPTH {
                    return Err(Error::DepthLimitExceeded {
                        limit: MAX_DEPTH,
                        offset: off,
                    });
                }
                stack.push(Frame::Array {
                    items: Vec::new(),
                    after_element: false,
                });
                // SAFETY: the push stored the frame at index `depth` in the
                // (possibly reallocated) vector.
                top = unsafe { stack.as_mut_ptr().add(depth) };
            },
            1 => {
                // SAFETY: `top` points at the live innermost frame.
                check_value_position(unsafe { &*top }, off)?;
                let depth = stack.len();
                if depth >= MAX_DEPTH {
                    return Err(Error::DepthLimitExceeded {
                        limit: MAX_DEPTH,
                        offset: off,
                    });
                }
                stack.push(Frame::Object {
                    map: Map::with_capacity(8),
                    state: ObjState::KeyOrClose,
                    pending_key: None,
                });
                // SAFETY: the push stored the frame at index `depth` in the
                // (possibly reallocated) vector.
                top = unsafe { stack.as_mut_ptr().add(depth) };
            },
            2 => {
                // SAFETY: `top` points at the live innermost frame.
                match unsafe { &*top } {
                    Frame::Object {
                        state: ObjState::KeyOrClose | ObjState::CommaOrClose,
                        ..
                    } => {},
                    Frame::Object {
                        state: ObjState::Colon,
                        ..
                    } => return Err(syntax("expected ':'", off)),
                    Frame::Object {
                        state: ObjState::Value,
                        ..
                    } => return Err(syntax("expected value", off)),
                    _ => {
                        return Err(Error::UnexpectedChar {
                            byte: b'}',
                            offset: off,
                        });
                    },
                }
                // SAFETY: the frame was just matched as an Object and is
                // about to be removed from the vector.
                let frame = unsafe { top.read() };
                let depth = stack.len() - 1;
                // SAFETY: `depth < stack.len()` and the moved-out frame's
                // length slot is removed so it is not dropped twice.
                unsafe { stack.set_len(depth) };
                let Frame::Object { map, .. } = frame else {
                    unreachable!("frame kind checked above");
                };
                if depth == 0 {
                    return finish_root(index, idx, Value::Object(map));
                }
                // SAFETY: `depth > 0` leaves a parent frame below the popped
                // slot; it is still inside the same allocation.
                top = unsafe { top.sub(1) };
                // SAFETY: `top` points at the live parent frame.
                deliver_array_fast(unsafe { &mut *top }, Value::Object(map));
            },
            3 => {
                // SAFETY: `top` points at the live innermost frame.
                if !matches!(unsafe { &*top }, Frame::Array { .. }) {
                    return Err(match unsafe { &*top } {
                        Frame::Object {
                            state: ObjState::Colon,
                            ..
                        } => syntax("expected ':'", off),
                        Frame::Object {
                            state: ObjState::Value,
                            ..
                        } => syntax("expected value", off),
                        _ => Error::UnexpectedChar {
                            byte: b']',
                            offset: off,
                        },
                    });
                }
                // SAFETY: the frame was just matched as an Array and is
                // about to be removed from the vector.
                let frame = unsafe { top.read() };
                let depth = stack.len() - 1;
                // SAFETY: `depth < stack.len()` and the moved-out frame's
                // length slot is removed so it is not dropped twice.
                unsafe { stack.set_len(depth) };
                let Frame::Array { items, .. } = frame else {
                    unreachable!("frame kind checked above");
                };
                if depth == 0 {
                    return finish_root(index, idx, Value::Array(items));
                }
                // SAFETY: `depth > 0` leaves a parent frame below the popped
                // slot; it is still inside the same allocation.
                top = unsafe { top.sub(1) };
                // SAFETY: `top` points at the live parent frame.
                deliver_array_fast(unsafe { &mut *top }, Value::Array(items));
            },
            4 => {
                // SAFETY: `top` points at the live innermost frame.
                match unsafe { &mut *top } {
                    Frame::Array { after_element, .. } if *after_element => {
                        *after_element = false;
                    },
                    Frame::Object { state, .. } if *state == ObjState::CommaOrClose => {
                        *state = ObjState::KeyOrClose;
                    },
                    Frame::Object {
                        state: ObjState::Colon,
                        ..
                    } => return Err(syntax("expected ':'", off)),
                    Frame::Object {
                        state: ObjState::Value,
                        ..
                    } => return Err(syntax("expected value", off)),
                    _ => {
                        return Err(Error::UnexpectedChar {
                            byte: b',',
                            offset: off,
                        });
                    },
                }
            },
            5 => {
                // SAFETY: `top` points at the live innermost frame.
                match unsafe { &mut *top } {
                    Frame::Object { state, .. } if *state == ObjState::Colon => {
                        *state = ObjState::Value;
                    },
                    _ => {
                        return Err(Error::UnexpectedChar {
                            byte: b':',
                            offset: off,
                        });
                    },
                }
            },
            6 => {
                // A quoted string is a key only in key position; every other
                // position is validated before parsing so a misplaced string
                // reports the structural error instead of its own parse error
                // (the serde path checks the state first too).
                // SAFETY: `top` points at the live innermost frame.
                let is_key = matches!(unsafe { &*top }, Frame::Object {
                    state: ObjState::KeyOrClose,
                    ..
                });
                if !is_key {
                    // SAFETY: `top` points at the live innermost frame.
                    check_value_position(unsafe { &*top }, off)?;
                }
                let s = parse_string_spanned(bytes, off, &mut spans)?;
                if is_key {
                    // SAFETY: `is_key` matched an Object frame in
                    // KeyOrClose state; `stack` was not touched since.
                    let Frame::Object {
                        state, pending_key, ..
                    } = (unsafe { &mut *top })
                    else {
                        unreachable!("is_key implies an object frame");
                    };
                    *state = ObjState::Colon;
                    *pending_key = Some(s);
                } else {
                    // SAFETY: `top` points at the live innermost frame.
                    deliver_array_fast(unsafe { &mut *top }, Value::Str(s));
                }
            },
            7 => {
                // SAFETY: `top` points at the live innermost frame.
                if let Frame::Object { state, .. } = unsafe { &mut *top }
                    && *state == ObjState::KeyOrClose
                {
                    // Unquoted number keys are invalid.
                    if matches!(b, b'+' | b'-' | b'.' | b'0'..=b'9') {
                        return Err(syntax("expected identifier or string key", off));
                    }
                    let key = parse_identifier_at(bytes, off)?;
                    // SAFETY: `top` still points at the same live frame;
                    // parsing the key does not touch `stack`.
                    let Frame::Object {
                        state, pending_key, ..
                    } = (unsafe { &mut *top })
                    else {
                        unreachable!("key position implies an object frame");
                    };
                    *state = ObjState::Colon;
                    *pending_key = Some(key);
                    continue;
                }
                // SAFETY: `top` points at the live innermost frame.
                check_value_position(unsafe { &*top }, off)?;
                let v = if number::is_num_start(b) {
                    number::parse_at(bytes, off)?
                } else if let Some(k) = keyword_value(bytes, off, b) {
                    k.into_value()
                } else {
                    let end = token_end(bytes, off);
                    token_value(&bytes[off..end], off)?
                };
                // SAFETY: `top` points at the live innermost frame.
                deliver_array_fast(unsafe { &mut *top }, v);
            },
            _ => unreachable!("BYTE_CLASS maps into 0..=7"),
        }
    }
    Err(Error::UnexpectedEof {
        offset: bytes.len(),
    })
}

/// Finish a top-level value: only separators may follow, so any further
/// index entry is a trailing-character error at its offset.
fn finish_root<'a>(index: &[u32], next: usize, value: Value<'a>) -> Result<Value<'a>> {
    if let Some(&entry) = index.get(next) {
        return Err(Error::TrailingCharacters {
            offset: entry as usize,
        });
    }
    Ok(value)
}

/// Parse the bare-token value starting at `off` with first byte `b`.
#[inline]
fn parse_bare_value(bytes: &[u8], off: usize, b: u8) -> Result<Value<'static>> {
    if number::is_num_start(b) {
        number::parse_at(bytes, off)
    } else if let Some(k) = keyword_value(bytes, off, b) {
        Ok(k.into_value())
    } else {
        let end = token_end(bytes, off);
        token_value(&bytes[off..end], off)
    }
}

/// Verify the innermost container accepts the start of a value here.
fn check_value_position(top: &Frame<'_>, off: usize) -> Result<()> {
    match top {
        Frame::Array {
            after_element: false,
            ..
        }
        | Frame::Object {
            state: ObjState::Value,
            ..
        } => Ok(()),
        Frame::Array { .. } => Err(syntax("expected ',' or ']'", off)),
        Frame::Object {
            state: ObjState::KeyOrClose,
            ..
        } => Err(syntax("expected identifier or string key", off)),
        Frame::Object {
            state: ObjState::Colon,
            ..
        } => Err(syntax("expected ':'", off)),
        Frame::Object {
            state: ObjState::CommaOrClose,
            ..
        } => Err(syntax("expected ',' or '}'", off)),
    }
}

/// Attach a value to an object parent frame.
fn deliver_object<'a>(top: &mut Frame<'a>, v: Value<'a>) {
    match top {
        Frame::Object {
            map,
            state,
            pending_key,
        } => {
            let key = pending_key
                .take()
                .expect("member value without a pending key");
            // IndexMap::insert keeps the first position and the last value.
            map.insert(key, v);
            *state = ObjState::CommaOrClose;
        },
        Frame::Array { .. } => unreachable!("array deliveries are handled inline"),
    }
}

/// Attach a value at a call site whose parent is usually an array: the frame
/// check and array push are inlined while object delivery falls back to
/// [`deliver_object`].
#[inline]
fn deliver_array_fast<'a>(top: &mut Frame<'a>, v: Value<'a>) {
    if let Frame::Array {
        items,
        after_element,
    } = top
    {
        push_array_item(items, after_element, v);
        return;
    }
    deliver_object(top, v);
}

/// Append one array element. The first push on an empty array otherwise goes
/// through the generic growth routine for the initial capacity; allocate that
/// first block directly. Empty arrays still allocate nothing. The old vector
/// owns no allocation, so overwriting it skips the drop glue the assignment
/// would emit. Past 16 elements the capacity quadruples, cutting the
/// reallocation and element copies of large arrays; shorter arrays keep
/// doubling so common small arrays stay compact.
#[inline]
fn push_array_item<'a>(items: &mut Vec<Value<'a>>, after_element: &mut bool, v: Value<'a>) {
    let len = items.len();
    if len == items.capacity() {
        if len == 0 {
            // SAFETY: `len == capacity == 0` means the vector owns no
            // storage.
            unsafe { core::ptr::write(items, Vec::with_capacity(4)) };
        } else if len >= 16 {
            items.reserve(len.saturating_mul(3));
        } else {
            items.reserve(1);
        }
    }
    // SAFETY: capacity exceeds the length after the growth check above, so
    // the slot at `len` is uninitialized; writing it and publishing the new
    // length moves `v` into the vector.
    unsafe {
        items.as_mut_ptr().add(len).write(v);
        items.set_len(len + 1);
    }
    *after_element = true;
}

/// A keyword literal decoded by [`keyword_value`]: returned compactly instead
/// of an `Option<Value>`, whose large return slot would be written in full on
/// every match.
#[derive(Clone, Copy)]
enum Keyword {
    Null,
    Bool(bool),
}

impl Keyword {
    /// Out of line so building `Value` here does not change the register
    /// allocation of the stage-2 hot loop's number path.
    #[inline(never)]
    fn into_value(self) -> Value<'static> {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(b),
        }
    }
}

/// Interpret `true` / `false` / `null` keywords by direct comparison at the
/// entry offset, skipping the token_end scan and slice. `None` for anything
/// else (numbers, longer or shorter misspellings), which falls back to
/// [`token_value`] for the exact canonical behavior.
fn keyword_value(bytes: &[u8], off: usize, first: u8) -> Option<Keyword> {
    const TRUE: u32 = u32::from_le_bytes(*b"true");
    const NULL: u32 = u32::from_le_bytes(*b"null");
    const FALS: u32 = u32::from_le_bytes(*b"fals");
    let (len, expected) = match first {
        b't' => (4, TRUE),
        b'n' => (4, NULL),
        b'f' => (5, FALS),
        _ => return None,
    };
    // The caller read `first` at `off`, so `off < bytes.len()`.
    if bytes.len() - off < 4 {
        return None;
    }
    // SAFETY: `off + 4 <= bytes.len()`.
    let head = u32::from_le(unsafe { bytes.as_ptr().add(off).cast::<u32>().read_unaligned() });
    if head != expected {
        return None;
    }
    let end = off + len;
    if len == 5 && bytes.get(off + 4) != Some(&b'e') {
        return None;
    }
    // A keyword must be the whole token: a following token byte (ASCII class
    // or any high byte) means a longer run like `truex` and takes the slow
    // path, which reports it exactly as before.
    let whole = match bytes.get(end) {
        None => true,
        Some(&b) if b < 0x80 => CLASSES[b as usize] & class::TOKEN == 0,
        Some(_) => false,
    };
    whole.then_some(match first {
        b't' => Keyword::Bool(true),
        b'f' => Keyword::Bool(false),
        _ => Keyword::Null,
    })
}

/// Interpret a bare token in value position.
pub(crate) fn token_value(tok: &[u8], off: usize) -> Result<Value<'static>> {
    match tok {
        b"true" => Ok(Value::Bool(true)),
        b"false" => Ok(Value::Bool(false)),
        b"null" => Ok(Value::Null),
        b"Infinity" => Ok(Value::F64(f64::INFINITY)),
        b"NaN" => Ok(Value::F64(f64::NAN)),
        _ => match tok.first() {
            Some(&(b'+' | b'-' | b'.' | b'0'..=b'9')) => number::parse(tok, off),
            // Source-exact keyword matching: escaped spellings do not count.
            _ => Err(syntax("unknown literal", off)),
        },
    }
}

/// End of the identifier span: the token boundary in `bytes`, or the
/// precomputed end of a token slice.
#[derive(Clone, Copy)]
enum IdentEnd {
    Token,
    At(usize),
}

/// Parse the token starting at `off` as an unquoted object key, scanning to
/// its token boundary in place.
pub(crate) fn parse_identifier_at(bytes: &[u8], off: usize) -> Result<Str<'_>> {
    parse_identifier_bounded(bytes, off, IdentEnd::Token)
}

/// Parse the bare token `bytes[off..end]` as an unquoted object key. Starts
/// with `[A-Za-z_$]`, a non-ASCII code point or a `\uXXXX` escape; continues
/// with identifier bytes, non-ASCII code points and more `\uXXXX` escapes.
pub(crate) fn parse_identifier(bytes: &[u8], off: usize, end: usize) -> Result<Str<'_>> {
    parse_identifier_bounded(bytes, off, IdentEnd::At(end))
}

/// Length of the leading ASCII identifier run in an 8-byte word, SWAR style:
/// the high bit of a lane is set exactly for `[A-Za-z0-9_$]`. The caller
/// guarantees every lane is ASCII, so the range adds never carry across
/// lanes.
#[inline]
fn leading_ident(word: u64) -> usize {
    const HI: u64 = 0x8080_8080_8080_8080;
    const ONES: u64 = 0x0101_0101_0101_0101;
    const fn eq(w: u64, c: u8) -> u64 {
        let diff = w ^ ((c as u64) * ONES);
        !((diff + 0x7f7f_7f7f_7f7f_7f7f) & HI)
    }
    let digits = (word + 0x5050_5050_5050_5050) & !(word + 0x4646_4646_4646_4646) & HI;
    let upper = (word + 0x3f3f_3f3f_3f3f_3f3f) & !(word + 0x2525_2525_2525_2525) & HI;
    let lower = (word + 0x1f1f_1f1f_1f1f_1f1f) & !(word + 0x0505_0505_0505_0505) & HI;
    let ident = digits | upper | lower | eq(word, b'$') | eq(word, b'_');
    (!ident & HI).trailing_zeros() as usize / 8
}

fn parse_identifier_bounded(bytes: &[u8], off: usize, bound: IdentEnd) -> Result<Str<'_>> {
    // Bytes since the end of the previous escape are appended as one raw
    // segment when the next escape starts, and once more after the loop, so
    // no segment between or after escapes is dropped.
    let mut out: Option<String> = None;
    let mut last = off;
    let mut i = off;
    let end = match bound {
        IdentEnd::Token => bytes.len(),
        IdentEnd::At(end) => end.min(bytes.len()),
    };
    while i < end {
        // Fast-forward ASCII identifier runs a whole 8-byte word at a time;
        // the scalar body handles the first non-identifier byte (escape,
        // error or token boundary).
        if i + 8 <= end {
            // SAFETY: `i + 8 <= end <= bytes.len()`.
            let word = unsafe { bytes.as_ptr().add(i).cast::<u64>().read_unaligned() };
            if word & 0x8080_8080_8080_8080 == 0 {
                let run = leading_ident(u64::from_le(word));
                if run == 8 {
                    i += 8;
                    continue;
                }
                i += run;
            }
        }
        // SAFETY: `i < end <= bytes.len()`, so the read is in bounds.
        let b = unsafe { *bytes.get_unchecked(i) };
        let flags = CLASSES[b as usize];
        if flags & class::IDENT != 0 {
            i += 1;
        } else if b == b'\\' {
            // Only \u escapes are legal in identifiers.
            if bytes.get(i + 1) != Some(&b'u') {
                return Err(Error::InvalidEscape { offset: i });
            }
            let (c, next) = decode_unicode_escape(bytes, i)?;
            // The slice length (`At`) is a capacity upper bound: a 6-byte
            // escape decodes to at most 3 UTF-8 bytes (a surrogate pair:
            // 12 to 4). An in-place scan has no known end yet; the raw
            // prefix plus headroom covers typical keys without a regrowth.
            let capacity = match bound {
                IdentEnd::At(end) => end - off,
                IdentEnd::Token => (i - off).max(16),
            };
            let o = out.get_or_insert_with(|| String::with_capacity(capacity));
            o.push_str(str_slice(bytes, last, i));
            o.push(c);
            last = next;
            i = next;
        } else if b < 0x80 {
            // An in-place scan stops at the token boundary; a token slice
            // ends by contract, so a non-identifier byte is an error.
            if matches!(bound, IdentEnd::Token) && flags & class::TOKEN == 0 {
                break;
            }
            return Err(Error::UnexpectedChar { byte: b, offset: i });
        } else {
            let (cp, len) = decode_seq(bytes, i).ok_or(Error::InvalidUtf8 { offset: i })?;
            // Unicode whitespace cannot occur inside a token (stage 1 stops
            // there); reject defensively rather than silently accept.
            if is_unicode_whitespace(cp) {
                if matches!(bound, IdentEnd::Token) {
                    break;
                }
                return Err(Error::UnexpectedChar { byte: b, offset: i });
            }
            i += len;
        }
    }
    if let Some(o) = out.as_mut() {
        o.push_str(str_slice(bytes, last, i));
    }
    Ok(match out {
        Some(o) => Str::Dynamic(o),
        None => Str::Static(str_slice(bytes, off, i)),
    })
}

/// Parse the string whose opening quote is at `open`, borrowing directly
/// when the stage-1 span cursor's head matches `open`: a clean span's
/// content `bytes[open + 1..close]` is exactly what [`parse_string`] would
/// return (no backslash means no escape processing and no line-continuation
/// or terminator checks can fail), minus its re-scan of the content. The
/// cursor only advances on a match: spans are ordered by opening offset, so
/// the head belongs to some later string whenever it mismatches, and the
/// full parse covers everything else.
pub(crate) fn parse_string_spanned<'a>(
    bytes: &'a [u8],
    open: usize,
    spans: &mut &[Span],
) -> Result<Str<'a>> {
    if let Some(Span { open: o, close }) = spans.first()
        && *o as usize == open
    {
        *spans = &spans[1..];
        return Ok(Str::Static(str_slice(bytes, open + 1, *close as usize)));
    }
    parse_string(bytes, open).map(|(s, _)| s)
}

/// Parse the string whose opening quote is at `open`. Returns the string and
/// the position just past the closing quote.
pub(crate) fn parse_string(bytes: &[u8], open: usize) -> Result<(Str<'_>, usize)> {
    let quote = bytes[open];
    let mut i = open + 1;
    let mut u = Unescape::new(bytes, i);
    loop {
        // Locate the next quote, backslash or raw line terminator.
        let Some(hit) = find_interest(bytes, i, quote) else {
            return Err(Error::UnterminatedString { offset: open });
        };
        u.push_raw(i, hit);
        // SAFETY: `find_interest` only returns offsets inside `bytes`.
        let b = unsafe { *bytes.get_unchecked(hit) };
        if b == quote {
            return Ok((u.finish(hit), hit + 1));
        }
        if b == b'\\' {
            i = process_escape(bytes, hit, &mut u)?;
            continue;
        }
        // Raw LF/CR are illegal; raw U+2028/U+2029 never trigger this scan
        // and stay in the content. The other low control bytes the interest
        // mask flags are ordinary content.
        if b == b'\n' || b == b'\r' {
            return Err(Error::UnexpectedChar {
                byte: b,
                offset: hit,
            });
        }
        u.push_raw(hit, hit + 1);
        i = hit + 1;
    }
}

/// Offset of the first byte of interest to the string scanner at or after
/// `from`: the closing `quote`, a backslash, or a low control byte (`0x00..=0x0D`,
/// which covers the raw LF/CR terminators; [`parse_string`] steps over the
/// other control bytes as content).
/// Single SWAR pass over little-endian words, 16 bytes (two u64) per
/// iteration; on a hit the first half with a match is picked and located
/// within by its first set high bit. Class-table tail for the final partial
/// stretch. Measured faster than a memchr3+memchr pair on string-heavy
/// corpora: the CR scan must stay bounded by the first quote/backslash/LF
/// hit (an unbounded one made the parse quadratic), so the memchr form pays
/// two passes and two call setups per string.
fn find_interest(bytes: &[u8], from: usize, quote: u8) -> Option<usize> {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIBITS: u64 = 0x8080_8080_8080_8080;
    const BS: u64 = 0x5c5c_5c5c_5c5c_5c5c;
    /// Byte-wise subtract of `0x0E`: the high bit of each lane is set for
    /// that lane's original byte <= 0x0D, or for a longer ASCII byte right
    /// above a flagged one due to the borrow. A borrow only travels to more
    /// significant lanes, so the lowest flagged byte is always a real one.
    const CONTROL_MAX: u64 = 0x0e0e_0e0e_0e0e_0e0e;
    /// Nonzero in the high bit of every byte that is zero in `x`.
    const fn has_zero(x: u64) -> u64 {
        x.wrapping_sub(ONES) & !x & HIBITS
    }
    /// Interest mask of one word: quote, backslash, or a byte <= 0x0D
    /// (covers the LF/CR terminators; other control bytes are content and
    /// are stepped over one at a time).
    const fn interest_mask(w: u64, q: u64) -> u64 {
        has_zero(w ^ q) | has_zero(w ^ BS) | (w.wrapping_sub(CONTROL_MAX) & !w & HIBITS)
    }
    // Consecutive escapes and the closing quote hit on the current byte
    // often enough to answer before the SWAR word scan.
    let mut i = from;
    if i < bytes.len() {
        // SAFETY: `i < bytes.len()`.
        let b = unsafe { *bytes.get_unchecked(i) };
        if b == b'\\' || b == quote {
            return Some(i);
        }
    }
    let q = ONES * u64::from(quote);
    while i + 16 <= bytes.len() {
        // `from_le` pins the word order, so trailing_zeros/8 is the first
        // matching byte regardless of the host endianness. The loop bound
        // guarantees both 8-byte loads stay inside the slice.
        // SAFETY: `i + 16 <= bytes.len()`.
        let w0 = unsafe { bytes.as_ptr().add(i).cast::<u64>().read_unaligned() };
        let m0 = interest_mask(u64::from_le(w0), q);
        if m0 != 0 {
            return Some(i + (m0.trailing_zeros() / 8) as usize);
        }
        // SAFETY: `i + 16 <= bytes.len()` covers the second word.
        let w1 = unsafe { bytes.as_ptr().add(i + 8).cast::<u64>().read_unaligned() };
        let m1 = interest_mask(u64::from_le(w1), q);
        if m1 != 0 {
            return Some(i + 8 + (m1.trailing_zeros() / 8) as usize);
        }
        i += 16;
    }
    let interest = class::BACKSLASH
        | if quote == b'"' {
            class::DQUOTE
        } else {
            class::SQUOTE
        };
    bytes[i..]
        .iter()
        .position(|&b| b <= 0x0d || CLASSES[b as usize] & interest != 0)
        .map(|k| i + k)
}

/// Handle the escape whose backslash is at `esc`; returns the position just
/// past the escape.
fn process_escape(bytes: &[u8], esc: usize, u: &mut Unescape<'_>) -> Result<usize> {
    let n = *bytes
        .get(esc + 1)
        .ok_or(Error::InvalidEscape { offset: esc })?;
    match n {
        b'b' => u.push_ascii(esc, 0x08),
        b'f' => u.push_ascii(esc, 0x0c),
        b'n' => u.push_ascii(esc, b'\n'),
        b'r' => u.push_ascii(esc, b'\r'),
        b't' => u.push_ascii(esc, b'\t'),
        b'v' => u.push_ascii(esc, 0x0b),
        b'\'' | b'"' | b'\\' => u.push_ascii(esc, n),
        b'0' => {
            // \0 may not be followed by a decimal digit: \01 would be a
            // legacy octal escape, which JSON5 does not have.
            if bytes.get(esc + 2).is_some_and(u8::is_ascii_digit) {
                return Err(Error::InvalidEscape { offset: esc });
            }
            u.push_ascii(esc, 0);
        },
        // Decimal digits are not NonEscapeCharacters in the JSON5 grammar
        // (the production excludes EscapeCharacter, which contains
        // DecimalDigit), so \1..\9 are errors, not the digit itself; json5-js
        // rejects them too.
        b'1'..=b'9' => return Err(Error::InvalidEscape { offset: esc }),
        b'x' => {
            let mut v = 0_u32;
            for k in 2..4 {
                let d = bytes
                    .get(esc + k)
                    .copied()
                    .ok_or(Error::InvalidEscape { offset: esc })?;
                v = v * 16
                    + u32::from(number::hex_val(d).ok_or(Error::InvalidEscape { offset: esc })?);
            }
            if v < 0x80 {
                #[allow(clippy::cast_possible_truncation)] // `v < 0x80`
                u.push_ascii(esc, v as u8);
            } else {
                u.push_char(esc, char::from_u32(v).expect("value below 0xD800"));
            }
            return Ok(esc + 4);
        },
        b'u' => {
            let (c, next) = decode_unicode_escape(bytes, esc)?;
            u.push_char(esc, c);
            return Ok(next);
        },
        // Line continuations: LF, CR (optionally CRLF), LS, PS produce
        // nothing, but they still force the owned buffer: the value no
        // longer equals a contiguous input slice.
        b'\n' => {
            u.split_at(esc);
            return Ok(esc + 2);
        },
        b'\r' => {
            u.split_at(esc);
            return Ok(if bytes.get(esc + 2) == Some(&b'\n') {
                esc + 3
            } else {
                esc + 2
            });
        },
        // Any other \c produces c.
        _ if n < 0x80 => u.push_ascii(esc, n),
        _ => {
            let (cp, len) =
                decode_seq(bytes, esc + 1).ok_or(Error::InvalidUtf8 { offset: esc + 1 })?;
            if cp == 0x2028 || cp == 0x2029 {
                u.split_at(esc);
            } else {
                u.push_char(
                    esc,
                    char::from_u32(cp).ok_or(Error::InvalidUtf8 { offset: esc + 1 })?,
                );
            }
            return Ok(esc + 1 + len);
        },
    }
    Ok(esc + 2)
}

/// Decode a `\uXXXX` escape whose backslash is at `esc`. A high surrogate
/// must be immediately followed by a `\uXXXX` low surrogate; the pair is
/// combined. Returns the char and the position just past the escape.
#[inline(always)]
#[allow(clippy::inline_always)] // removes the per-escape call and Result frame
fn decode_unicode_escape(bytes: &[u8], esc: usize) -> Result<(char, usize)> {
    let invalid = || Error::InvalidUnicodeEscape { offset: esc };
    let hi = hex4(bytes, esc + 2).ok_or_else(invalid)?;
    // Relative offset from 0xD800: values below 0x800 are surrogates
    // (high 0x000..=0x3FF, low 0x400..=0x7FF), everything else is a BMP
    // scalar value.
    let surrogate = hi.wrapping_sub(0xd800);
    if surrogate >= 0x800 {
        // SAFETY: `hi` is outside the surrogate range, so it is a valid
        // Unicode scalar value.
        return Ok((unsafe { char::from_u32_unchecked(u32::from(hi)) }, esc + 6));
    }
    if surrogate < 0x400 {
        if bytes.get(esc + 6) != Some(&b'\\') || bytes.get(esc + 7) != Some(&b'u') {
            return Err(invalid());
        }
        let lo = hex4(bytes, esc + 8).ok_or_else(invalid)?;
        if !(0xdc00..=0xdfff).contains(&lo) {
            return Err(invalid());
        }
        let c = 0x1_0000 + u32::from(hi - 0xd800) * 0x400 + u32::from(lo - 0xdc00);
        Ok((
            char::from_u32(c).expect("a surrogate pair decodes to a scalar value"),
            esc + 12,
        ))
    } else {
        Err(invalid())
    }
}

/// ASCII hex-digit values 0..=15; every other byte carries the invalid mark
/// bit `0x80`.
#[allow(clippy::cast_possible_truncation)] // b is the loop index, 0..=255
const fn build_hex_digits() -> [u8; 256] {
    let mut t = [0x80_u8; 256];
    let mut b = 0_usize;
    while b < 256 {
        let c = b as u8;
        t[b] = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => 0x80,
        };
        b += 1;
    }
    t
}

static HEX_DIGITS: [u8; 256] = build_hex_digits();

/// Four hex digits at `at`, as a u16.
#[inline]
fn hex4(bytes: &[u8], at: usize) -> Option<u16> {
    let raw: [u8; 4] = bytes.get(at..at.checked_add(4)?)?.try_into().ok()?;
    let a = HEX_DIGITS[raw[0] as usize];
    let b = HEX_DIGITS[raw[1] as usize];
    let c = HEX_DIGITS[raw[2] as usize];
    let d = HEX_DIGITS[raw[3] as usize];
    if (a | b | c | d) & 0x80 != 0 {
        return None;
    }
    Some((u16::from(a) << 12) | (u16::from(b) << 8) | (u16::from(c) << 4) | u16::from(d))
}

/// UTF-8 slice of `bytes[a..b]`.
///
/// Unchecked in release: every input reaching the parser is valid UTF-8
/// (`from_str` receives a `&str`, `from_slice` validates at entry), and both
/// ends of every slice taken here are either ASCII bytes or positions
/// produced by `decode_seq`, which consumes whole UTF-8 sequences.
pub(crate) fn str_slice(bytes: &[u8], a: usize, b: usize) -> &str {
    let raw = &bytes[a..b];
    debug_assert!(core::str::from_utf8(raw).is_ok());
    // SAFETY: valid UTF-8 by the contract above; the debug_assert pins it.
    unsafe { core::str::from_utf8_unchecked(raw) }
}

/// Incrementally unescaped string body. The owned buffer is materialized
/// lazily when the first escape appears; otherwise the input is borrowed.
struct Unescape<'a> {
    bytes: &'a [u8],
    start: usize,
    /// UTF-8 bytes of the unescaped body once [`Self::owned`] is set: raw
    /// segments come from validated input and each escape appends one
    /// encoded scalar value.
    out: Vec<u8>,
    /// Whether the body has been materialized into [`Self::out`].
    owned: bool,
}

impl<'a> Unescape<'a> {
    fn new(bytes: &'a [u8], start: usize) -> Self {
        Self {
            bytes,
            start,
            out: Vec::new(),
            owned: false,
        }
    }

    /// Owned buffer, materialized from the raw prefix `..upto` on first use.
    /// The prefix is valid UTF-8 by the parser's input contract (`from_str`
    /// and `from_slice` validate it), so the copy is exact. It may contain
    /// raw LS/PS (legal string content); only raw LF/CR are impossible — the
    /// scanner stops at those before any escape.
    #[inline]
    fn buf(&mut self, upto: usize) -> &mut Vec<u8> {
        if !self.owned {
            self.materialize(upto);
        }
        &mut self.out
    }

    #[cold]
    fn materialize(&mut self, upto: usize) {
        // SAFETY: `start` is the content start and `upto` an escape offset
        // reached after it, both inside `bytes`.
        let prefix = unsafe { self.bytes.get_unchecked(self.start..upto) };
        // Doubling the prefix plus headroom for a typical tail avoids
        // regrowing escaped strings whose first escape comes early; the
        // headroom sits just under the next small allocator chunk size.
        let mut out = Vec::with_capacity(prefix.len() * 2 + 56);
        out.extend_from_slice(prefix);
        self.out = out;
        self.owned = true;
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)] // each UTF-8 byte is masked to 8 bits
    fn push_char(&mut self, upto: usize, c: char) {
        let code = u32::from(c);
        let out = self.buf(upto);
        if code < 0x80 {
            out.push(code as u8);
        } else if code < 0x800 {
            out.extend_from_slice(&[(0xc0 | (code >> 6)) as u8, (0x80 | (code & 0x3f)) as u8]);
        } else if code < 0x1_0000 {
            out.extend_from_slice(&[
                (0xe0 | (code >> 12)) as u8,
                (0x80 | ((code >> 6) & 0x3f)) as u8,
                (0x80 | (code & 0x3f)) as u8,
            ]);
        } else {
            out.extend_from_slice(&[
                (0xf0 | (code >> 18)) as u8,
                (0x80 | ((code >> 12) & 0x3f)) as u8,
                (0x80 | ((code >> 6) & 0x3f)) as u8,
                (0x80 | (code & 0x3f)) as u8,
            ]);
        }
    }

    /// Append one ASCII byte; skips the multi-byte encoding branches of
    /// [`Self::push_char`].
    #[inline]
    fn push_ascii(&mut self, upto: usize, b: u8) {
        self.buf(upto).push(b);
    }

    /// Materialize the owned buffer without appending anything (used by line
    /// continuations, which contribute no character).
    fn split_at(&mut self, upto: usize) {
        self.buf(upto);
    }

    /// Append the raw bytes `[a..b)` once unescaping has started.
    fn push_raw(&mut self, a: usize, b: usize) {
        // Raw segments are only consumed once unescaping has started;
        // escape-free strings keep the borrowed fast path and never touch
        // the owned buffer here.
        if b > a && self.owned {
            // SAFETY: `a..b` is a scanned raw segment inside `bytes`.
            let raw = unsafe { self.bytes.get_unchecked(a..b) };
            self.out.extend_from_slice(raw);
        }
    }

    fn finish(self, close: usize) -> Str<'a> {
        if self.owned {
            debug_assert!(core::str::from_utf8(&self.out).is_ok());
            // SAFETY: raw segments are valid UTF-8 input slices and every
            // escape appends a valid UTF-8 scalar encoding.
            Str::Dynamic(unsafe { String::from_utf8_unchecked(self.out) })
        } else {
            Str::Static(str_slice(self.bytes, self.start, close))
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        Error, Value,
        parser::parse,
        value::{MAX_DEPTH, Str},
    };

    fn ok(src: &str) -> Value<'_> {
        parse(src.as_bytes()).unwrap()
    }

    fn err(src: &str) -> Error {
        parse(src.as_bytes()).unwrap_err()
    }

    fn syn(message: &str, offset: usize) -> Error {
        Error::Syntax {
            message: message.into(),
            offset,
        }
    }

    #[test]
    fn top_level_scalars() {
        assert_eq!(ok("null"), Value::Null);
        assert_eq!(ok("true"), Value::Bool(true));
        assert_eq!(ok("  42  "), Value::U64(42));
        assert_eq!(ok("'-0'").as_str(), Some("-0"));
    }

    #[test]
    fn empty_input_is_unexpected_eof() {
        assert_eq!(err(""), Error::UnexpectedEof { offset: 0 });
        assert_eq!(err(" \t "), Error::UnexpectedEof { offset: 3 });
        assert_eq!(err("// just a comment"), Error::UnexpectedEof {
            offset: 17
        });
    }

    #[test]
    fn containers_with_trailing_commas() {
        assert_eq!(
            ok("[1, [2, 3,],]"),
            Value::Array(vec![
                Value::U64(1),
                Value::Array(vec![Value::U64(2), Value::U64(3)]),
            ])
        );
        let v = ok("{ a: 1, 'b': 2, }");
        let m = v.as_object().unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m.get_index(0).unwrap().0.as_str(), "a");
        assert_eq!(m.get("b"), Some(&Value::U64(2)));
    }

    /// Keyword matching compares the exact literal and requires the whole
    /// token; prefixes, suffixes and extended runs fall back to the error
    /// path.
    #[test]
    fn keywords_match_exact_tokens_only() {
        assert_eq!(ok("false"), Value::Bool(false));
        assert_eq!(ok("null"), Value::Null);
        for bad in [
            "tru",
            "fals",
            "nul",
            "truex",
            "false1",
            "null_",
            "true\u{e9}",
        ] {
            assert_eq!(err(bad), syn("unknown literal", 0), "{bad}");
        }
    }

    #[test]
    fn root_containers_finish_and_reject_trailing_entries() {
        assert_eq!(ok("[]"), Value::Array(Vec::new()));
        assert_eq!(ok("{}").as_object().unwrap().len(), 0);
        assert_eq!(ok("[{}]").as_array().unwrap().len(), 1);
        assert_eq!(err("[1] 2"), Error::TrailingCharacters { offset: 4 });
        assert_eq!(err("{} ,"), Error::TrailingCharacters { offset: 3 });
    }

    #[test]
    fn duplicate_keys_keep_first_position_and_last_value() {
        let v = ok("{a: 1, b: 2, a: 3}");
        let m = v.as_object().unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m.get_index(0).unwrap().0.as_str(), "a");
        assert_eq!(m.get_index(1).unwrap().0.as_str(), "b");
        assert_eq!(m.get("a"), Some(&Value::U64(3)));
    }

    #[test]
    fn depth_limit() {
        let flat = format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
        assert!(parse(flat.as_bytes()).is_ok());
        let deep = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
        assert_eq!(
            parse(deep.as_bytes()).unwrap_err(),
            Error::DepthLimitExceeded {
                limit: MAX_DEPTH,
                offset: MAX_DEPTH,
            }
        );
    }

    #[test]
    fn strings_borrow_without_escapes() {
        assert!(matches!(ok(r#""abc""#), Value::Str(Str::Static(_))));
        assert!(matches!(ok(r#""a\nb""#), Value::Str(Str::Dynamic(_))));
    }

    #[test]
    fn full_escape_set() {
        assert_eq!(
            ok(r#""\b\f\n\r\t\v\0\'\"\\\x41\u0042""#).as_str(),
            Some("\u{8}\u{c}\n\r\t\u{b}\0'\"\\A\u{42}")
        );
        // Any other \c produces c; \1..\9 are rejected (see process_escape).
        assert_eq!(ok(r#""\q\ ""#).as_str(), Some("q "));
        assert_eq!(ok(r#""😀""#).as_str(), Some("\u{1f600}"));
    }

    #[test]
    fn surrogate_pairs() {
        assert_eq!(ok(r#""😀""#).as_str(), Some("\u{1f600}"));
        assert_eq!(ok(r#""\uD83D\uDE00""#).as_str(), Some("\u{1f600}"));
        // Raw non-ASCII after a backslash is passed through unchanged.
        assert_eq!(ok("\"\\é\"").as_str(), Some("é"));
    }

    #[test]
    fn line_continuations() {
        assert_eq!(ok("\"a\\\nb\"").as_str(), Some("ab"));
        assert_eq!(ok("\"a\\\r\nb\"").as_str(), Some("ab"));
        assert_eq!(ok("\"a\\\rb\"").as_str(), Some("ab"));
        assert_eq!(ok("\"a\\\u{2028}b\"").as_str(), Some("ab"));
        assert_eq!(ok("\"a\\\u{2029}b\"").as_str(), Some("ab"));
    }

    #[test]
    fn raw_line_separators_are_legal_content() {
        assert_eq!(
            ok("\"a\u{2028}b\u{2029}\"").as_str(),
            Some("a\u{2028}b\u{2029}")
        );
        assert!(matches!(ok("\"a\u{2028}\""), Value::Str(Str::Static(_))));
    }

    /// Raw control bytes below the line-terminator range are ordinary
    /// string content, both on the borrowed span path and through the
    /// escape-unpacking path the interest scan drives.
    #[test]
    fn raw_control_bytes_are_string_content() {
        assert_eq!(ok("\"a\x01b\"").as_str(), Some("a\x01b"));
        assert_eq!(ok("\"a\x01\\nb\"").as_str(), Some("a\x01\nb"));
        assert_eq!(ok("\"a\\n\x01b\"").as_str(), Some("a\n\x01b"));
        assert_eq!(ok("\"\x0b\\u0041\x0c\"").as_str(), Some("\x0bA\x0c"));
        assert_eq!(ok("'\x1f\x00'").as_str(), Some("\x1f\x00"));
    }

    #[test]
    fn raw_line_terminators_in_strings_are_rejected() {
        assert_eq!(err("\"a\nb\""), Error::UnexpectedChar {
            byte: b'\n',
            offset: 2,
        });
        assert_eq!(err("\"a\rb\""), Error::UnexpectedChar {
            byte: b'\r',
            offset: 2,
        });
    }

    #[test]
    fn invalid_escapes() {
        assert_eq!(err(r#""\01""#), Error::InvalidEscape { offset: 1 });
        assert_eq!(err(r#""\x4""#), Error::InvalidEscape { offset: 1 });
        assert_eq!(err(r#""\xZZ""#), Error::InvalidEscape { offset: 1 });
        assert_eq!(err(r#""\u12""#), Error::InvalidUnicodeEscape { offset: 1 });
        assert_eq!(err(r#""\uD800""#), Error::InvalidUnicodeEscape {
            offset: 1
        });
        assert_eq!(err(r#""\uD800\u0041""#), Error::InvalidUnicodeEscape {
            offset: 1
        });
        assert_eq!(err(r#""\uDC00""#), Error::InvalidUnicodeEscape {
            offset: 1
        });
        // \1..\9 are not NonEscapeCharacters; \0 followed by a non-digit is
        // fine.
        assert_eq!(err(r#""\1""#), Error::InvalidEscape { offset: 1 });
        assert_eq!(err(r#""\9""#), Error::InvalidEscape { offset: 1 });
        assert_eq!(ok(r#""\0 ""#).as_str(), Some("\0 "));
    }

    #[test]
    fn identifier_keys() {
        let src = "{ if: 1, $x: 2, _y: 3, é: 4, \\u0061: 5, a\\u0062: 6 }";
        let v = ok(src);
        let m = v.as_object().unwrap();
        assert_eq!(m.len(), 6);
        assert_eq!(m.get_index(0).unwrap().0.as_str(), "if");
        assert_eq!(m.get_index(3).unwrap().0.as_str(), "é");
        assert_eq!(m.get_index(4).unwrap().0.as_str(), "a");
        assert_eq!(m.get_index(5).unwrap().0.as_str(), "ab");
    }

    /// Bytes between, after and around identifier escapes must survive; a
    /// former bug dropped every ASCII byte after the first escape.
    #[test]
    fn identifier_bytes_around_escapes_are_kept() {
        let v = ok(r"{a\u0062c: 1, a\u0062b\u0063: 2}");
        let m = v.as_object().unwrap();
        assert_eq!(m.get_index(0).unwrap().0.as_str(), "abc");
        assert_eq!(m.get_index(1).unwrap().0.as_str(), "abbc");
        // Non-ASCII between and after escapes, and an escape-first key.
        let v = ok("{ é\\u0062x: 1, \\u0061é: 2 }");
        let m = v.as_object().unwrap();
        assert_eq!(m.get_index(0).unwrap().0.as_str(), "ébx");
        assert_eq!(m.get_index(1).unwrap().0.as_str(), "aé");
        // Quoted keys always worked; pinned as the contrast oracle.
        let v = ok(r#"{"a\u0062c": 1}"#);
        assert_eq!(
            v.as_object().unwrap().get_index(0).unwrap().0.as_str(),
            "abc"
        );
    }

    /// The SWAR identifier mask must agree with the byte-class predicate for
    /// every ASCII byte at every lane, and for mixed random words.
    #[test]
    fn swar_identifier_run_matches_scalar() {
        let is_ident = |b: u8| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'$' | b'_');
        for byte in 0_u8..0x80 {
            for lane in 0..8 {
                let mut word = [b'a'; 8];
                word[lane] = byte;
                let expect = word.iter().take_while(|&&b| is_ident(b)).count();
                assert_eq!(
                    super::leading_ident(u64::from_le_bytes(word)),
                    expect,
                    "byte {byte:#x} lane {lane}"
                );
            }
        }
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let mut word = [0_u8; 8];
            for b in &mut word {
                *b = u8::try_from((next() >> 33) & 0x7f).expect("7-bit value");
            }
            let expect = word.iter().take_while(|&&b| is_ident(b)).count();
            assert_eq!(
                super::leading_ident(u64::from_le_bytes(word)),
                expect,
                "word {word:?}"
            );
        }
    }

    /// Identifier runs spanning SWAR word boundaries, with escapes and
    /// non-ASCII code points interrupting them.
    #[test]
    fn identifier_runs_across_word_boundaries() {
        let v = ok("{abcdefghijklmnopqrstuvwxyz0123456789_$: 1}");
        assert_eq!(
            v.as_object().unwrap().get_index(0).unwrap().0.as_str(),
            "abcdefghijklmnopqrstuvwxyz0123456789_$"
        );
        let v = ok(r"{abcdefgh\u0061ijklmnopqrstuvwxyz: 1}");
        assert_eq!(
            v.as_object().unwrap().get_index(0).unwrap().0.as_str(),
            "abcdefghaijklmnopqrstuvwxyz"
        );
        let v = ok("{abcdefghéijklmnop: 1}");
        assert_eq!(
            v.as_object().unwrap().get_index(0).unwrap().0.as_str(),
            "abcdefghéijklmnop"
        );
    }

    #[test]
    fn identifier_escape_errors() {
        assert_eq!(err(r"{a\x41: 1}"), Error::InvalidEscape { offset: 2 });
        assert_eq!(err(r"{a\uD800: 1}"), Error::InvalidUnicodeEscape {
            offset: 2
        });
        // `.`, `+`, `-` are token bytes but not identifier bytes.
        assert_eq!(err("{a-b: 1}"), Error::UnexpectedChar {
            byte: b'-',
            offset: 2,
        });
    }

    #[test]
    fn structural_errors() {
        assert_eq!(err("[1 2]"), syn("expected ',' or ']'", 3));
        assert_eq!(err("[1,,2]"), Error::UnexpectedChar {
            byte: b',',
            offset: 3,
        });
        assert_eq!(err("{a:1,,}"), Error::UnexpectedChar {
            byte: b',',
            offset: 5,
        });
        assert_eq!(err("[1}"), Error::UnexpectedChar {
            byte: b'}',
            offset: 2,
        });
        assert_eq!(err("{a:1]"), Error::UnexpectedChar {
            byte: b']',
            offset: 4,
        });
        assert_eq!(err("{a}"), syn("expected ':'", 2));
        assert_eq!(err("{a:}"), syn("expected value", 3));
        assert_eq!(err("[1"), Error::UnexpectedEof { offset: 2 });
        assert_eq!(err("{a:1"), Error::UnexpectedEof { offset: 4 });
        assert_eq!(err("1 2"), Error::TrailingCharacters { offset: 2 });
        assert_eq!(err("null,"), Error::TrailingCharacters { offset: 4 });
        assert_eq!(err("{1:2}"), syn("expected identifier or string key", 1));
        assert_eq!(err("tru"), syn("unknown literal", 0));
        assert_eq!(err(":"), Error::UnexpectedChar {
            byte: b':',
            offset: 0,
        });
        // A misplaced string reports the structural error, not its own parse
        // error: position is validated before the string body is parsed. The
        // escapes are invalid (`\1`), so the string would fail on its own if
        // it were parsed first.
        assert_eq!(err(r"{a 'b\1': 1}"), syn("expected ':'", 3));
        assert_eq!(err(r"[1 'b\1' 2]"), syn("expected ',' or ']'", 3));
    }

    #[test]
    fn separators_between_tokens() {
        assert_eq!(
            ok("[1\u{a0},\u{2028}2]"),
            Value::Array(vec![Value::U64(1), Value::U64(2)])
        );
        assert_eq!(
            ok("/* c */ [1, // x\n 2]"),
            Value::Array(vec![Value::U64(1), Value::U64(2)])
        );
    }

    #[test]
    fn string_interest_scan_matches_naive_scan() {
        fn naive(bytes: &[u8], from: usize, quote: u8) -> Option<usize> {
            bytes[from..]
                .iter()
                .position(|&b| b == quote || b == b'\\' || b <= 0x0d)
                .map(|k| from + k)
        }
        // Every needle at every alignment around the 8-byte SWAR words, for
        // both quote kinds. The low control bytes include the LF/CR
        // terminators plus the other control content the mask also flags,
        // and the bytes above the boundary that must not match on their own.
        for pad in 0..=40_usize {
            for &needle in b"\"'\\\n\r\x00\x01\x0b\x0c\x0e\x1fx" {
                let mut bytes = vec![b'a'; pad];
                bytes.push(needle);
                bytes.extend_from_slice(b"tail");
                for &quote in b"\"'" {
                    assert_eq!(
                        super::find_interest(&bytes, 1, quote),
                        naive(&bytes, 1, quote)
                    );
                }
            }
        }
        // A control byte followed by `0x0E` inside one word: the borrow the
        // subtract generates must not move the first hit off the control
        // byte itself.
        assert_eq!(super::find_interest(b"abc\x01\x0e", 0, b'"'), Some(3));
        // Needles inside the final partial word, and no needle at all.
        for pad in 0..=8 {
            let bytes = [vec![b'a'; pad], vec![b'"']].concat();
            assert_eq!(super::find_interest(&bytes, 0, b'"'), Some(pad));
        }
        assert_eq!(super::find_interest(b"abc", 0, b'"'), None);
        assert_eq!(super::find_interest(b"", 0, b'"'), None);
    }

    #[test]
    fn nested_mixed_document() {
        let v = ok("{ a: [1, {b: 'c',},], d: null, }");
        let m = v.as_object().unwrap();
        assert_eq!(m.len(), 2);
        let inner = m.get("a").and_then(Value::as_array).unwrap();
        let inner_map = inner[1].as_object().unwrap();
        let b = inner_map.get("b").unwrap();
        assert_eq!(b.as_str(), Some("c"));
        assert!(m.get("d").unwrap().is_null());
    }
}
