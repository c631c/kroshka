/// Fast, zero-allocation, lossless-safe PDF content stream minifier.
/// - Strips `%` comments
/// - Collapses redundant whitespace while respecting PDF delimiter rules
/// - Strips exact identity `1 0 0 1 0 0 cm` transforms
/// - Rounds excessive floating-point precision & Skia float noise (e.g. `.23999999` -> `.24`,
///   `3.1250002` -> `3.125`, `300.00003` -> `300`, `123.45678901` -> `123.457`, `-0.0000` -> `0`)
/// - Preserves literal strings `(...)`, hex strings `<...>`, names `/...`, and inline images `BI ... ID ... EI` verbatim!
pub fn minify_content_stream(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let n = input.len();
    let mut i = 0;
    let mut prev_needs_sep = false;

    // Track up to 6 consecutive numeric operands for O(1) identity `cm` stripping.
    let mut num_vals = [0.0f64; 6];
    let mut num_start_pos = 0usize;
    let mut num_start_sep = false;
    let mut num_count = 0usize;
    let mut stack_buf = [0u8; 32];

    while i < n {
        let b = input[i];

        // Skip whitespace
        if b.is_ascii_whitespace() || b == 0 {
            i += 1;
            continue;
        }

        // Skip comments
        if b == b'%' {
            while i < n && input[i] != b'\n' && input[i] != b'\r' {
                i += 1;
            }
            continue;
        }

        // Literal string (...) — copy verbatim (no leading space required)
        if b == b'(' {
            num_count = 0;
            let start = i;
            let mut depth = 1usize;
            i += 1;
            while i < n && depth > 0 {
                match input[i] {
                    b'\\' => i = (i + 2).min(n),
                    b'(' => {
                        depth += 1;
                        i += 1;
                    }
                    b')' => {
                        depth -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            out.extend_from_slice(&input[start..i]);
            prev_needs_sep = false;
            continue;
        }

        // Hex string <...> or Dict << / >>
        if b == b'<' {
            num_count = 0;
            if i + 1 < n && input[i + 1] == b'<' {
                out.extend_from_slice(b"<<");
                i += 2;
            } else {
                let start = i;
                i += 1;
                while i < n && input[i] != b'>' {
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
                out.extend_from_slice(&input[start..i]);
            }
            prev_needs_sep = false;
            continue;
        }

        if b == b'>' {
            num_count = 0;
            if i + 1 < n && input[i + 1] == b'>' {
                out.extend_from_slice(b">>");
                i += 2;
            } else {
                out.push(b'>');
                i += 1;
            }
            prev_needs_sep = false;
            continue;
        }

        // Array delimiters
        if b == b'[' || b == b']' {
            num_count = 0;
            out.push(b);
            i += 1;
            prev_needs_sep = false;
            continue;
        }

        // Name /Foo — `/` starts a delimiter so no preceding space needed,
        // but subsequent regular tokens DO need a space!
        if b == b'/' {
            num_count = 0;
            let start = i;
            i += 1;
            while i < n && !is_delim_or_ws(input[i]) {
                i += 1;
            }
            out.extend_from_slice(&input[start..i]);
            prev_needs_sep = true;
            continue;
        }

        // Regular token (number or operator)
        let start = i;
        while i < n && !is_delim_or_ws(input[i]) {
            i += 1;
        }
        let tok = &input[start..i];

        // Strip exact identity `1 0 0 1 0 0 cm`!
        if tok == b"cm" && num_count == 6 && is_identity_matrix(&num_vals) {
            out.truncate(num_start_pos);
            prev_needs_sep = num_start_sep;
            num_count = 0;
            continue;
        }

        // Inline image: copy `ID <binary> EI` completely verbatim!
        if tok == b"ID" {
            num_count = 0;
            if prev_needs_sep {
                out.push(b' ');
            }
            out.extend_from_slice(b"ID");
            if i < n {
                out.push(input[i]);
                i += 1;
            }
            let bin_start = i;
            let mut found = false;
            while i + 2 < n {
                if input[i].is_ascii_whitespace()
                    && input[i + 1] == b'E'
                    && input[i + 2] == b'I'
                    && (i + 3 == n || input[i + 3].is_ascii_whitespace())
                {
                    out.extend_from_slice(&input[bin_start..i + 3]);
                    i += 3;
                    found = true;
                    break;
                }
                i += 1;
            }
            if !found {
                // Bail out and return original untouched if inline image framing was unexpected
                return input.to_vec();
            }
            prev_needs_sep = true;
            continue;
        }

        if let Some(val) = fast_parse_pdf_num(tok) {
            if num_count == 0 {
                num_start_pos = out.len();
                num_start_sep = prev_needs_sep;
            }
            if num_count < 6 {
                num_vals[num_count] = val;
                num_count += 1;
            } else {
                // More than 6 numbers in a row: invalidate identity-cm window
                num_count = 7;
            }

            if prev_needs_sep {
                out.push(b' ');
            }
            if tok.contains(&b'.') {
                if let Some(comp) = compact_float_stack(val, &mut stack_buf) {
                    if comp.len() < tok.len() {
                        out.extend_from_slice(comp);
                        prev_needs_sep = true;
                        continue;
                    }
                }
            }
            out.extend_from_slice(tok);
            prev_needs_sep = true;
            continue;
        }

        // Non-numeric operator token
        num_count = 0;
        if prev_needs_sep {
            out.push(b' ');
        }
        out.extend_from_slice(tok);
        prev_needs_sep = true;
    }

    if out.len() < input.len() {
        out
    } else {
        input.to_vec()
    }
}

#[inline]
fn is_identity_matrix(m: &[f64; 6]) -> bool {
    (m[0] - 1.0).abs() < 1e-9
        && m[1].abs() < 1e-9
        && m[2].abs() < 1e-9
        && (m[3] - 1.0).abs() < 1e-9
        && m[4].abs() < 1e-9
        && m[5].abs() < 1e-9
}

const CLS_REG: u8 = 0;
const CLS_WS: u8 = 1;
const CLS_DELIM: u8 = 2;

const PDF_CHAR_CLASS: [u8; 256] = {
    let mut t = [CLS_REG; 256];
    t[0x00] = CLS_WS;
    t[0x09] = CLS_WS;
    t[0x0A] = CLS_WS;
    t[0x0C] = CLS_WS;
    t[0x0D] = CLS_WS;
    t[0x20] = CLS_WS;
    t[b'(' as usize] = CLS_DELIM;
    t[b')' as usize] = CLS_DELIM;
    t[b'<' as usize] = CLS_DELIM;
    t[b'>' as usize] = CLS_DELIM;
    t[b'[' as usize] = CLS_DELIM;
    t[b']' as usize] = CLS_DELIM;
    t[b'{' as usize] = CLS_DELIM;
    t[b'}' as usize] = CLS_DELIM;
    t[b'/' as usize] = CLS_DELIM;
    t[b'%' as usize] = CLS_DELIM;
    t
};

const DEC_DIGITS_LUT: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline]
fn is_delim_or_ws(b: u8) -> bool {
    PDF_CHAR_CLASS[b as usize] != CLS_REG
}

const POW10: [f64; 16] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

#[inline]
fn fast_parse_pdf_num(s: &[u8]) -> Option<f64> {
    let n = s.len();
    if n == 0 {
        return None;
    }
    let f = s[0];
    if !(f.is_ascii_digit() || f == b'-' || f == b'.' || f == b'+') {
        return None;
    }
    if n == 1 {
        return if f.is_ascii_digit() {
            Some((f - b'0') as f64)
        } else {
            None
        };
    }
    let mut i = 0usize;
    let neg = match f {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    let int_s = i;
    let mut mant = 0u64;
    while i < n {
        let d = s[i].wrapping_sub(b'0');
        if d > 9 {
            break;
        }
        mant = mant.wrapping_mul(10).wrapping_add(d as u64);
        i += 1;
    }
    let int_digits = i - int_s;
    let mut frac_digits = 0usize;
    if i < n && s[i] == b'.' {
        i += 1;
        let frac_s = i;
        while i < n {
            let d = s[i].wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            mant = mant.wrapping_mul(10).wrapping_add(d as u64);
            i += 1;
        }
        frac_digits = i - frac_s;
    }
    if i != n {
        return None;
    }
    let total_digits = int_digits + frac_digits;
    if total_digits == 0 {
        return None;
    }
    if total_digits > 15 {
        return std::str::from_utf8(s).ok()?.parse::<f64>().ok();
    }
    let mut val = (mant as f64) / POW10[frac_digits];
    if neg {
        val = -val;
    }
    Some(val)
}

#[inline]
fn format_fixed_const<'a, const SCALE: u64, const DECIMALS: usize>(
    val: f64,
    abs: f64,
    buf: &'a mut [u8; 32],
) -> Option<&'a [u8]> {
    let scaled = (abs * (SCALE as f64)).round() as u64;
    if scaled == 0 {
        buf[0] = b'0';
        return Some(&buf[..1]);
    }
    let int_part = scaled / SCALE;
    let mut frac_part = scaled % SCALE;

    let mut pos = 0usize;
    if val < 0.0 {
        buf[pos] = b'-';
        pos += 1;
    }
    if int_part > 0 {
        if int_part < 10 {
            buf[pos] = b'0' + int_part as u8;
            pos += 1;
        } else if int_part < 100 {
            let idx = (int_part as usize) * 2;
            buf[pos] = DEC_DIGITS_LUT[idx];
            buf[pos + 1] = DEC_DIGITS_LUT[idx + 1];
            pos += 2;
        } else {
            let mut tmp = [0u8; 20];
            let mut tpos = 20usize;
            let mut num = int_part;
            while num >= 100 {
                let rem = (num % 100) as usize * 2;
                num /= 100;
                tpos -= 2;
                tmp[tpos] = DEC_DIGITS_LUT[rem];
                tmp[tpos + 1] = DEC_DIGITS_LUT[rem + 1];
            }
            if num >= 10 {
                let rem = (num as usize) * 2;
                tpos -= 2;
                tmp[tpos] = DEC_DIGITS_LUT[rem];
                tmp[tpos + 1] = DEC_DIGITS_LUT[rem + 1];
            } else if num > 0 {
                tpos -= 1;
                tmp[tpos] = b'0' + num as u8;
            }
            let len = 20 - tpos;
            buf[pos..pos + len].copy_from_slice(&tmp[tpos..20]);
            pos += len;
        }
    }
    if frac_part > 0 {
        buf[pos] = b'.';
        pos += 1;
        let mut digits = [b'0'; 6];
        let mut k = DECIMALS;
        while k >= 2 {
            let rem = (frac_part % 100) as usize * 2;
            frac_part /= 100;
            k -= 2;
            digits[k] = DEC_DIGITS_LUT[rem];
            digits[k + 1] = DEC_DIGITS_LUT[rem + 1];
        }
        if k == 1 {
            digits[0] = b'0' + (frac_part % 10) as u8;
        }
        let mut end = DECIMALS;
        while end > 0 && digits[end - 1] == b'0' {
            end -= 1;
        }
        buf[pos..pos + end].copy_from_slice(&digits[..end]);
        pos += end;
    } else if int_part == 0 {
        buf[0] = b'0';
        return Some(&buf[..1]);
    }
    Some(&buf[..pos])
}

/// Zero-allocation stack-buffer float compactor.
/// Uses 4 decimal places for `|v| < 10`, 3 for `< 1000`, 2 for `>= 1000`,
/// stripping trailing zeros and leading zero in `0.x` -> `.x`.
#[inline]
fn compact_float_stack<'a>(val: f64, buf: &'a mut [u8; 32]) -> Option<&'a [u8]> {
    if !val.is_finite() {
        return None;
    }
    let abs = val.abs();
    if abs < 1e-6 {
        buf[0] = b'0';
        return Some(&buf[..1]);
    }
    if abs > 1e11 {
        return None;
    }
    if abs < 10.0 {
        format_fixed_const::<10_000, 4>(val, abs, buf)
    } else if abs < 1000.0 {
        format_fixed_const::<1_000, 3>(val, abs, buf)
    } else {
        format_fixed_const::<100, 2>(val, abs, buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minifies_floats_and_preserves_strings() {
        let src = b"q\n  % comment\n  1.000000 0.000000 0.000000 1.000000 12.345678 0.50000 cm\n  (Hello   1.00000  World) Tj\nQ\n";
        let out = minify_content_stream(src);
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("(Hello   1.00000  World)"));
        assert!(!s.contains("% comment"));
        assert!(s.contains("1 0 0 1 12.346 .5 cm"), "unexpected: {s}");
        assert!(s.len() < src.len());
    }

    #[test]
    fn strips_identity_cm_and_collapses_skia_noise() {
        let src = b"q 1.000000 0.000000 0.000000 1.000000 0.000000 0.000000 cm .23999999 0 0 -.23999999 0 792 cm 3.1250002 0 0 3.1250002 300.00003 4.8999939 cm Q";
        let out = minify_content_stream(src);
        let s = String::from_utf8(out).unwrap();
        assert!(!s.contains("1 0 0 1 0 0 cm"), "identity cm should be stripped: {s}");
        assert!(s.contains(".24 0 0 -.24 0 792 cm"), "skia .24: {s}");
        assert!(s.contains("3.125 0 0 3.125 300 4.9 cm"), "skia 3.125/300/4.9: {s}");
    }
}
