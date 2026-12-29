//! Pure-Rust ITU-T T.6 (CCITT Group 4 / MMR) 1-bit monochrome encoder.
//!
//! Convention:
//!   Input `bitmap`: 1 byte per pixel (`0` = white/paper, non-zero = black/ink), row-major `width * height`.
//!   PDF usage: `/Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns W /Rows H >>`
//!   (with default `/BlackIs1 false` and `/EndOfBlock true`), where decoded `0` = black and `1` = white,
//!   matching both `/DeviceGray` 1-bit images and `/ImageMask true` overlays seamlessly.

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn new(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, code: u32, len: u32) {
        self.acc = (self.acc << len) | (code as u64 & ((1u64 << len) - 1));
        self.bits += len;
        while self.bits >= 8 {
            self.bits -= 8;
            self.buf.push((self.acc >> self.bits) as u8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.buf.push((self.acc << (8 - self.bits)) as u8);
        }
        self.buf
    }
}

/// Encodes a 1-bit bitmap (`0` = white, non-zero = black) using ITU-T T.6 (CCITT Group 4).
pub fn encode_ccitt_g4(bitmap: &[u8], width: usize, height: usize) -> Vec<u8> {
    assert_eq!(bitmap.len(), width * height);
    let mut bw = BitWriter::new((width * height) / 16 + 64);

    let all_white = vec![0u8; width];
    let mut prev_line: &[u8] = &all_white;

    for y in 0..height {
        let cur = &bitmap[y * width..(y + 1) * width];
        let mut a0: isize = -1;
        let mut a0_black = false; // imaginary pixel before column 0 is white

        while a0 < width as isize {
            let a1 = find_next_change(cur, a0, a0_black, width);
            let b1 = find_b1(prev_line, a0, a0_black, width);
            let b2 = if b1 < width {
                find_next_change(prev_line, b1 as isize, !a0_black, width)
            } else {
                width
            };

            if b2 < a1 {
                // Pass mode: 0001
                bw.write_bits(0b0001, 4);
                a0 = b2 as isize;
                // a0_black stays unchanged
            } else {
                let diff = a1 as isize - b1 as isize;
                if (-3..=3).contains(&diff) {
                    // Vertical mode
                    match diff {
                        0 => bw.write_bits(0b1, 1),
                        1 => bw.write_bits(0b011, 3),
                        -1 => bw.write_bits(0b010, 3),
                        2 => bw.write_bits(0b000011, 6),
                        -2 => bw.write_bits(0b000010, 6),
                        3 => bw.write_bits(0b0000011, 7),
                        -3 => bw.write_bits(0b0000010, 7),
                        _ => unreachable!(),
                    }
                    a0 = a1 as isize;
                    a0_black = !a0_black;
                } else {
                    // Horizontal mode: 001 + M(a0a1) + M(a1a2)
                    bw.write_bits(0b001, 3);
                    let a2 = if a1 < width {
                        find_next_change(cur, a1 as isize, !a0_black, width)
                    } else {
                        width
                    };
                    let run1 = if a0 < 0 { a1 } else { a1 - a0 as usize };
                    let run2 = a2 - a1;
                    write_run(&mut bw, run1, a0_black);
                    write_run(&mut bw, run2, !a0_black);
                    a0 = a2 as isize;
                    // a0_black stays unchanged
                }
            }
        }

        prev_line = cur;
    }

    // End-of-Facsimile-Block (EOFB): two consecutive EOLs (12 bits each: 000000000001)
    bw.write_bits(0x001, 12);
    bw.write_bits(0x001, 12);
    bw.finish()
}

#[inline]
fn is_black(line: &[u8], x: usize) -> bool {
    line[x] != 0
}

/// First pixel at `x > pos` whose color differs from `cur_black`. Returns `width` if none.
#[inline]
fn find_next_change(line: &[u8], pos: isize, cur_black: bool, width: usize) -> usize {
    let mut x = (pos + 1).max(0) as usize;
    while x < width {
        if is_black(line, x) != cur_black {
            return x;
        }
        x += 1;
    }
    width
}

/// ITU-T T.6 definition of b1: first changing element on the reference line to the right of a0
/// and of opposite color to a0.
#[inline]
fn find_b1(ref_line: &[u8], a0: isize, a0_black: bool, width: usize) -> usize {
    let mut x = (a0 + 1).max(0) as usize;
    if x >= width {
        return width;
    }
    // Special case: if a0 == -1 and pixel 0 on ref_line is black (opposite to imaginary white a0),
    // then pixel 0 IS a changing element (preceded by imaginary white pixel -1).
    if a0 < 0 {
        if is_black(ref_line, 0) != a0_black {
            return 0;
        }
        x = 1;
    } else if is_black(ref_line, x) != a0_black {
        // Must first skip past any run of opposite color that started at or before a0
        // unless x itself is a transition from a0_black to !a0_black!
        let prev_is_black = is_black(ref_line, x - 1);
        if prev_is_black == a0_black {
            return x;
        }
        while x < width && is_black(ref_line, x) != a0_black {
            x += 1;
        }
    }
    // Now ref_line[x..] starts in color `a0_black`; find first pixel of `!a0_black`
    while x < width && is_black(ref_line, x) == a0_black {
        x += 1;
    }
    x
}

fn write_run(bw: &mut BitWriter, mut run: usize, black: bool) {
    // Extended make-up codes for runs >= 2560
    while run >= 2560 {
        let (code, len) = EXT_MAKEUP[12]; // 2560
        bw.write_bits(code, len);
        run -= 2560;
    }
    if run >= 64 {
        let mult = run / 64; // 1..=39
        let (code, len) = if mult <= 27 {
            if black {
                BLACK_MAKEUP[mult - 1]
            } else {
                WHITE_MAKEUP[mult - 1]
            }
        } else {
            EXT_MAKEUP[mult - 28]
        };
        bw.write_bits(code, len);
        run %= 64;
    }
    let (code, len) = if black {
        BLACK_TERM[run]
    } else {
        WHITE_TERM[run]
    };
    bw.write_bits(code, len);
}

// ITU-T T.4 / T.6 White Terminating Codes (0..=63): (code, bit_length)
const WHITE_TERM: [(u32, u32); 64] = [
    (0b00110101, 8), (0b000111, 6),   (0b0111, 4),     (0b1000, 4),
    (0b1011, 4),     (0b1100, 4),     (0b1110, 4),     (0b1111, 4),
    (0b10011, 5),    (0b10100, 5),    (0b00111, 5),    (0b01000, 5),
    (0b001000, 6),   (0b000011, 6),   (0b110100, 6),   (0b110101, 6),
    (0b101010, 6),   (0b101011, 6),   (0b0100111, 7),  (0b0001100, 7),
    (0b0001000, 7),  (0b0010111, 7),  (0b0000011, 7),  (0b0000100, 7),
    (0b0101000, 7),  (0b0101011, 7),  (0b0010011, 7),  (0b0100100, 7),
    (0b0011000, 7),  (0b00000010, 8), (0b00000011, 8), (0b00011010, 8),
    (0b00011011, 8), (0b00010010, 8), (0b00010011, 8), (0b00010100, 8),
    (0b00010101, 8), (0b00010110, 8), (0b00010111, 8), (0b00101000, 8),
    (0b00101001, 8), (0b00101010, 8), (0b00101011, 8), (0b00101100, 8),
    (0b00101101, 8), (0b00000100, 8), (0b00000101, 8), (0b00001010, 8),
    (0b00001011, 8), (0b01010010, 8), (0b01010011, 8), (0b01010100, 8),
    (0b01010101, 8), (0b00100100, 8), (0b00100101, 8), (0b01011000, 8),
    (0b01011001, 8), (0b01011010, 8), (0b01011011, 8), (0b01001010, 8),
    (0b01001011, 8), (0b00110010, 8), (0b00110011, 8), (0b00110100, 8),
];

// ITU-T T.4 / T.6 Black Terminating Codes (0..=63)
const BLACK_TERM: [(u32, u32); 64] = [
    (0b0000110111, 10), (0b010, 3),         (0b11, 2),          (0b10, 2),
    (0b011, 3),         (0b0011, 4),        (0b0010, 4),        (0b00011, 5),
    (0b000101, 6),      (0b000100, 6),      (0b0000100, 7),     (0b0000101, 7),
    (0b0000111, 7),     (0b00000100, 8),    (0b00000111, 8),    (0b000011000, 9),
    (0b0000010111, 10), (0b0000011000, 10), (0b0000001000, 10), (0b00001100111, 11),
    (0b00001101000, 11),(0b00001101100, 11),(0b00000110111, 11),(0b00000101000, 11),
    (0b00000010111, 11),(0b00000011000, 11),(0b000011001010, 12),(0b000011001011, 12),
    (0b000011001100, 12),(0b000011001101, 12),(0b000001101000, 12),(0b000001101001, 12),
    (0b000001101010, 12),(0b000001101011, 12),(0b000011010010, 12),(0b000011010011, 12),
    (0b000011010100, 12),(0b000011010101, 12),(0b000011010110, 12),(0b000011010111, 12),
    (0b000001101100, 12),(0b000001101101, 12),(0b000011011010, 12),(0b000011011011, 12),
    (0b000001010100, 12),(0b000001010101, 12),(0b000001010110, 12),(0b000001010111, 12),
    (0b000001100100, 12),(0b000001100101, 12),(0b000001010010, 12),(0b000001010011, 12),
    (0b000000100100, 12),(0b000000110111, 12),(0b000000111000, 12),(0b000000100111, 12),
    (0b000000101000, 12),(0b000001011000, 12),(0b000001011001, 12),(0b000000101011, 12),
    (0b000000101100, 12),(0b000001011010, 12),(0b000001100110, 12),(0b000001100111, 12),
];

// White Make-up Codes (64, 128, ..., 1728) — index = mult - 1
const WHITE_MAKEUP: [(u32, u32); 27] = [
    (0b11011, 5),      (0b10010, 5),      (0b010111, 6),     (0b0110111, 7),
    (0b00110110, 8),   (0b00110111, 8),   (0b01100100, 8),   (0b01100101, 8),
    (0b01101000, 8),   (0b01100111, 8),   (0b011001100, 9),  (0b011001101, 9),
    (0b011010010, 9),  (0b011010011, 9),  (0b011010100, 9),  (0b011010101, 9),
    (0b011010110, 9),  (0b011010111, 9),  (0b011011000, 9),  (0b011011001, 9),
    (0b011011010, 9),  (0b011011011, 9),  (0b010011000, 9),  (0b010011001, 9),
    (0b010011010, 9),  (0b011000, 6),     (0b010011011, 9),
];

// Black Make-up Codes (64, 128, ..., 1728) — index = mult - 1
const BLACK_MAKEUP: [(u32, u32); 27] = [
    (0b0000001111, 10),    (0b000011001000, 12),  (0b000011001001, 12),  (0b000001011011, 12),
    (0b000000110011, 12),  (0b000000110100, 12),  (0b000000110101, 12),  (0b0000001101100, 13),
    (0b0000001101101, 13), (0b0000001001010, 13), (0b0000001001011, 13), (0b0000001001100, 13),
    (0b0000001001101, 13), (0b0000001110010, 13), (0b0000001110011, 13), (0b0000001110100, 13),
    (0b0000001110101, 13), (0b0000001110110, 13), (0b0000001110111, 13), (0b0000001010010, 13),
    (0b0000001010011, 13), (0b0000001010100, 13), (0b0000001010101, 13), (0b0000001011010, 13),
    (0b0000001011011, 13), (0b0000001100100, 13), (0b0000001100101, 13),
];

// Extended Make-up Codes shared by White and Black (1792, 1856, ..., 2560) — index = mult - 28
const EXT_MAKEUP: [(u32, u32); 13] = [
    (0b00000001000, 11),  (0b00000001100, 11),  (0b00000001101, 11),  (0b000000010010, 12),
    (0b000000010011, 12), (0b000000010100, 12), (0b000000010101, 12), (0b000000010110, 12),
    (0b000000010111, 12), (0b000000011100, 12), (0b000000011101, 12), (0b000000011110, 12),
    (0b000000011111, 12),
];
