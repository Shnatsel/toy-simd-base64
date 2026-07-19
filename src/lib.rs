use fearless_simd::{prelude::*, u8x64};

pub const LANE_BYTES: usize = 64;
pub const DECODED_LANE_BYTES: usize = LANE_BYTES / 4 * 3;
pub const TILE_BYTES: usize = 512;
pub const DECODED_TILE_BYTES: usize = TILE_BYTES / 4 * 3;
pub const LANES_PER_TILE: usize = TILE_BYTES / LANE_BYTES;

pub const BASE64_ALPHABET: [u8; LANE_BYTES] =
    *b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

const DECODE_OFFSETS: [u8; LANE_BYTES] = decode_offsets();
const PACK_LEFT_SHIFTS: [u8; LANE_BYTES] = repeating_4([2, 4, 6, 0]);
const PACK_RIGHT_SHIFTS: [u8; LANE_BYTES] = repeating_4([0, 4, 2, 0]);
const PACKED_OUTPUT_INDICES: [u8; LANE_BYTES] = packed_output_indices();

// Decode unpadded Base64 ASCII in 512-byte input tiles. This intentionally
// ignores padding, invalid bytes, and tails so the benchmark can focus on the
// hot-loop pieces: ASCII classification and 4-sextets-to-3-bytes packing.
#[inline(always)]
pub fn base64_decode_512<S: Simd>(simd: S, ascii: &[u8], out: &mut [u8]) -> usize {
    assert_eq!(ascii.len() % TILE_BYTES, 0);

    let decoded_len = ascii.len() / 4 * 3;

    // The algorithm stores one full u8x64 per 64 input bytes, even though only
    // the first 48 output bytes are live. The spare bytes are harmless slop,
    // and avoiding a 48-byte copy keeps the benchmark closer to the SIMD loop.
    assert!(out.len() >= decoded_len + (LANE_BYTES - DECODED_LANE_BYTES));

    let offsets = u8x64::from_slice(simd, &DECODE_OFFSETS);
    let left_shifts = u8x64::from_slice(simd, &PACK_LEFT_SHIFTS);
    let right_shifts = u8x64::from_slice(simd, &PACK_RIGHT_SHIFTS);
    let packed_output_indices = u8x64::from_slice(simd, &PACKED_OUTPUT_INDICES);

    let mut dst_start = 0;

    for src_tile in ascii.chunks_exact(TILE_BYTES) {
        // One logical tile is 512 input bytes, handled as eight 512-bit vectors.
        for lane in 0..LANES_PER_TILE {
            let start = lane * LANE_BYTES;
            let end = start + LANE_BYTES;

            let ascii = u8x64::from_slice(simd, &src_tile[start..end]);
            let decoded = decode_base64_ascii_lane(
                simd,
                ascii,
                offsets,
                left_shifts,
                right_shifts,
                packed_output_indices,
            );

            decoded.store_slice(&mut out[dst_start..dst_start + LANE_BYTES]);
            dst_start += DECODED_LANE_BYTES;
        }
    }

    decoded_len
}

#[inline(always)]
fn decode_base64_ascii_lane<S: Simd>(
    simd: S,
    ascii: u8x64<S>,
    offsets: u8x64<S>,
    left_shifts: u8x64<S>,
    right_shifts: u8x64<S>,
    packed_output_indices: u8x64<S>,
) -> u8x64<S> {
    // Perfect-hash the Base64 alphabet by high nibble. The ranges have these
    // hashes: '/' => 1, '+' => 2, '0'..='9' => 3, 'A'..='Z' => 4 or 5,
    // and 'a'..='z' => 6 or 7.
    let slash_adjust = ascii
        .simd_eq(b'/')
        .select(u8x64::splat(simd, 1), u8x64::splat(simd, 0));
    let hashes = (ascii >> 4) - slash_adjust;

    // Look up the per-range subtraction constant. This is the dynamic 512-bit
    // swizzle that the benchmark is meant to exercise; the shuffle mask comes
    // from runtime ASCII bytes and changes between Criterion iterations.
    let sextets = ascii - offsets.swizzle_dyn_precise(hashes);

    // Pack each quartet [a, b, c, d] of sextets into bytes:
    // [a << 2 | b >> 4, b << 4 | c >> 2, c << 6 | d, garbage].
    let lo = sextets << left_shifts;
    let hi = (sextets >> right_shifts).rotate_elements_left::<1>();
    let decoded_with_gaps = lo | hi;

    // Drop every fourth garbage lane, producing 48 decoded bytes in the low
    // lanes and zeros in the unused high lanes.
    decoded_with_gaps.swizzle_dyn_precise(packed_output_indices)
}

pub fn fill_base64_ascii(mut seed: u64, bytes: &mut [u8]) {
    for byte in bytes {
        seed = xorshift64(seed);
        *byte = BASE64_ALPHABET[usize::from(seed as u8 & 0x3f)];
    }
}

pub fn perturb_base64_ascii(seed: &mut u64, bytes: &mut [u8]) {
    // Touch a different mask byte between benchmark iterations. This preserves
    // stable allocation and cache behavior while keeping the shuffle dynamic.
    let index = *seed as usize % bytes.len();
    *seed = xorshift64(*seed);
    bytes[index] = BASE64_ALPHABET[usize::from(*seed as u8 & 0x3f)];
}

fn xorshift64(mut x: u64) -> u64 {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
}

const fn decode_offsets() -> [u8; LANE_BYTES] {
    let mut out = [0; LANE_BYTES];
    out[1] = 0xf0;
    out[2] = 0xed;
    out[3] = 0xfc;
    out[4] = 65;
    out[5] = 65;
    out[6] = 71;
    out[7] = 71;
    out
}

const fn repeating_4(tile: [u8; 4]) -> [u8; LANE_BYTES] {
    let mut out = [0; LANE_BYTES];
    let mut i = 0;
    while i < LANE_BYTES {
        out[i] = tile[i % 4];
        i += 1;
    }
    out
}

const fn packed_output_indices() -> [u8; LANE_BYTES] {
    let mut out = [u8::MAX; LANE_BYTES];
    let mut i = 0;
    while i < DECODED_LANE_BYTES {
        out[i] = (i + i / 3) as u8;
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use fearless_simd::{Level, dispatch};

    use super::*;

    #[test]
    fn decode_matches_scalar_base64() {
        let mut input = [0_u8; TILE_BYTES];
        let mut actual = [0_u8; TILE_BYTES];
        let mut expected = [0_u8; DECODED_TILE_BYTES];

        fill_base64_ascii(0x1234_5678_9abc_def0, &mut input);

        let level = Level::new();
        let decoded_len =
            dispatch!(level, simd => { base64_decode_512(simd, &input, &mut actual) });

        scalar_base64_decode(&input, &mut expected);

        assert_eq!(decoded_len, expected.len());
        assert_eq!(&actual[..decoded_len], expected);
    }

    fn scalar_base64_decode(input: &[u8], out: &mut [u8]) {
        assert_eq!(input.len() / 4 * 3, out.len());

        for (src, dst) in input.chunks_exact(4).zip(out.chunks_exact_mut(3)) {
            let a = scalar_sextet(src[0]);
            let b = scalar_sextet(src[1]);
            let c = scalar_sextet(src[2]);
            let d = scalar_sextet(src[3]);

            dst[0] = (a << 2) | (b >> 4);
            dst[1] = (b << 4) | (c >> 2);
            dst[2] = (c << 6) | d;
        }
    }

    fn scalar_sextet(byte: u8) -> u8 {
        match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => unreachable!(),
        }
    }
}
