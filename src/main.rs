fn main() {
    let level = fearless_simd::Level::new();
    let mut input = vec![0; swizzle_bench::TILE_BYTES];
    let mut output = vec![0; swizzle_bench::TILE_BYTES];

    swizzle_bench::fill_base64_ascii(0x1234_5678_9abc_def0, &mut input);
    let decoded_len = fearless_simd::dispatch!(level, simd => {
        swizzle_bench::base64_decode_512(simd, &input, &mut output)
    });

    println!("level = {level:?}, decoded_len = {decoded_len}");
}
