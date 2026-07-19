use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fearless_simd::{Level, dispatch};
use swizzle_bench::{TILE_BYTES, base64_decode_512, fill_base64_ascii, perturb_base64_ascii};

const INPUT_BYTES: usize = TILE_BYTES * 128;

struct BenchData {
    input: Vec<u8>,
    output: Vec<u8>,
    seed: u64,
}

impl BenchData {
    fn new() -> Self {
        let mut input = vec![0; INPUT_BYTES];
        fill_base64_ascii(0x1234_5678_9abc_def0, &mut input);

        Self {
            input,
            output: vec![0; INPUT_BYTES],
            seed: 0xfedc_ba98_7654_3210,
        }
    }

    fn perturb_shuffle_mask(&mut self) {
        perturb_base64_ascii(&mut self.seed, &mut self.input);
    }
}

fn base64_decode_benchmark(c: &mut Criterion) {
    let level = Level::new();
    let mut group = c.benchmark_group("swizzle_dyn_precise");

    group.throughput(Throughput::Bytes(INPUT_BYTES as u64));

    
    group.bench_function(format!("base64_decode_512_byte_tiles/{level:?}"), |b| {
        let mut data = BenchData::new();
        b.iter(|| {
            data.perturb_shuffle_mask();
            let decoded_len = dispatch!(level, simd => base64_decode_512(
                simd,
                black_box(data.input.as_slice()),
                black_box(data.output.as_mut_slice()),
            ));
            black_box(&data.output[..decoded_len]);
        });
    });

    group.finish();
}

criterion_group!(benches, base64_decode_benchmark);
criterion_main!(benches);
