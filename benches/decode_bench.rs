//! Benchmarks for VCDIFF decoder performance
//!
//! Run with: cargo bench

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use vcdiff_decoder::decode;
use vcdiff_decoder::simd::{compare_bytes, copy_bytes, copy_overlapping, fill_bytes};

// ============================================================================
// SIMD Fill Benchmarks
// ============================================================================

fn bench_fill(c: &mut Criterion) {
    let mut group = c.benchmark_group("fill");

    for size in [16, 64, 256, 1024, 4096, 65536, 1048576].iter() {
        group.throughput(Throughput::Bytes(*size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), size, |b, &size| {
            let mut buf = vec![0u8; size];
            b.iter(|| {
                fill_bytes(black_box(&mut buf), 0xAB);
                black_box(&buf);
            });
        });
    }

    group.finish();
}

// ============================================================================
// SIMD Copy Benchmarks
// ============================================================================

fn bench_copy(c: &mut Criterion) {
    let mut group = c.benchmark_group("copy");

    for size in [16, 64, 256, 1024, 4096, 65536, 1048576].iter() {
        group.throughput(Throughput::Bytes(*size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), size, |b, &size| {
            let src = vec![0xABu8; size];
            let mut dst = vec![0u8; size];
            b.iter(|| {
                copy_bytes(black_box(&mut dst), black_box(&src));
                black_box(&dst);
            });
        });
    }

    group.finish();
}

// ============================================================================
// Overlapping Copy Benchmarks (RLE patterns)
// ============================================================================

fn bench_overlapping_rle(c: &mut Criterion) {
    let mut group = c.benchmark_group("overlapping_rle");

    // Single byte RLE (most common pattern)
    group.throughput(Throughput::Bytes(1024));
    group.bench_function("single_byte_1kb", |b| {
        let mut buf = vec![0u8; 1024];
        buf[0] = 0xAB;
        b.iter(|| {
            copy_overlapping(black_box(&mut buf), 0, 1, 1023);
            black_box(&buf);
        });
    });

    // Two byte pattern
    group.bench_function("pattern_2_1kb", |b| {
        let mut buf = vec![0u8; 1024];
        buf[0] = 0xAB;
        buf[1] = 0xCD;
        b.iter(|| {
            copy_overlapping(black_box(&mut buf), 0, 2, 1022);
            black_box(&buf);
        });
    });

    // 16 byte pattern
    group.bench_function("pattern_16_1kb", |b| {
        let mut buf = vec![0u8; 1024];
        for i in 0..16 {
            buf[i] = i as u8;
        }
        b.iter(|| {
            copy_overlapping(black_box(&mut buf), 0, 16, 1008);
            black_box(&buf);
        });
    });

    // Non-overlapping (should use fast path)
    group.throughput(Throughput::Bytes(1024));
    group.bench_function("non_overlapping_1kb", |b| {
        let mut buf = vec![0u8; 2048];
        for i in 0..1024 {
            buf[i] = i as u8;
        }
        b.iter(|| {
            copy_overlapping(black_box(&mut buf), 0, 1024, 1024);
            black_box(&buf);
        });
    });

    group.finish();
}

// ============================================================================
// Compare Benchmarks
// ============================================================================

fn bench_compare(c: &mut Criterion) {
    let mut group = c.benchmark_group("compare");

    for size in [64, 256, 1024, 4096].iter() {
        group.throughput(Throughput::Bytes(*size as u64));

        // Equal comparison
        group.bench_with_input(BenchmarkId::new("equal", size), size, |b, &size| {
            let a = vec![0xABu8; size];
            let c = vec![0xABu8; size];
            b.iter(|| {
                black_box(compare_bytes(black_box(&a), black_box(&c)));
            });
        });

        // Different at end
        group.bench_with_input(BenchmarkId::new("diff_late", size), size, |b, &size| {
            let a = vec![0xABu8; size];
            let mut c = vec![0xABu8; size];
            c[size - 1] = 0xFF;
            b.iter(|| {
                black_box(compare_bytes(black_box(&a), black_box(&c)));
            });
        });
    }

    group.finish();
}

// ============================================================================
// Full Decode Benchmarks
// ============================================================================

/// Creates a simple VCDIFF delta that uses RUN instruction
fn create_run_delta(size: usize) -> Vec<u8> {
    // Calculate instruction encoding
    let inst_len = 1 + encode_varint_len(size); // RUN opcode + size varint

    // Calculate delta content length
    // target_len_varint + delta_indicator(1) + data_len_varint + inst_len_varint + addr_len_varint + data(1) + instructions
    let delta_content_len =
        encode_varint_len(size) + 1 + 1 + encode_varint_len(inst_len) + 1 + 1 + inst_len;

    let mut delta = vec![
        // Header
        214, 195, 196, 0, // VCD\0
        0, // hdr_indicator
        // Window
        0, // win_indicator (no source)
    ];

    // delta_length
    encode_varint(&mut delta, delta_content_len);

    // target_window_length
    encode_varint(&mut delta, size);

    // delta_indicator
    delta.push(0);

    // data_length (1 byte for RUN)
    delta.push(1);

    // instructions_length
    encode_varint(&mut delta, inst_len);

    // addresses_length
    delta.push(0);

    // Data section (1 byte)
    delta.push(b'X');

    // Instructions: RUN with size
    delta.push(0); // RUN opcode
    encode_varint(&mut delta, size);

    delta
}

/// Creates a VCDIFF delta that copies from source
fn create_copy_delta(size: usize) -> Vec<u8> {
    // Calculate instruction length
    let inst_len = if size >= 4 && size <= 18 {
        1
    } else {
        1 + encode_varint_len(size)
    };

    // Calculate delta content length
    // target_len_varint + delta_indicator(1) + data_len_varint + inst_len_varint + addr_len_varint + instructions + addresses
    let delta_content_len =
        encode_varint_len(size) + 1 + 1 + encode_varint_len(inst_len) + 1 + inst_len + 1;

    let mut delta = vec![
        // Header
        214, 195, 196, 0, // VCD\0
        0, // hdr_indicator
        // Window
        1, // win_indicator (VCD_SOURCE)
    ];

    // source_segment_length
    encode_varint(&mut delta, size);

    // source_segment_position
    delta.push(0);

    // delta_length
    encode_varint(&mut delta, delta_content_len);

    // target_window_length
    encode_varint(&mut delta, size);

    // delta_indicator
    delta.push(0);

    // data_length
    delta.push(0);

    // instructions_length
    encode_varint(&mut delta, inst_len);

    // addresses_length
    delta.push(1);

    // Instructions
    if size >= 4 && size <= 18 {
        delta.push((size + 16) as u8); // COPY mode 0, inline size
    } else {
        delta.push(19); // COPY mode 0, size from varint
        encode_varint(&mut delta, size);
    }

    // Address: 0
    delta.push(0);

    delta
}

/// Creates a VCDIFF delta that uses ADD instruction
fn create_add_delta(data: &[u8]) -> Vec<u8> {
    let size = data.len();

    // Calculate instruction length
    let inst_len = if size >= 1 && size <= 17 {
        1
    } else {
        1 + encode_varint_len(size)
    };

    // Calculate delta content length
    // target_len_varint + delta_indicator(1) + data_len_varint + inst_len_varint + addr_len_varint + data + instructions
    let delta_content_len = encode_varint_len(size)
        + 1
        + encode_varint_len(size)
        + encode_varint_len(inst_len)
        + 1
        + size
        + inst_len;

    let mut delta = vec![
        // Header
        214, 195, 196, 0, // VCD\0
        0, // hdr_indicator
        // Window
        0, // win_indicator (no source)
    ];

    // delta_length
    encode_varint(&mut delta, delta_content_len);

    // target_window_length
    encode_varint(&mut delta, size);

    // delta_indicator
    delta.push(0);

    // data_length
    encode_varint(&mut delta, size);

    // instructions_length
    encode_varint(&mut delta, inst_len);

    // addresses_length
    delta.push(0);

    // Data section
    delta.extend_from_slice(data);

    // Instructions
    if size >= 1 && size <= 17 {
        delta.push((size + 1) as u8); // ADD inline size
    } else {
        delta.push(1); // ADD with varint size
        encode_varint(&mut delta, size);
    }

    delta
}

fn encode_varint(buf: &mut Vec<u8>, mut value: usize) {
    if value < 128 {
        buf.push(value as u8);
        return;
    }

    let mut bytes = Vec::new();
    while value > 0 {
        bytes.push((value & 0x7F) as u8);
        value >>= 7;
    }

    for (i, byte) in bytes.iter().rev().enumerate() {
        if i < bytes.len() - 1 {
            buf.push(*byte | 0x80);
        } else {
            buf.push(*byte);
        }
    }
}

fn encode_varint_len(value: usize) -> usize {
    if value < 128 {
        1
    } else if value < 16384 {
        2
    } else if value < 2097152 {
        3
    } else if value < 268435456 {
        4
    } else {
        5
    }
}

fn bench_decode_run(c: &mut Criterion) {
    let mut group = c.benchmark_group("decode_run");

    for size in [1024, 65536, 1048576].iter() {
        group.throughput(Throughput::Bytes(*size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), size, |b, &size| {
            let delta = create_run_delta(size);
            let source: &[u8] = &[];
            b.iter(|| {
                black_box(decode(black_box(&delta), black_box(source)).unwrap());
            });
        });
    }

    group.finish();
}

fn bench_decode_copy(c: &mut Criterion) {
    let mut group = c.benchmark_group("decode_copy");

    for size in [1024, 65536, 1048576].iter() {
        group.throughput(Throughput::Bytes(*size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), size, |b, &size| {
            let source = vec![0xABu8; size];
            let delta = create_copy_delta(size);
            b.iter(|| {
                black_box(decode(black_box(&delta), black_box(&source)).unwrap());
            });
        });
    }

    group.finish();
}

fn bench_decode_add(c: &mut Criterion) {
    let mut group = c.benchmark_group("decode_add");

    for size in [1024, 65536].iter() {
        group.throughput(Throughput::Bytes(*size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), size, |b, &size| {
            let data = vec![0xABu8; size];
            let delta = create_add_delta(&data);
            let source: &[u8] = &[];
            b.iter(|| {
                black_box(decode(black_box(&delta), black_box(source)).unwrap());
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_fill,
    bench_copy,
    bench_overlapping_rle,
    bench_compare,
    bench_decode_run,
    bench_decode_copy,
    bench_decode_add,
);

criterion_main!(benches);
