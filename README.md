# VCDIFF Decoder

A high-performance VCDIFF (RFC 3284) decoder written in Rust with SIMD optimizations and WebAssembly support.

## Features

- **Pure Rust implementation** - No unsafe dependencies, fully memory-safe
- **SIMD optimizations** - Automatic runtime detection and use of:
  - x86_64: AVX-512, AVX2, SSE2
  - ARM: NEON
  - WebAssembly: SIMD128
- **WebAssembly support** - Compile to WASM with `wasm-bindgen` for browser/Node.js use
- **RFC 3284 compliant** - Supports the standard VCDIFF format
- **Tested with xdelta3** - Verified compatibility with xdelta3-generated deltas

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
vcdiff-decoder = "0.1.0"
```

## Usage

### Rust

```rust
use vcdiff_decoder::decode;

fn main() {
    let source = b"Hello";
    let delta = /* VCDIFF delta bytes */;
    
    let target = decode(&delta, source).expect("Failed to decode");
    println!("Decoded: {:?}", target);
}
```

### WebAssembly

Build for WebAssembly:

```bash
cargo build --target wasm32-unknown-unknown --features wasm --release
```

Or with wasm-pack:

```bash
wasm-pack build --target web --features wasm
```

Use in JavaScript:

```javascript
import init, { decode } from './vcdiff_decoder.js';

await init();

const source = new Uint8Array([...]); // Original data
const delta = new Uint8Array([...]);  // VCDIFF delta

const target = decode(delta, source);
console.log('Decoded:', target);
```

## Features Flags

- `std` (default) - Enable standard library support
- `simd` - Enable explicit SIMD optimizations (auto-detected at runtime on x86_64)
- `wasm` - Enable WebAssembly bindings via `wasm-bindgen`

## Performance

The decoder uses SIMD instructions for memory operations when available:

| Operation | x86_64 (AVX-512) | x86_64 (AVX2) | ARM (NEON) | WASM (SIMD128) |
|-----------|------------------|---------------|------------|----------------|
| Fill      | 64 bytes/cycle   | 32 bytes/cycle| 16 bytes/cycle | 16 bytes/cycle |
| Copy      | 128 bytes/cycle  | 64 bytes/cycle| 64 bytes/cycle | 64 bytes/cycle |
| Compare   | 32 bytes/cycle   | 32 bytes/cycle| 16 bytes/cycle | 16 bytes/cycle |

The implementation automatically falls back to scalar operations for small buffers where SIMD setup overhead would exceed benefits.

## VCDIFF Format Support

### Supported Features
- Standard VCDIFF header (RFC 3284)
- VCD_SOURCE window indicator (copy from source)
- All standard instruction types:
  - ADD - Copy data from delta's data section
  - COPY - Copy from source or target window (all 9 modes)
  - RUN - Repeat a single byte
- Default code table (256 instruction combinations)
- Near cache (4 slots) and Same cache (3×256 slots) for address encoding

### Not Yet Supported
- VCD_DECOMPRESS (secondary compression)
- VCD_CODETABLE (custom code tables)
- VCD_TARGET (copy from previously decoded target windows)

## Building

### Native (with native CPU optimizations)

```bash
cargo build --release
```

### WebAssembly with SIMD

```bash
RUSTFLAGS='-C target-feature=+simd128' cargo build --target wasm32-unknown-unknown --features wasm --release
```

Or use the provided `.cargo/config.toml` which sets these flags automatically:

```bash
cargo build --target wasm32-unknown-unknown --features wasm --release
```

## Testing

Run all tests:

```bash
cargo test
```

Run integration tests (requires xdelta3):

```bash
cargo test --test integration
```

## Benchmarks

Run benchmarks (requires nightly Rust):

```bash
cargo +nightly bench
```

## License

Apache-2.0

## References

- [RFC 3284 - The VCDIFF Generic Differencing and Compression Data Format](https://tools.ietf.org/html/rfc3284)
- [Google open-vcdiff](https://github.com/google/open-vcdiff)
- [xdelta3](https://github.com/jmacd/xdelta)