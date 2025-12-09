//! SIMD-optimized memory operations for VCDIFF decoding
//!
//! This module provides SIMD-accelerated implementations of common memory
//! operations used during VCDIFF decoding. These operations are optimized
//! for multiple platforms:
//!
//! - **x86_64**: AVX-512, AVX2, SSE2 (runtime feature detection)
//! - **aarch64**: NEON
//! - **wasm32**: SIMD128
//!
//! The implementation uses compile-time feature detection where possible
//! and falls back to optimized scalar code when SIMD is not available.

// ============================================================================
// x86_64 SIMD imports
// ============================================================================

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

// ============================================================================
// ARM NEON imports
// ============================================================================

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

// ============================================================================
// WASM SIMD imports
// ============================================================================

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::*;

// ============================================================================
// Constants
// ============================================================================

/// Threshold below which scalar operations are faster due to SIMD setup overhead
const SIMD_THRESHOLD: usize = 32;

// ============================================================================
// Runtime feature detection for x86_64
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod x86_features {
    use std::sync::atomic::{AtomicU8, Ordering};

    const UNINIT: u8 = 0;
    const AVX512: u8 = 4;
    const AVX2: u8 = 3;
    const SSE2: u8 = 2;
    const NONE: u8 = 1;

    static DETECTED: AtomicU8 = AtomicU8::new(UNINIT);

    #[inline]
    pub fn detect() -> u8 {
        let cached = DETECTED.load(Ordering::Relaxed);
        if cached != UNINIT {
            return cached;
        }

        let level = detect_impl();
        DETECTED.store(level, Ordering::Relaxed);
        level
    }

    fn detect_impl() -> u8 {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            AVX512
        } else if is_x86_feature_detected!("avx2") {
            AVX2
        } else if is_x86_feature_detected!("sse2") {
            SSE2
        } else {
            NONE
        }
    }

    #[inline(always)]
    pub fn has_avx512() -> bool {
        detect() >= AVX512
    }

    #[inline(always)]
    pub fn has_avx2() -> bool {
        detect() >= AVX2
    }

    #[inline(always)]
    pub fn has_sse2() -> bool {
        detect() >= SSE2
    }
}

// ============================================================================
// FILL BYTES - Fill memory with a repeated byte value
// ============================================================================

/// Fills a slice with a repeated byte value using the best available SIMD.
///
/// This function automatically selects the optimal implementation based on
/// the target architecture and available CPU features.
///
/// # Arguments
/// * `dest` - The destination slice to fill
/// * `value` - The byte value to fill with
///
/// # Example
/// ```
/// use vcdiff_decoder::simd::fill_bytes;
/// let mut buffer = [0u8; 64];
/// fill_bytes(&mut buffer, 0xFF);
/// assert!(buffer.iter().all(|&b| b == 0xFF));
/// ```
#[inline]
pub fn fill_bytes(dest: &mut [u8], value: u8) {
    let len = dest.len();

    if len == 0 {
        return;
    }

    if len < SIMD_THRESHOLD {
        fill_bytes_scalar(dest, value);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if x86_features::has_avx512() {
            unsafe { fill_bytes_avx512(dest, value) };
            return;
        }
        if x86_features::has_avx2() {
            unsafe { fill_bytes_avx2(dest, value) };
            return;
        }
        if x86_features::has_sse2() {
            unsafe { fill_bytes_sse2(dest, value) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe { fill_bytes_neon(dest, value) };
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { fill_bytes_wasm_simd(dest, value) };
        return;
    }

    // Fallback
    #[allow(unreachable_code)]
    {
        dest.fill(value);
    }
}

/// Scalar fill implementation
#[inline(always)]
fn fill_bytes_scalar(dest: &mut [u8], value: u8) {
    for byte in dest.iter_mut() {
        *byte = value;
    }
}

/// AVX-512 implementation (64-byte vectors)
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn fill_bytes_avx512(dest: &mut [u8], value: u8) {
    let len = dest.len();
    let ptr = dest.as_mut_ptr();

    // Create a 64-byte vector filled with the value
    let fill_vec = _mm512_set1_epi8(value as i8);

    let mut offset = 0;

    // Process 64 bytes at a time (unrolled for better throughput)
    while offset + 128 <= len {
        _mm512_storeu_si512(ptr.add(offset) as *mut __m512i, fill_vec);
        _mm512_storeu_si512(ptr.add(offset + 64) as *mut __m512i, fill_vec);
        offset += 128;
    }

    // Process remaining 64-byte chunk
    while offset + 64 <= len {
        _mm512_storeu_si512(ptr.add(offset) as *mut __m512i, fill_vec);
        offset += 64;
    }

    // Process remaining 32 bytes with AVX2
    if offset + 32 <= len {
        let fill_vec_256 = _mm256_set1_epi8(value as i8);
        _mm256_storeu_si256(ptr.add(offset) as *mut __m256i, fill_vec_256);
        offset += 32;
    }

    // Process remaining 16 bytes with SSE2
    if offset + 16 <= len {
        let fill_vec_128 = _mm_set1_epi8(value as i8);
        _mm_storeu_si128(ptr.add(offset) as *mut __m128i, fill_vec_128);
        offset += 16;
    }

    // Handle remaining bytes
    while offset < len {
        *ptr.add(offset) = value;
        offset += 1;
    }
}

/// AVX2 implementation (32-byte vectors)
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn fill_bytes_avx2(dest: &mut [u8], value: u8) {
    let len = dest.len();
    let ptr = dest.as_mut_ptr();

    // Create a 32-byte vector filled with the value
    let fill_vec = _mm256_set1_epi8(value as i8);

    let mut offset = 0;

    // Process 64 bytes at a time (unrolled)
    while offset + 64 <= len {
        _mm256_storeu_si256(ptr.add(offset) as *mut __m256i, fill_vec);
        _mm256_storeu_si256(ptr.add(offset + 32) as *mut __m256i, fill_vec);
        offset += 64;
    }

    // Process remaining 32-byte chunk
    while offset + 32 <= len {
        _mm256_storeu_si256(ptr.add(offset) as *mut __m256i, fill_vec);
        offset += 32;
    }

    // Process remaining 16 bytes with SSE2
    if offset + 16 <= len {
        let fill_vec_128 = _mm_set1_epi8(value as i8);
        _mm_storeu_si128(ptr.add(offset) as *mut __m128i, fill_vec_128);
        offset += 16;
    }

    // Handle remaining bytes
    while offset < len {
        *ptr.add(offset) = value;
        offset += 1;
    }
}

/// SSE2 implementation (16-byte vectors)
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn fill_bytes_sse2(dest: &mut [u8], value: u8) {
    let len = dest.len();
    let ptr = dest.as_mut_ptr();

    // Create a 16-byte vector filled with the value
    let fill_vec = _mm_set1_epi8(value as i8);

    let mut offset = 0;

    // Process 32 bytes at a time (unrolled)
    while offset + 32 <= len {
        _mm_storeu_si128(ptr.add(offset) as *mut __m128i, fill_vec);
        _mm_storeu_si128(ptr.add(offset + 16) as *mut __m128i, fill_vec);
        offset += 32;
    }

    // Process remaining 16-byte chunk
    while offset + 16 <= len {
        _mm_storeu_si128(ptr.add(offset) as *mut __m128i, fill_vec);
        offset += 16;
    }

    // Handle remaining bytes
    while offset < len {
        *ptr.add(offset) = value;
        offset += 1;
    }
}

/// ARM NEON implementation (16-byte vectors)
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn fill_bytes_neon(dest: &mut [u8], value: u8) {
    let len = dest.len();
    let ptr = dest.as_mut_ptr();

    // Create a 16-byte vector filled with the value
    let fill_vec = vdupq_n_u8(value);

    let mut offset = 0;

    // Process 64 bytes at a time (4x unrolled for better throughput)
    while offset + 64 <= len {
        vst1q_u8(ptr.add(offset), fill_vec);
        vst1q_u8(ptr.add(offset + 16), fill_vec);
        vst1q_u8(ptr.add(offset + 32), fill_vec);
        vst1q_u8(ptr.add(offset + 48), fill_vec);
        offset += 64;
    }

    // Process remaining 16-byte chunks
    while offset + 16 <= len {
        vst1q_u8(ptr.add(offset), fill_vec);
        offset += 16;
    }

    // Handle remaining bytes
    while offset < len {
        *ptr.add(offset) = value;
        offset += 1;
    }
}

/// WASM SIMD128 implementation (16-byte vectors)
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn fill_bytes_wasm_simd(dest: &mut [u8], value: u8) {
    let len = dest.len();
    let ptr = dest.as_mut_ptr();

    // Create a 16-byte vector filled with the value
    let fill_vec = u8x16_splat(value);

    let mut offset = 0;

    // Process 64 bytes at a time (unrolled)
    while offset + 64 <= len {
        v128_store(ptr.add(offset) as *mut v128, fill_vec);
        v128_store(ptr.add(offset + 16) as *mut v128, fill_vec);
        v128_store(ptr.add(offset + 32) as *mut v128, fill_vec);
        v128_store(ptr.add(offset + 48) as *mut v128, fill_vec);
        offset += 64;
    }

    // Process remaining 16-byte chunks
    while offset + 16 <= len {
        v128_store(ptr.add(offset) as *mut v128, fill_vec);
        offset += 16;
    }

    // Handle remaining bytes
    while offset < len {
        *ptr.add(offset) = value;
        offset += 1;
    }
}

// ============================================================================
// COPY BYTES - Non-overlapping memory copy
// ============================================================================

/// Copies bytes from source to destination using the best available SIMD.
///
/// # Safety
/// The source and destination must not overlap. Use `copy_overlapping` for
/// potentially overlapping regions.
///
/// # Arguments
/// * `dest` - The destination slice
/// * `src` - The source slice (must be same length as dest)
#[inline]
pub fn copy_bytes(dest: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dest.len(), src.len());

    let len = dest.len();

    if len == 0 {
        return;
    }

    if len < SIMD_THRESHOLD {
        copy_bytes_scalar(dest, src);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if x86_features::has_avx512() {
            unsafe { copy_bytes_avx512(dest, src) };
            return;
        }
        if x86_features::has_avx2() {
            unsafe { copy_bytes_avx2(dest, src) };
            return;
        }
        if x86_features::has_sse2() {
            unsafe { copy_bytes_sse2(dest, src) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe { copy_bytes_neon(dest, src) };
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { copy_bytes_wasm_simd(dest, src) };
        return;
    }

    // Fallback
    #[allow(unreachable_code)]
    {
        dest.copy_from_slice(src);
    }
}

/// Scalar copy implementation
#[inline(always)]
fn copy_bytes_scalar(dest: &mut [u8], src: &[u8]) {
    for (d, s) in dest.iter_mut().zip(src.iter()) {
        *d = *s;
    }
}

/// AVX-512 copy implementation
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn copy_bytes_avx512(dest: &mut [u8], src: &[u8]) {
    let len = dest.len();
    let dest_ptr = dest.as_mut_ptr();
    let src_ptr = src.as_ptr();

    let mut offset = 0;

    // Process 128 bytes at a time (2x unrolled)
    while offset + 128 <= len {
        let v0 = _mm512_loadu_si512(src_ptr.add(offset) as *const __m512i);
        let v1 = _mm512_loadu_si512(src_ptr.add(offset + 64) as *const __m512i);
        _mm512_storeu_si512(dest_ptr.add(offset) as *mut __m512i, v0);
        _mm512_storeu_si512(dest_ptr.add(offset + 64) as *mut __m512i, v1);
        offset += 128;
    }

    // Process remaining 64-byte chunk
    while offset + 64 <= len {
        let v = _mm512_loadu_si512(src_ptr.add(offset) as *const __m512i);
        _mm512_storeu_si512(dest_ptr.add(offset) as *mut __m512i, v);
        offset += 64;
    }

    // Process remaining 32 bytes
    if offset + 32 <= len {
        let v = _mm256_loadu_si256(src_ptr.add(offset) as *const __m256i);
        _mm256_storeu_si256(dest_ptr.add(offset) as *mut __m256i, v);
        offset += 32;
    }

    // Process remaining 16 bytes
    if offset + 16 <= len {
        let v = _mm_loadu_si128(src_ptr.add(offset) as *const __m128i);
        _mm_storeu_si128(dest_ptr.add(offset) as *mut __m128i, v);
        offset += 16;
    }

    // Handle remaining bytes
    while offset < len {
        *dest_ptr.add(offset) = *src_ptr.add(offset);
        offset += 1;
    }
}

/// AVX2 copy implementation
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn copy_bytes_avx2(dest: &mut [u8], src: &[u8]) {
    let len = dest.len();
    let dest_ptr = dest.as_mut_ptr();
    let src_ptr = src.as_ptr();

    let mut offset = 0;

    // Process 64 bytes at a time (2x unrolled)
    while offset + 64 <= len {
        let v0 = _mm256_loadu_si256(src_ptr.add(offset) as *const __m256i);
        let v1 = _mm256_loadu_si256(src_ptr.add(offset + 32) as *const __m256i);
        _mm256_storeu_si256(dest_ptr.add(offset) as *mut __m256i, v0);
        _mm256_storeu_si256(dest_ptr.add(offset + 32) as *mut __m256i, v1);
        offset += 64;
    }

    // Process remaining 32-byte chunk
    while offset + 32 <= len {
        let v = _mm256_loadu_si256(src_ptr.add(offset) as *const __m256i);
        _mm256_storeu_si256(dest_ptr.add(offset) as *mut __m256i, v);
        offset += 32;
    }

    // Process remaining 16 bytes
    if offset + 16 <= len {
        let v = _mm_loadu_si128(src_ptr.add(offset) as *const __m128i);
        _mm_storeu_si128(dest_ptr.add(offset) as *mut __m128i, v);
        offset += 16;
    }

    // Handle remaining bytes
    while offset < len {
        *dest_ptr.add(offset) = *src_ptr.add(offset);
        offset += 1;
    }
}

/// SSE2 copy implementation
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn copy_bytes_sse2(dest: &mut [u8], src: &[u8]) {
    let len = dest.len();
    let dest_ptr = dest.as_mut_ptr();
    let src_ptr = src.as_ptr();

    let mut offset = 0;

    // Process 32 bytes at a time (2x unrolled)
    while offset + 32 <= len {
        let v0 = _mm_loadu_si128(src_ptr.add(offset) as *const __m128i);
        let v1 = _mm_loadu_si128(src_ptr.add(offset + 16) as *const __m128i);
        _mm_storeu_si128(dest_ptr.add(offset) as *mut __m128i, v0);
        _mm_storeu_si128(dest_ptr.add(offset + 16) as *mut __m128i, v1);
        offset += 32;
    }

    // Process remaining 16-byte chunk
    while offset + 16 <= len {
        let v = _mm_loadu_si128(src_ptr.add(offset) as *const __m128i);
        _mm_storeu_si128(dest_ptr.add(offset) as *mut __m128i, v);
        offset += 16;
    }

    // Handle remaining bytes
    while offset < len {
        *dest_ptr.add(offset) = *src_ptr.add(offset);
        offset += 1;
    }
}

/// NEON copy implementation
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn copy_bytes_neon(dest: &mut [u8], src: &[u8]) {
    let len = dest.len();
    let dest_ptr = dest.as_mut_ptr();
    let src_ptr = src.as_ptr();

    let mut offset = 0;

    // Process 64 bytes at a time (4x unrolled)
    while offset + 64 <= len {
        let v0 = vld1q_u8(src_ptr.add(offset));
        let v1 = vld1q_u8(src_ptr.add(offset + 16));
        let v2 = vld1q_u8(src_ptr.add(offset + 32));
        let v3 = vld1q_u8(src_ptr.add(offset + 48));
        vst1q_u8(dest_ptr.add(offset), v0);
        vst1q_u8(dest_ptr.add(offset + 16), v1);
        vst1q_u8(dest_ptr.add(offset + 32), v2);
        vst1q_u8(dest_ptr.add(offset + 48), v3);
        offset += 64;
    }

    // Process remaining 16-byte chunks
    while offset + 16 <= len {
        let v = vld1q_u8(src_ptr.add(offset));
        vst1q_u8(dest_ptr.add(offset), v);
        offset += 16;
    }

    // Handle remaining bytes
    while offset < len {
        *dest_ptr.add(offset) = *src_ptr.add(offset);
        offset += 1;
    }
}

/// WASM SIMD copy implementation
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn copy_bytes_wasm_simd(dest: &mut [u8], src: &[u8]) {
    let len = dest.len();
    let dest_ptr = dest.as_mut_ptr();
    let src_ptr = src.as_ptr();

    let mut offset = 0;

    // Process 64 bytes at a time (4x unrolled)
    while offset + 64 <= len {
        let v0 = v128_load(src_ptr.add(offset) as *const v128);
        let v1 = v128_load(src_ptr.add(offset + 16) as *const v128);
        let v2 = v128_load(src_ptr.add(offset + 32) as *const v128);
        let v3 = v128_load(src_ptr.add(offset + 48) as *const v128);
        v128_store(dest_ptr.add(offset) as *mut v128, v0);
        v128_store(dest_ptr.add(offset + 16) as *mut v128, v1);
        v128_store(dest_ptr.add(offset + 32) as *mut v128, v2);
        v128_store(dest_ptr.add(offset + 48) as *mut v128, v3);
        offset += 64;
    }

    // Process remaining 16-byte chunks
    while offset + 16 <= len {
        let v = v128_load(src_ptr.add(offset) as *const v128);
        v128_store(dest_ptr.add(offset) as *mut v128, v);
        offset += 16;
    }

    // Handle remaining bytes
    while offset < len {
        *dest_ptr.add(offset) = *src_ptr.add(offset);
        offset += 1;
    }
}

// ============================================================================
// COPY OVERLAPPING - Memory copy that handles overlapping regions
// ============================================================================

/// Copies bytes where source and destination may overlap.
///
/// This is essential for VCDIFF COPY instructions that reference recently
/// decoded data (run-length encoding patterns).
///
/// # Arguments
/// * `buffer` - The buffer containing both source and destination
/// * `src_start` - Start index of source region
/// * `dest_start` - Start index of destination region
/// * `len` - Number of bytes to copy
#[inline]
pub fn copy_overlapping(buffer: &mut [u8], src_start: usize, dest_start: usize, len: usize) {
    debug_assert!(src_start + len <= buffer.len());
    debug_assert!(dest_start + len <= buffer.len());

    if len == 0 {
        return;
    }

    // Check if regions are non-overlapping
    if src_start + len <= dest_start || dest_start + len <= src_start {
        // Non-overlapping: use SIMD copy via copy_within
        buffer.copy_within(src_start..src_start + len, dest_start);
        return;
    }

    // Overlapping case - determine copy direction
    if src_start < dest_start {
        // Forward overlapping copy (source before destination)
        // This is the common case for RLE patterns: copy from recently written bytes
        // Must copy byte-by-byte forward to propagate values correctly
        copy_overlapping_forward(buffer, src_start, dest_start, len);
    } else {
        // Backward copy (destination before source)
        // Can potentially use SIMD for non-propagating portions
        copy_overlapping_backward(buffer, src_start, dest_start, len);
    }
}

/// Forward overlapping copy - handles RLE-style patterns
#[inline]
fn copy_overlapping_forward(buffer: &mut [u8], src_start: usize, dest_start: usize, len: usize) {
    let overlap = dest_start - src_start;

    if overlap == 0 {
        return; // No-op, source == destination
    }

    // Special case: single byte repetition (very common in RLE)
    if overlap == 1 {
        let value = buffer[src_start];
        fill_bytes(&mut buffer[dest_start..dest_start + len], value);
        return;
    }

    // Special case: small pattern repetition (2-16 bytes)
    // Copy the pattern and then tile it
    if overlap <= 16 && len >= overlap * 2 {
        // First copy the initial pattern
        for i in 0..overlap {
            buffer[dest_start + i] = buffer[src_start + i];
        }

        // Now tile the pattern using doubling strategy
        let mut copied = overlap;
        while copied < len {
            let to_copy = (copied).min(len - copied);
            // Copy from the start of dest to further in dest
            let (left, right) = buffer.split_at_mut(dest_start + copied);
            let src_slice = &left[dest_start..dest_start + to_copy];
            right[..to_copy].copy_from_slice(src_slice);
            copied += to_copy;
        }
        return;
    }

    // General case: byte-by-byte forward copy
    for i in 0..len {
        buffer[dest_start + i] = buffer[src_start + i];
    }
}

/// Backward overlapping copy
#[inline]
fn copy_overlapping_backward(buffer: &mut [u8], src_start: usize, dest_start: usize, len: usize) {
    // For backward copy, we can often use SIMD for the non-overlapping portion
    let overlap = src_start - dest_start;

    if overlap >= len {
        // No actual overlap in the data being copied
        buffer.copy_within(src_start..src_start + len, dest_start);
        return;
    }

    // Copy the non-overlapping portion with SIMD
    if overlap > 0 {
        buffer.copy_within(src_start..src_start + overlap, dest_start);
    }

    // Copy the overlapping portion byte-by-byte (backward)
    for i in (overlap..len).rev() {
        buffer[dest_start + i] = buffer[src_start + i];
    }
}

// ============================================================================
// COMPARE BYTES - Fast byte comparison
// ============================================================================

/// Compares two byte slices for equality using SIMD.
///
/// Returns true if the slices are identical.
#[inline]
pub fn compare_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }

    let len = a.len();

    if len < SIMD_THRESHOLD {
        return a == b;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if x86_features::has_avx2() {
            return unsafe { compare_bytes_avx2(a, b) };
        }
        if x86_features::has_sse2() {
            return unsafe { compare_bytes_sse2(a, b) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { compare_bytes_neon(a, b) };
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return unsafe { compare_bytes_wasm_simd(a, b) };
    }

    #[allow(unreachable_code)]
    {
        a == b
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn compare_bytes_avx2(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    let mut offset = 0;

    // Compare 32 bytes at a time
    while offset + 32 <= len {
        let va = _mm256_loadu_si256(a_ptr.add(offset) as *const __m256i);
        let vb = _mm256_loadu_si256(b_ptr.add(offset) as *const __m256i);
        let cmp = _mm256_cmpeq_epi8(va, vb);
        let mask = _mm256_movemask_epi8(cmp);
        if mask != -1i32 {
            return false;
        }
        offset += 32;
    }

    // Compare remaining bytes
    a[offset..] == b[offset..]
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn compare_bytes_sse2(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    let mut offset = 0;

    // Compare 16 bytes at a time
    while offset + 16 <= len {
        let va = _mm_loadu_si128(a_ptr.add(offset) as *const __m128i);
        let vb = _mm_loadu_si128(b_ptr.add(offset) as *const __m128i);
        let cmp = _mm_cmpeq_epi8(va, vb);
        let mask = _mm_movemask_epi8(cmp);
        if mask != 0xFFFF {
            return false;
        }
        offset += 16;
    }

    // Compare remaining bytes
    a[offset..] == b[offset..]
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn compare_bytes_neon(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    let mut offset = 0;

    // Compare 16 bytes at a time
    while offset + 16 <= len {
        let va = vld1q_u8(a_ptr.add(offset));
        let vb = vld1q_u8(b_ptr.add(offset));
        let cmp = vceqq_u8(va, vb);
        // Check if all bytes are equal (all bits set to 1)
        let min = vminvq_u8(cmp);
        if min != 0xFF {
            return false;
        }
        offset += 16;
    }

    // Compare remaining bytes
    a[offset..] == b[offset..]
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn compare_bytes_wasm_simd(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    let mut offset = 0;

    // Compare 16 bytes at a time
    while offset + 16 <= len {
        let va = v128_load(a_ptr.add(offset) as *const v128);
        let vb = v128_load(b_ptr.add(offset) as *const v128);
        let cmp = u8x16_eq(va, vb);
        // all_true returns true if all lanes are non-zero
        if !u8x16_all_true(cmp) {
            return false;
        }
        offset += 16;
    }

    // Compare remaining bytes
    a[offset..] == b[offset..]
}

// ============================================================================
// TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // Fill tests
    #[test]
    fn test_fill_bytes_empty() {
        let mut buf: [u8; 0] = [];
        fill_bytes(&mut buf, 0xAB);
    }

    #[test]
    fn test_fill_bytes_small() {
        let mut buf = [0u8; 16];
        fill_bytes(&mut buf, 0xAB);
        assert!(buf.iter().all(|&b| b == 0xAB));
    }

    #[test]
    fn test_fill_bytes_medium() {
        let mut buf = [0u8; 64];
        fill_bytes(&mut buf, 0xCD);
        assert!(buf.iter().all(|&b| b == 0xCD));
    }

    #[test]
    fn test_fill_bytes_large() {
        let mut buf = [0u8; 1024];
        fill_bytes(&mut buf, 0xEF);
        assert!(buf.iter().all(|&b| b == 0xEF));
    }

    #[test]
    fn test_fill_bytes_unaligned_size() {
        let mut buf = [0u8; 67]; // Intentionally not aligned to SIMD width
        fill_bytes(&mut buf, 0x42);
        assert!(buf.iter().all(|&b| b == 0x42));
    }

    // Copy tests
    #[test]
    fn test_copy_bytes_empty() {
        let src: [u8; 0] = [];
        let mut dest: [u8; 0] = [];
        copy_bytes(&mut dest, &src);
    }

    #[test]
    fn test_copy_bytes_small() {
        let src = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut dest = [0u8; 8];
        copy_bytes(&mut dest, &src);
        assert_eq!(dest, src);
    }

    #[test]
    fn test_copy_bytes_medium() {
        let src: Vec<u8> = (0..64).collect();
        let mut dest = vec![0u8; 64];
        copy_bytes(&mut dest, &src);
        assert_eq!(dest, src);
    }

    #[test]
    fn test_copy_bytes_large() {
        let src: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let mut dest = vec![0u8; 256];
        copy_bytes(&mut dest, &src);
        assert_eq!(dest, src);
    }

    #[test]
    fn test_copy_bytes_unaligned() {
        let src: Vec<u8> = (0..67).map(|i| i as u8).collect();
        let mut dest = vec![0u8; 67];
        copy_bytes(&mut dest, &src);
        assert_eq!(dest, src);
    }

    // Overlapping copy tests
    #[test]
    fn test_copy_overlapping_non_overlapping() {
        let mut buf = [1, 2, 3, 4, 0, 0, 0, 0];
        copy_overlapping(&mut buf, 0, 4, 4);
        assert_eq!(buf, [1, 2, 3, 4, 1, 2, 3, 4]);
    }

    #[test]
    fn test_copy_overlapping_single_byte_rle() {
        // Most common RLE pattern: repeat a single byte
        let mut buf = [b'A', 0, 0, 0, 0, 0, 0, 0];
        copy_overlapping(&mut buf, 0, 1, 7);
        assert_eq!(&buf, b"AAAAAAAA");
    }

    #[test]
    fn test_copy_overlapping_pattern_2() {
        // Two byte pattern repetition
        let mut buf = [b'A', b'B', 0, 0, 0, 0, 0, 0];
        copy_overlapping(&mut buf, 0, 2, 6);
        assert_eq!(&buf, b"ABABABAB");
    }

    #[test]
    fn test_copy_overlapping_pattern_3() {
        // Three byte pattern
        let mut buf = [b'A', b'B', b'C', 0, 0, 0, 0, 0, 0];
        copy_overlapping(&mut buf, 0, 3, 6);
        assert_eq!(&buf, b"ABCABCABC");
    }

    #[test]
    fn test_copy_overlapping_forward() {
        // Forward overlapping copy
        let mut buf = [1, 2, 3, 4, 5, 0, 0, 0, 0, 0];
        copy_overlapping(&mut buf, 0, 3, 5);
        assert_eq!(buf, [1, 2, 3, 1, 2, 3, 1, 2, 0, 0]);
    }

    #[test]
    fn test_copy_overlapping_backward() {
        // Backward overlapping copy
        let mut buf = [0, 0, 0, 1, 2, 3, 4, 5];
        copy_overlapping(&mut buf, 3, 0, 5);
        assert_eq!(buf, [1, 2, 3, 4, 5, 3, 4, 5]);
    }

    // Compare tests
    #[test]
    fn test_compare_bytes_equal_small() {
        assert!(compare_bytes(b"hello", b"hello"));
    }

    #[test]
    fn test_compare_bytes_equal_large() {
        let a: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let b: Vec<u8> = (0..256).map(|i| i as u8).collect();
        assert!(compare_bytes(&a, &b));
    }

    #[test]
    fn test_compare_bytes_not_equal() {
        assert!(!compare_bytes(b"hello", b"world"));
    }

    #[test]
    fn test_compare_bytes_different_length() {
        assert!(!compare_bytes(b"hello", b"hell"));
    }

    #[test]
    fn test_compare_bytes_empty() {
        assert!(compare_bytes(&[], &[]));
    }

    #[test]
    fn test_compare_bytes_single_diff() {
        let a = vec![0u8; 100];
        let mut b = vec![0u8; 100];
        b[50] = 1; // Single difference in the middle
        assert!(!compare_bytes(&a, &b));
    }
}
