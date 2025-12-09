//! # VCDIFF Decoder
//!
//! A high-performance VCDIFF (RFC 3284) decoder with optional WebAssembly and SIMD support.
//!
//! This crate provides a pure Rust implementation of the VCDIFF delta decoding algorithm,
//! suitable for use in both native applications and WebAssembly environments.
//!
//! ## Features
//!
//! - **`std`** (default): Enable standard library support
//! - **`simd`**: Enable SIMD optimizations where available
//! - **`wasm`**: Enable WebAssembly bindings via `wasm-bindgen`
//!
//! ## Usage
//!
//! ```ignore
//! use vcdiff_decoder::decode;
//!
//! let delta = /* VCDIFF delta bytes */;
//! let source = /* original source bytes */;
//! let target = decode(&delta, &source).unwrap();
//! ```
//!
//! ## WebAssembly
//!
//! When compiled with the `wasm` feature, this crate exports a `decode` function
//! that can be called from JavaScript:
//!
//! ```javascript
//! import { decode } from 'vcdiff-decoder';
//!
//! const target = decode(deltaBytes, sourceBytes);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(not(feature = "std"))]
extern crate alloc;

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

pub mod cache;
pub mod decoder;
pub mod error;
pub mod instruction;
pub mod simd;
pub mod varint;

// Re-export main types and functions
pub use decoder::decode;
pub use error::{Result, VcdiffError};

// WASM bindings
#[cfg(feature = "wasm")]
mod wasm {
    use super::*;
    use js_sys::Uint8Array;
    use wasm_bindgen::prelude::*;

    /// Decodes a VCDIFF delta, applying it to the source to produce the target.
    ///
    /// # Arguments
    ///
    /// * `delta` - The VCDIFF format delta/patch as a Uint8Array
    /// * `source` - The source bytes to apply the delta to as a Uint8Array
    ///
    /// # Returns
    ///
    /// The decoded target as a Uint8Array, or throws an error if decoding fails.
    #[wasm_bindgen(js_name = decode)]
    pub fn decode_wasm(
        delta: &Uint8Array,
        source: &Uint8Array,
    ) -> std::result::Result<Uint8Array, JsValue> {
        // Convert Uint8Array to Vec<u8>
        let delta_vec = delta.to_vec();
        let source_vec = source.to_vec();

        // Decode
        match decode(&delta_vec, &source_vec) {
            Ok(target) => {
                // Convert back to Uint8Array
                let result = Uint8Array::new_with_length(target.len() as u32);
                result.copy_from(&target);
                Ok(result)
            }
            Err(e) => Err(JsValue::from_str(&e.to_string())),
        }
    }

    /// Initialize panic hook for better error messages in WASM
    #[wasm_bindgen(start)]
    pub fn init() {
        #[cfg(feature = "std")]
        {
            // Set panic hook for better error messages
            std::panic::set_hook(Box::new(console_error_panic_hook));
        }
    }

    #[cfg(feature = "std")]
    fn console_error_panic_hook(info: &std::panic::PanicHookInfo) {
        let msg = info.to_string();
        web_sys_console_error(&msg);
    }

    #[cfg(feature = "std")]
    fn web_sys_console_error(_msg: &str) {
        // This would require web-sys dependency, kept simple for now
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test vector: verify decoder structure
    #[test]
    fn test_decoder_creation() {
        // Just verify the decoder can be created with valid inputs
        let delta = [214, 195, 196, 0, 0];
        let source = [1, 2, 3];
        let result = decode(&delta, &source);
        // Should succeed with empty output (no windows)
        assert!(result.is_ok());
        assert!(result.unwrap().is_empty());
    }

    /// Test basic decode function exists and returns error for invalid input
    #[test]
    fn test_decode_invalid_header() {
        let delta = [0, 0, 0, 0, 0];
        let source = [];
        let result = decode(&delta, &source);
        assert!(result.is_err());
    }

    /// Test empty source with valid header
    #[test]
    fn test_empty_output() {
        // Valid header, no windows
        let delta = [214, 195, 196, 0, 0];
        let source = [];
        let result = decode(&delta, &source).unwrap();
        assert!(result.is_empty());
    }

    /// Test with a simple RUN instruction
    #[test]
    fn test_run_instruction() {
        let delta = [
            // Header
            214, 195, 196, 0, // VCD\0
            0, // hdr_indicator
            // Window
            0, // win_indicator (no source)
            8, // delta_length
            5, // target_window_length
            0, // delta_indicator
            1, // data_length (1 byte for RUN)
            2, // instructions_length
            0, // addresses_length
            // Data section
            b'X', // byte to repeat
            // Instructions: RUN with size 5
            0, 5, // RUN (index 0) + size varint (5)
        ];

        let source = [];
        let result = decode(&delta, &source).unwrap();
        assert_eq!(result, vec![b'X', b'X', b'X', b'X', b'X']);
    }

    /// Test ADD instruction with inline size
    #[test]
    fn test_add_instruction() {
        // Delta format:
        // - Header: 5 bytes (VCD\0 + hdr_indicator)
        // - Window: win_indicator + delta_length + [delta content]
        // - Delta content: target_len + delta_indicator + data_len + inst_len + addr_len + data + inst + addr
        let delta = [
            // Header
            214, 195, 196, 0, // VCD\0
            0, // hdr_indicator
            // Window
            0,  // win_indicator (no source)
            11, // delta_length (everything after this: 1+1+1+1+1+5+1 = 11)
            // Delta content starts here
            5, // target_window_length
            0, // delta_indicator
            5, // data_length
            1, // instructions_length
            0, // addresses_length
            // Data section (5 bytes)
            b'H', b'e', b'l', b'l', b'o',
            // Instructions: ADD with size 5 (index 6 means size = 6-1 = 5)
            6,
        ];

        let source = [];
        let result = decode(&delta, &source).unwrap();
        assert_eq!(result, b"Hello");
    }

    /// Test COPY from source
    #[test]
    fn test_copy_from_source() {
        // Delta format with VCD_SOURCE
        let delta = [
            // Header
            214, 195, 196, 0, // VCD\0
            0, // hdr_indicator
            // Window with VCD_SOURCE
            1, // win_indicator (VCD_SOURCE = 1)
            5, // source_segment_length
            0, // source_segment_position
            7, // delta_length (1+1+1+1+1+1+1 = 7)
            // Delta content
            5, // target_window_length
            0, // delta_indicator
            0, // data_length
            1, // instructions_length
            1, // addresses_length
            // Instructions: COPY mode 0, size 5 (index 21 = 16 + 5)
            21, // Addresses: address 0
            0,
        ];

        let source = b"Hello";
        let result = decode(&delta, source).unwrap();
        assert_eq!(result, b"Hello");
    }
}
