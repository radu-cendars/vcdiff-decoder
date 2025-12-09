//! Variable-length integer decoding as per RFC 3284
//!
//! VCDIFF uses a base-128 variable-length encoding where the high bit
//! of each byte indicates whether more bytes follow.

use crate::error::{Result, VcdiffError};

/// Decodes a variable-length integer from the buffer at the given position.
///
/// Returns the decoded value and the new position after the integer.
///
/// # Format
/// Each byte contributes 7 bits to the value. The high bit (0x80) indicates
/// whether more bytes follow (1 = more bytes, 0 = last byte).
///
/// # Performance
/// This function is inlined and optimized for the common case of small integers
/// that fit in 1-2 bytes.
#[inline(always)]
pub fn decode_integer(buffer: &[u8], mut position: usize) -> Result<(u64, usize)> {
    let mut value: u64 = 0;

    // Fast path for single-byte integers (most common case)
    if position < buffer.len() {
        let byte = buffer[position];
        if byte & 0x80 == 0 {
            return Ok((byte as u64, position + 1));
        }
    }

    // General case: multi-byte integer
    loop {
        if position >= buffer.len() {
            return Err(VcdiffError::UnexpectedEof);
        }

        let byte = buffer[position];

        // Check for potential overflow before shifting
        // We can safely handle up to 9 bytes (63 bits) without overflow
        if value > (u64::MAX >> 7) {
            return Err(VcdiffError::IntegerOverflow);
        }

        // Shift existing value left by 7 bits and merge with lower 7 bits of current byte
        value = (value << 7) | (byte & 0x7F) as u64;
        position += 1;

        // If high bit is not set, this is the last byte
        if byte & 0x80 == 0 {
            break;
        }
    }

    Ok((value, position))
}

/// Decodes a variable-length integer and converts it to usize.
///
/// This is a convenience wrapper that handles the common case where
/// the integer is used as a length or index.
#[inline(always)]
pub fn decode_integer_usize(buffer: &[u8], position: usize) -> Result<(usize, usize)> {
    let (value, new_pos) = decode_integer(buffer, position)?;

    // Safe conversion for 32-bit and 64-bit platforms
    #[cfg(target_pointer_width = "32")]
    {
        if value > u32::MAX as u64 {
            return Err(VcdiffError::IntegerOverflow);
        }
    }

    Ok((value as usize, new_pos))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_byte() {
        // Value 0
        let (val, pos) = decode_integer(&[0x00], 0).unwrap();
        assert_eq!(val, 0);
        assert_eq!(pos, 1);

        // Value 127 (max single byte)
        let (val, pos) = decode_integer(&[0x7F], 0).unwrap();
        assert_eq!(val, 127);
        assert_eq!(pos, 1);
    }

    #[test]
    fn test_two_bytes() {
        // Value 128 = 0x81 0x00 (10000001 00000000)
        // First byte: 1 (continuation) + 0000001 = 1
        // Second byte: 0 (no continuation) + 0000000 = 0
        // Result: (1 << 7) | 0 = 128
        let (val, pos) = decode_integer(&[0x81, 0x00], 0).unwrap();
        assert_eq!(val, 128);
        assert_eq!(pos, 2);

        // Value 255 = 0x81 0x7F
        let (val, pos) = decode_integer(&[0x81, 0x7F], 0).unwrap();
        assert_eq!(val, 255);
        assert_eq!(pos, 2);
    }

    #[test]
    fn test_position_offset() {
        let buffer = [0x00, 0x00, 0x7F, 0x00];
        let (val, pos) = decode_integer(&buffer, 2).unwrap();
        assert_eq!(val, 127);
        assert_eq!(pos, 3);
    }

    #[test]
    fn test_unexpected_eof() {
        // Continuation bit set but no more bytes
        let result = decode_integer(&[0x81], 0);
        assert!(matches!(result, Err(VcdiffError::UnexpectedEof)));
    }

    #[test]
    fn test_empty_buffer() {
        let result = decode_integer(&[], 0);
        assert!(matches!(result, Err(VcdiffError::UnexpectedEof)));
    }
}
