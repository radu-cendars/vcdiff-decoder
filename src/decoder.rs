//! VCDIFF decoder implementation
//!
//! This module contains the main decoder logic that processes VCDIFF delta files
//! according to RFC 3284.

use crate::cache::{NearCache, SameCache};
use crate::error::{Result, VcdiffError};
use crate::instruction::{
    execute_instruction, tokenize_instructions, ExecutionContext, Instruction,
};
use crate::varint::decode_integer_usize;

/// VCDIFF magic number: "VCD\0"
const VCDIFF_MAGIC: [u8; 4] = [214, 195, 196, 0];

/// Default near cache size per RFC 3284
const DEFAULT_NEAR_SIZE: usize = 4;

/// Default same cache size per RFC 3284
const DEFAULT_SAME_SIZE: usize = 3;

/// Header size in bytes (magic + hdr_indicator)
const HEADER_SIZE: usize = 5;

/// Parsed delta window containing all components needed for decoding
struct DeltaWindow<'a> {
    /// Target window length (size of decoded output)
    target_length: usize,
    /// Data section bytes
    data: &'a [u8],
    /// Decoded instructions
    instructions: Vec<Instruction>,
    /// Address section bytes
    addresses: &'a [u8],
}

/// VCDIFF decoder
///
/// Decodes VCDIFF delta files according to RFC 3284.
///
/// # Example
///
/// ```ignore
/// use vcdiff_decoder::decode;
///
/// let delta = /* VCDIFF delta bytes */;
/// let source = /* original source bytes */;
/// let target = decode(&delta, &source).unwrap();
/// ```
pub struct VcdiffDecoder<'a> {
    /// The delta file bytes
    delta: &'a [u8],
    /// Current position in the delta
    position: usize,
    /// The source file bytes
    source: &'a [u8],
}

impl<'a> VcdiffDecoder<'a> {
    /// Creates a new decoder for the given delta and source.
    #[inline]
    pub fn new(delta: &'a [u8], source: &'a [u8]) -> Self {
        Self {
            delta,
            position: 0,
            source,
        }
    }

    /// Decodes the delta and returns the target bytes.
    pub fn decode(&mut self) -> Result<Vec<u8>> {
        self.consume_header()?;

        // Collect all target windows
        let mut target_windows: Vec<Vec<u8>> = Vec::new();
        let mut total_length = 0;

        while self.position < self.delta.len() {
            let window = self.consume_window()?;
            total_length += window.len();
            target_windows.push(window);
        }

        // Concatenate all windows into final target
        let mut target = Vec::with_capacity(total_length);
        for window in target_windows {
            target.extend_from_slice(&window);
        }

        Ok(target)
    }

    /// Validates and consumes the VCDIFF header.
    fn consume_header(&mut self) -> Result<()> {
        if self.delta.len() < HEADER_SIZE {
            return Err(VcdiffError::InvalidDelta("delta too short for header"));
        }

        // Check magic number
        if self.delta[0..4] != VCDIFF_MAGIC {
            return Err(VcdiffError::InvalidDelta("first 4 bytes not VCD magic"));
        }

        // Check header indicator
        let hdr_indicator = self.delta[4];

        // VCD_DECOMPRESS (bit 0)
        if hdr_indicator & 0x01 != 0 {
            return Err(VcdiffError::NotImplemented(
                "VCD_DECOMPRESS is set in Hdr_Indicator",
            ));
        }

        // VCD_CODETABLE (bit 1)
        if hdr_indicator & 0x02 != 0 {
            return Err(VcdiffError::NotImplemented(
                "VCD_CODETABLE is set in Hdr_Indicator",
            ));
        }

        self.position = HEADER_SIZE;
        Ok(())
    }

    /// Consumes a single window and returns the decoded target bytes.
    fn consume_window(&mut self) -> Result<Vec<u8>> {
        if self.position >= self.delta.len() {
            return Err(VcdiffError::UnexpectedEof);
        }

        let win_indicator = self.delta[self.position];
        self.position += 1;

        // VCD_SOURCE (bit 0)
        let vcd_source = win_indicator & 0x01 != 0;
        // VCD_TARGET (bit 1)
        let vcd_target = win_indicator & 0x02 != 0;

        if vcd_source && vcd_target {
            return Err(VcdiffError::InvalidDelta(
                "VCD_SOURCE and VCD_TARGET cannot both be set",
            ));
        }

        if vcd_target {
            return Err(VcdiffError::NotImplemented(
                "VCD_TARGET in Win_Indicator is not supported",
            ));
        }

        let (source_segment, delta_length) = if vcd_source {
            // Read source segment length and position
            let (source_segment_length, pos) = decode_integer_usize(self.delta, self.position)?;
            let (source_segment_position, pos) = decode_integer_usize(self.delta, pos)?;
            let (delta_length, pos) = decode_integer_usize(self.delta, pos)?;
            self.position = pos;

            // Validate source segment bounds
            let segment_end = source_segment_position.saturating_add(source_segment_length);
            if segment_end > self.source.len() {
                return Err(VcdiffError::AddressOutOfBounds);
            }

            let segment = &self.source[source_segment_position..segment_end];
            (Some(segment), delta_length)
        } else {
            // No source segment
            let (delta_length, pos) = decode_integer_usize(self.delta, self.position)?;
            self.position = pos;
            (None, delta_length)
        };

        // Parse the delta window
        let window = self.parse_delta_window(self.position)?;

        // Build the target window
        let target = self.build_target_window(source_segment, &window)?;

        // Advance position past the delta
        self.position += delta_length;

        Ok(target)
    }

    /// Parses a delta window at the given position.
    fn parse_delta_window(&self, mut position: usize) -> Result<DeltaWindow<'_>> {
        // Target window length
        let (target_length, pos) = decode_integer_usize(self.delta, position)?;
        position = pos;

        // Delta indicator - must be 0 (no compression)
        if position >= self.delta.len() {
            return Err(VcdiffError::UnexpectedEof);
        }
        let delta_indicator = self.delta[position];
        if delta_indicator != 0 {
            return Err(VcdiffError::NotImplemented(
                "VCD_DATACOMP, VCD_INSTCOMP, or VCD_ADDRCOMP in Delta_Indicator",
            ));
        }
        position += 1;

        // Section lengths
        let (data_length, pos) = decode_integer_usize(self.delta, position)?;
        let (instructions_length, pos) = decode_integer_usize(self.delta, pos)?;
        let (addresses_length, pos) = decode_integer_usize(self.delta, pos)?;
        position = pos;

        // Extract sections
        let data_end = position + data_length;
        if data_end > self.delta.len() {
            return Err(VcdiffError::UnexpectedEof);
        }
        let data = &self.delta[position..data_end];

        let instructions_end = data_end + instructions_length;
        if instructions_end > self.delta.len() {
            return Err(VcdiffError::UnexpectedEof);
        }
        let instructions_data = &self.delta[data_end..instructions_end];
        let instructions = tokenize_instructions(instructions_data)?;

        let addresses_end = instructions_end + addresses_length;
        if addresses_end > self.delta.len() {
            return Err(VcdiffError::UnexpectedEof);
        }
        let addresses = &self.delta[instructions_end..addresses_end];

        Ok(DeltaWindow {
            target_length,
            data,
            instructions,
            addresses,
        })
    }

    /// Builds the target window by executing all instructions.
    fn build_target_window(
        &self,
        source_segment: Option<&[u8]>,
        window: &DeltaWindow<'_>,
    ) -> Result<Vec<u8>> {
        let source_len = source_segment.map_or(0, |s| s.len());
        let total_len = source_len + window.target_length;

        // Create combined buffer: source segment + target space
        let mut u_buffer = vec![0u8; total_len];

        // Copy source segment if present
        if let Some(source) = source_segment {
            u_buffer[..source_len].copy_from_slice(source);
        }

        // Create execution context
        let mut ctx = ExecutionContext {
            u_buffer: &mut u_buffer,
            u_target_offset: source_len,
            u_target_position: source_len,
            data: window.data,
            data_position: 0,
            addresses: window.addresses,
            addresses_position: 0,
            near_cache: NearCache::new(DEFAULT_NEAR_SIZE),
            same_cache: SameCache::new(DEFAULT_SAME_SIZE),
        };

        // Execute all instructions
        for instruction in &window.instructions {
            execute_instruction(&mut ctx, instruction)?;
        }

        // Extract target window from combined buffer
        let target = u_buffer[source_len..].to_vec();
        Ok(target)
    }
}

/// Decodes a VCDIFF delta, applying it to the source to produce the target.
///
/// # Arguments
///
/// * `delta` - The VCDIFF format delta/patch bytes
/// * `source` - The source bytes to apply the delta to
///
/// # Returns
///
/// The decoded target bytes, or an error if decoding fails.
///
/// # Example
///
/// ```ignore
/// use vcdiff_decoder::decode;
///
/// let delta = include_bytes!("patch.vcdiff");
/// let source = include_bytes!("original.txt");
/// let target = decode(delta, source).unwrap();
/// ```
#[inline]
pub fn decode(delta: &[u8], source: &[u8]) -> Result<Vec<u8>> {
    let mut decoder = VcdiffDecoder::new(delta, source);
    decoder.decode()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_invalid_magic() {
        let delta = [0, 0, 0, 0, 0];
        let result = decode(&delta, &[]);
        assert!(matches!(result, Err(VcdiffError::InvalidDelta(_))));
    }

    #[test]
    fn test_too_short() {
        let delta = [214, 195, 196];
        let result = decode(&delta, &[]);
        assert!(matches!(result, Err(VcdiffError::InvalidDelta(_))));
    }

    #[test]
    fn test_vcd_decompress_not_supported() {
        let delta = [214, 195, 196, 0, 0x01];
        let result = decode(&delta, &[]);
        assert!(matches!(result, Err(VcdiffError::NotImplemented(_))));
    }

    #[test]
    fn test_vcd_codetable_not_supported() {
        let delta = [214, 195, 196, 0, 0x02];
        let result = decode(&delta, &[]);
        assert!(matches!(result, Err(VcdiffError::NotImplemented(_))));
    }

    #[test]
    fn test_empty_delta_valid_header() {
        // Valid header with no windows
        let delta = [214, 195, 196, 0, 0];
        let result = decode(&delta, &[]).unwrap();
        assert!(result.is_empty());
    }
}
