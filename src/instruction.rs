//! VCDIFF instruction definitions and execution
//!
//! VCDIFF defines three instruction types:
//!
//! - **ADD**: Copy data from the delta's data section to the target
//! - **COPY**: Copy data from the source or target window
//! - **RUN**: Repeat a single byte multiple times
//!
//! Instructions are encoded using a code table that maps byte values (0-255)
//! to instruction type, size, and mode combinations. This allows common
//! instruction patterns to be encoded in a single byte.

use crate::cache::{NearCache, SameCache};
use crate::error::{Result, VcdiffError};
use crate::simd::{copy_bytes, copy_overlapping, fill_bytes};
use crate::varint::decode_integer_usize;

/// VCDIFF instruction types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstructionType {
    /// Add data from the delta's data section
    Add,
    /// Copy data from source or previously decoded target
    Copy,
    /// Repeat a single byte
    Run,
}

/// A decoded VCDIFF instruction
#[derive(Debug, Clone, Copy)]
pub struct Instruction {
    /// The type of instruction
    pub instruction_type: InstructionType,
    /// Size of data to process
    pub size: usize,
    /// Mode for COPY instructions (address encoding mode)
    pub mode: u8,
}

impl Instruction {
    /// Creates a new ADD instruction
    #[inline(always)]
    pub const fn add(size: usize) -> Self {
        Self {
            instruction_type: InstructionType::Add,
            size,
            mode: 0,
        }
    }

    /// Creates a new COPY instruction with the given size and mode
    #[inline(always)]
    pub const fn copy(size: usize, mode: u8) -> Self {
        Self {
            instruction_type: InstructionType::Copy,
            size,
            mode,
        }
    }

    /// Creates a new RUN instruction
    #[inline(always)]
    pub const fn run(size: usize) -> Self {
        Self {
            instruction_type: InstructionType::Run,
            size,
            mode: 0,
        }
    }
}

/// Execution context for VCDIFF instructions
pub struct ExecutionContext<'a> {
    /// Combined source + target buffer for COPY operations
    /// Source segment comes first, then target window
    pub u_buffer: &'a mut [u8],
    /// Start offset of target window within u_buffer
    pub u_target_offset: usize,
    /// Current write position in the target window (relative to u_buffer start)
    pub u_target_position: usize,
    /// Data section from the delta
    pub data: &'a [u8],
    /// Current position in the data section
    pub data_position: usize,
    /// Address section from the delta
    pub addresses: &'a [u8],
    /// Current position in the address section
    pub addresses_position: usize,
    /// Near cache for COPY address encoding
    pub near_cache: NearCache,
    /// Same cache for COPY address encoding
    pub same_cache: SameCache,
}

impl<'a> ExecutionContext<'a> {
    /// Gets the next address as a variable-length integer
    #[inline(always)]
    pub fn get_next_address_integer(&mut self) -> Result<usize> {
        let (value, new_pos) = decode_integer_usize(self.addresses, self.addresses_position)?;
        self.addresses_position = new_pos;
        Ok(value)
    }

    /// Gets the next address as a single byte
    #[inline(always)]
    pub fn get_next_address_byte(&mut self) -> Result<u8> {
        if self.addresses_position >= self.addresses.len() {
            return Err(VcdiffError::UnexpectedEof);
        }
        let value = self.addresses[self.addresses_position];
        self.addresses_position += 1;
        Ok(value)
    }
}

/// Executes an ADD instruction
///
/// Copies `size` bytes from the data section to the target buffer.
/// Uses SIMD-optimized memory copy for large transfers.
#[inline(always)]
pub fn execute_add(ctx: &mut ExecutionContext, size: usize) -> Result<()> {
    let data_end = ctx.data_position + size;
    if data_end > ctx.data.len() {
        return Err(VcdiffError::UnexpectedEof);
    }

    let target_end = ctx.u_target_position + size;
    if target_end > ctx.u_buffer.len() {
        return Err(VcdiffError::AddressOutOfBounds);
    }

    // Use SIMD-optimized memory copy
    copy_bytes(
        &mut ctx.u_buffer[ctx.u_target_position..target_end],
        &ctx.data[ctx.data_position..data_end],
    );

    ctx.data_position = data_end;
    ctx.u_target_position = target_end;

    Ok(())
}

/// Executes a COPY instruction
///
/// Copies `size` bytes from the source/target buffer to the current position.
/// The address is decoded based on the mode:
/// - Mode 0: Direct address (varint)
/// - Mode 1: Address is current_position - varint
/// - Mode 2 to (2 + near_size - 1): Near cache + offset
/// - Mode (2 + near_size) and above: Same cache
#[inline(always)]
pub fn execute_copy(ctx: &mut ExecutionContext, size: usize, mode: u8) -> Result<()> {
    let near_size = ctx.near_cache.size();

    let address = if mode == 0 {
        // Mode 0: Self mode - direct address
        ctx.get_next_address_integer()?
    } else if mode == 1 {
        // Mode 1: Here mode - offset from current position
        let offset = ctx.get_next_address_integer()?;
        ctx.u_target_position.wrapping_sub(offset)
    } else {
        let m = (mode - 2) as usize;
        if m < near_size {
            // Near cache mode
            let offset = ctx.get_next_address_integer()?;
            ctx.near_cache.get(m, offset)
        } else {
            // Same cache mode
            let m = m - near_size;
            let offset = ctx.get_next_address_byte()?;
            ctx.same_cache.get(m, offset)
        }
    };

    // Update caches with the resolved address
    ctx.near_cache.update(address);
    ctx.same_cache.update(address);

    // Perform the copy
    let target_end = ctx.u_target_position + size;
    if target_end > ctx.u_buffer.len() {
        return Err(VcdiffError::AddressOutOfBounds);
    }

    // Check if source region is valid
    if address + size > ctx.u_buffer.len() {
        return Err(VcdiffError::AddressOutOfBounds);
    }

    // Use SIMD-optimized overlapping copy
    // This handles both overlapping and non-overlapping cases efficiently,
    // including RLE patterns where we copy from recently written bytes
    copy_overlapping(ctx.u_buffer, address, ctx.u_target_position, size);

    ctx.u_target_position = target_end;

    Ok(())
}

/// Executes a RUN instruction
///
/// Repeats a single byte from the data section `size` times.
/// Uses SIMD-optimized fill for large runs.
#[inline(always)]
pub fn execute_run(ctx: &mut ExecutionContext, size: usize) -> Result<()> {
    if ctx.data_position >= ctx.data.len() {
        return Err(VcdiffError::UnexpectedEof);
    }

    let target_end = ctx.u_target_position + size;
    if target_end > ctx.u_buffer.len() {
        return Err(VcdiffError::AddressOutOfBounds);
    }

    let byte = ctx.data[ctx.data_position];
    ctx.data_position += 1;

    // Use SIMD-optimized fill
    fill_bytes(&mut ctx.u_buffer[ctx.u_target_position..target_end], byte);

    ctx.u_target_position = target_end;

    Ok(())
}

/// Executes a single instruction
#[inline(always)]
pub fn execute_instruction(ctx: &mut ExecutionContext, instruction: &Instruction) -> Result<()> {
    match instruction.instruction_type {
        InstructionType::Add => execute_add(ctx, instruction.size),
        InstructionType::Copy => execute_copy(ctx, instruction.size, instruction.mode),
        InstructionType::Run => execute_run(ctx, instruction.size),
    }
}

/// Tokenizes the instruction buffer into a vector of instructions
///
/// Uses the default VCDIFF code table (RFC 3284 Appendix A).
pub fn tokenize_instructions(instructions_buffer: &[u8]) -> Result<Vec<Instruction>> {
    let mut instructions = Vec::with_capacity(instructions_buffer.len());
    let mut position = 0;

    while position < instructions_buffer.len() {
        let index = instructions_buffer[position];
        position += 1;

        match index {
            // RUN with size from next integer
            0 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::run(size));
            }

            // ADD with size from next integer
            1 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::add(size));
            }

            // ADD with size 1-17 (index - 1)
            2..=18 => {
                instructions.push(Instruction::add((index - 1) as usize));
            }

            // COPY mode 0, size from next integer
            19 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::copy(size, 0));
            }

            // COPY mode 0, size 4-18 (index - 16)
            20..=34 => {
                instructions.push(Instruction::copy((index - 16) as usize, 0));
            }

            // COPY mode 1, size from next integer
            35 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::copy(size, 1));
            }

            // COPY mode 1, size 4-18 (index - 32)
            36..=50 => {
                instructions.push(Instruction::copy((index - 32) as usize, 1));
            }

            // COPY mode 2, size from next integer
            51 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::copy(size, 2));
            }

            // COPY mode 2, size 4-18 (index - 48)
            52..=66 => {
                instructions.push(Instruction::copy((index - 48) as usize, 2));
            }

            // COPY mode 3, size from next integer
            67 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::copy(size, 3));
            }

            // COPY mode 3, size 4-18 (index - 64)
            68..=82 => {
                instructions.push(Instruction::copy((index - 64) as usize, 3));
            }

            // COPY mode 4, size from next integer
            83 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::copy(size, 4));
            }

            // COPY mode 4, size 4-18 (index - 80)
            84..=98 => {
                instructions.push(Instruction::copy((index - 80) as usize, 4));
            }

            // COPY mode 5, size from next integer
            99 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::copy(size, 5));
            }

            // COPY mode 5, size 4-18 (index - 96)
            100..=114 => {
                instructions.push(Instruction::copy((index - 96) as usize, 5));
            }

            // COPY mode 6, size from next integer
            115 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::copy(size, 6));
            }

            // COPY mode 6, size 4-18 (index - 112)
            116..=130 => {
                instructions.push(Instruction::copy((index - 112) as usize, 6));
            }

            // COPY mode 7, size from next integer
            131 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::copy(size, 7));
            }

            // COPY mode 7, size 4-18 (index - 128)
            132..=146 => {
                instructions.push(Instruction::copy((index - 128) as usize, 7));
            }

            // COPY mode 8, size from next integer
            147 => {
                let (size, new_pos) = decode_integer_usize(instructions_buffer, position)?;
                position = new_pos;
                instructions.push(Instruction::copy(size, 8));
            }

            // COPY mode 8, size 4-18 (index - 144)
            148..=162 => {
                instructions.push(Instruction::copy((index - 144) as usize, 8));
            }

            // ADD + COPY combinations (modes 0-5)
            163..=234 => {
                let (base_index, mode) = if index < 175 {
                    (163, 0)
                } else if index < 187 {
                    (175, 1)
                } else if index < 199 {
                    (187, 2)
                } else if index < 211 {
                    (199, 3)
                } else if index < 223 {
                    (211, 4)
                } else {
                    (223, 5)
                };

                let zero_based = (index - base_index) as usize;
                let add_size = (zero_based / 3) + 1;
                let copy_size = (zero_based % 3) + 4;

                instructions.push(Instruction::add(add_size));
                instructions.push(Instruction::copy(copy_size, mode));
            }

            // ADD (1-4) + COPY mode 6, size 4
            235..=238 => {
                instructions.push(Instruction::add((index - 235 + 1) as usize));
                instructions.push(Instruction::copy(4, 6));
            }

            // ADD (1-4) + COPY mode 7, size 4
            239..=242 => {
                instructions.push(Instruction::add((index - 239 + 1) as usize));
                instructions.push(Instruction::copy(4, 7));
            }

            // ADD (1-4) + COPY mode 8, size 4
            243..=246 => {
                instructions.push(Instruction::add((index - 243 + 1) as usize));
                instructions.push(Instruction::copy(4, 8));
            }

            // COPY mode (0-8), size 4 + ADD size 1
            247..=255 => {
                instructions.push(Instruction::copy(4, index - 247));
                instructions.push(Instruction::add(1));
            }
        }
    }

    Ok(instructions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_run() {
        let buffer = [0, 10]; // RUN with size 10
        let instructions = tokenize_instructions(&buffer).unwrap();
        assert_eq!(instructions.len(), 1);
        assert_eq!(instructions[0].instruction_type, InstructionType::Run);
        assert_eq!(instructions[0].size, 10);
    }

    #[test]
    fn test_tokenize_add_sized() {
        let buffer = [1, 20]; // ADD with size 20
        let instructions = tokenize_instructions(&buffer).unwrap();
        assert_eq!(instructions.len(), 1);
        assert_eq!(instructions[0].instruction_type, InstructionType::Add);
        assert_eq!(instructions[0].size, 20);
    }

    #[test]
    fn test_tokenize_add_inline() {
        let buffer = [5]; // ADD size 4 (5 - 1)
        let instructions = tokenize_instructions(&buffer).unwrap();
        assert_eq!(instructions.len(), 1);
        assert_eq!(instructions[0].instruction_type, InstructionType::Add);
        assert_eq!(instructions[0].size, 4);
    }

    #[test]
    fn test_tokenize_copy_inline() {
        let buffer = [24]; // COPY mode 0, size 8 (24 - 16)
        let instructions = tokenize_instructions(&buffer).unwrap();
        assert_eq!(instructions.len(), 1);
        assert_eq!(instructions[0].instruction_type, InstructionType::Copy);
        assert_eq!(instructions[0].size, 8);
        assert_eq!(instructions[0].mode, 0);
    }

    #[test]
    fn test_tokenize_add_copy_combo() {
        let buffer = [163]; // ADD size 1 + COPY mode 0, size 4
        let instructions = tokenize_instructions(&buffer).unwrap();
        assert_eq!(instructions.len(), 2);
        assert_eq!(instructions[0].instruction_type, InstructionType::Add);
        assert_eq!(instructions[0].size, 1);
        assert_eq!(instructions[1].instruction_type, InstructionType::Copy);
        assert_eq!(instructions[1].size, 4);
        assert_eq!(instructions[1].mode, 0);
    }
}
