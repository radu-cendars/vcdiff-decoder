//! Error types for VCDIFF decoder

#[cfg(not(feature = "std"))]
use core::fmt;

#[cfg(feature = "std")]
use thiserror::Error;

/// Result type for VCDIFF operations
pub type Result<T> = core::result::Result<T, VcdiffError>;

/// Errors that can occur during VCDIFF decoding
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "std", derive(Error))]
pub enum VcdiffError {
    /// Invalid delta format - the data does not conform to RFC 3284
    #[cfg_attr(feature = "std", error("Invalid delta: {0}"))]
    InvalidDelta(&'static str),

    /// Feature not implemented
    #[cfg_attr(feature = "std", error("Not implemented: {0}"))]
    NotImplemented(&'static str),

    /// Buffer overflow during integer conversion
    #[cfg_attr(feature = "std", error("Buffer overflow during integer conversion"))]
    IntegerOverflow,

    /// Unexpected end of input
    #[cfg_attr(feature = "std", error("Unexpected end of input"))]
    UnexpectedEof,

    /// Invalid instruction index
    #[cfg_attr(feature = "std", error("Invalid instruction index: {0}"))]
    InvalidInstruction(u8),

    /// Address out of bounds
    #[cfg_attr(feature = "std", error("Address out of bounds"))]
    AddressOutOfBounds,

    /// Invalid window indicator
    #[cfg_attr(feature = "std", error("Invalid window indicator"))]
    InvalidWindowIndicator,
}

#[cfg(not(feature = "std"))]
impl fmt::Display for VcdiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VcdiffError::InvalidDelta(msg) => write!(f, "Invalid delta: {}", msg),
            VcdiffError::NotImplemented(msg) => write!(f, "Not implemented: {}", msg),
            VcdiffError::IntegerOverflow => write!(f, "Buffer overflow during integer conversion"),
            VcdiffError::UnexpectedEof => write!(f, "Unexpected end of input"),
            VcdiffError::InvalidInstruction(idx) => write!(f, "Invalid instruction index: {}", idx),
            VcdiffError::AddressOutOfBounds => write!(f, "Address out of bounds"),
            VcdiffError::InvalidWindowIndicator => write!(f, "Invalid window indicator"),
        }
    }
}
