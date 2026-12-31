//! Error types for `mbsoas-core`.

use std::fmt;

/// Result alias for `mbsoas-core` operations.
pub type Result<T> = std::result::Result<T, MbsError>;

/// Errors returned by Agency MBS/CMO valuation, prepayment, and curve routines.
#[derive(Debug, Clone, PartialEq)]
pub enum MbsError {
    /// Invalid input parameter or configuration.
    InvalidInput(String),
    /// Root-finding or calibration failed to converge.
    ConvergenceFailed(String),
    /// Binary `MBSOAS01` fixture header or payload error.
    BinaryFormatError(String),
    /// Underlying I/O error message.
    IoError(String),
}

impl fmt::Display for MbsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::ConvergenceFailed(msg) => write!(f, "convergence failed: {msg}"),
            Self::BinaryFormatError(msg) => write!(f, "binary format error: {msg}"),
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for MbsError {}

impl From<std::io::Error> for MbsError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
