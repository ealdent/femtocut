use std::fmt;

/// Errors returned by `femtocut`.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Reading or writing a file failed.
    Io(std::io::Error),
    /// A text input (data or model file) could not be parsed.
    Parse {
        /// 1-based line number where parsing failed.
        line: usize,
        /// Reason the input was rejected.
        msg: String,
    },
    /// A binary state file is malformed or from an unsupported version.
    State(String),
    /// A feature vector had the wrong length.
    Dimension {
        /// Expected number of feature values.
        expected: usize,
        /// Actual number of feature values.
        got: usize,
    },
    /// A feature value was NaN or infinite, or so large that its square
    /// overflows.
    NonFinite,
    /// A training parameter is out of range.
    InvalidParam(String),
    /// Memory for this many dense rows could not be allocated.
    TooLarge {
        /// Number of rows requested.
        rows: usize,
        /// Number of features per row.
        features: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Parse { line, msg } => write!(f, "parse error on line {line}: {msg}"),
            Error::State(msg) => write!(f, "invalid state file: {msg}"),
            Error::Dimension { expected, got } => {
                write!(f, "feature vector has {got} values, expected {expected}")
            }
            Error::NonFinite => write!(f, "feature values must be finite"),
            Error::InvalidParam(msg) => write!(f, "invalid parameter: {msg}"),
            Error::TooLarge { rows, features } => {
                let mut size = *rows as f64 * *features as f64 * 8.0;
                let mut unit = "bytes";
                for larger in ["KiB", "MiB", "GiB", "TiB", "PiB", "EiB"] {
                    if size < 1024.0 {
                        break;
                    }
                    size /= 1024.0;
                    unit = larger;
                }
                write!(f, "cannot allocate dense storage for {rows} x {features} values ({size:.1} {unit})")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// Convenience alias for `std::result::Result<T, Error>`.
pub type Result<T> = std::result::Result<T, Error>;
