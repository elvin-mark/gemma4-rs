use std::fmt;
use std::io;

/// Unified error type for the Gemma 4 inference engine.
#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Json(String),
    Safetensors(String),
    Gguf(String),
    Config(String),
    Tokenizer(String),
    Media(String),
    Backend(String),
    Model(String),
    Server(String),
    InvalidArg(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Json(msg) => write!(f, "JSON error: {msg}"),
            Error::Safetensors(msg) => write!(f, "Safetensors error: {msg}"),
            Error::Gguf(msg) => write!(f, "GGUF error: {msg}"),
            Error::Config(msg) => write!(f, "Config error: {msg}"),
            Error::Tokenizer(msg) => write!(f, "Tokenizer error: {msg}"),
            Error::Media(msg) => write!(f, "Media error: {msg}"),
            Error::Backend(msg) => write!(f, "Backend error: {msg}"),
            Error::Model(msg) => write!(f, "Model error: {msg}"),
            Error::Server(msg) => write!(f, "Server error: {msg}"),
            Error::InvalidArg(msg) => write!(f, "Invalid argument: {msg}"),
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

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}
