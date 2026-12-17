use thiserror::Error;

#[derive(Error, Debug)]
pub enum ThrottleError {
    #[error("Throttle error: {0}")]
    Exhausted(String),
}
