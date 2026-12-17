use thiserror::Error;

#[derive(Error, Debug)]
pub enum ThreadConfigError {
    #[error("Thread config error: {0}")]
    Invalid(String),
}
