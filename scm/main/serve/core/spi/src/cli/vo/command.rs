use clap::Subcommand;

use super::gguf_command::GgufCommand;
use crate::cli::infer_args::InferArgs;
use super::load_args::LoadArgs;
use super::tokenizer_args::TokenizerArgs;

#[derive(Subcommand)]
pub enum Command {
    /// Inspect GGUF model files (info, metadata, tensors, verify).
    #[command(subcommand)]
    Gguf(GgufCommand),

    /// Encode, decode, and inspect tokenizer vocabularies.
    Tokenizer(TokenizerArgs),

    /// Run text generation on a GGUF model.
    Infer(InferArgs),

    /// HTTP load test an endpoint — fires N requests at C concurrency,
    /// reports latency percentiles and status distribution.
    Load(LoadArgs),
}
