use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Args;
use llmodel_llmodel_lib::tokenizer::{BpeTokenizer, ByteTokenizer, GgufTokenizer, HFTokenizer};

use super::tokenizer_args::TokenizerArgs;
use super::tokenizer_command::TokenizerCommand;

/// Tokenizer backend selection (exactly one required).
#[derive(Args)]
#[group(required = true, multiple = false)]
pub struct Backend {
    /// Load tokenizer from a GGUF model file.
    #[arg(long, value_name = "PATH")]
    gguf: Option<PathBuf>,

    /// Load tokenizer from a HuggingFace tokenizer.json file.
    #[arg(long, value_name = "PATH")]
    hf: Option<PathBuf>,

    /// Load GPT-2 BPE tokenizer from vocab.json and merges.txt files.
    #[arg(long, value_names = ["VOCAB", "MERGES"], num_args = 2)]
    bpe: Option<Vec<PathBuf>>,

    /// Use the trivial byte-level tokenizer (maps each byte to its value).
    #[arg(long)]
    byte: bool,
}

impl Backend {
    pub fn run(&self, command: &TokenizerCommand) -> Result<()> {
        if let Some(path) = &self.gguf {
            eprintln!("Loading GGUF tokenizer from {}", path.display());
            let gguf_file = llmodel_llmodel_lib::gguf::GGUFFile::parse_header(path)
                .with_context(|| format!("Failed to parse GGUF file: {}", path.display()))?;
            let tok = GgufTokenizer::from_gguf(&gguf_file)
                .with_context(|| "Failed to build GGUF tokenizer")?;
            TokenizerArgs::execute(command, &tok)
        } else if let Some(path) = &self.hf {
            eprintln!("Loading HuggingFace tokenizer from {}", path.display());
            let tok = HFTokenizer::from_file(path)
                .with_context(|| format!("Failed to load HF tokenizer: {}", path.display()))?;
            TokenizerArgs::execute(command, &tok)
        } else if let Some(paths) = &self.bpe {
            let vocab = &paths[0];
            let merges = &paths[1];
            eprintln!(
                "Loading BPE tokenizer from {} and {}",
                vocab.display(),
                merges.display()
            );
            let tok = BpeTokenizer::from_files(vocab, merges)
                .with_context(|| "Failed to load BPE tokenizer")?;
            TokenizerArgs::execute(command, &tok)
        } else if self.byte {
            eprintln!("Using byte-level tokenizer");
            TokenizerArgs::execute(command, &ByteTokenizer)
        } else {
            bail!("No tokenizer backend specified");
        }
    }
}


