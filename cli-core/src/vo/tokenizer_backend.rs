use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Args;
use llmmodel_tokenizer::{BpeTokenizer, ByteTokenizer, GgufTokenizer, HFTokenizer, Tokenizer};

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
    pub fn load(&self) -> Result<Box<dyn Tokenizer>> {
        if let Some(path) = &self.gguf {
            eprintln!("Loading GGUF tokenizer from {}", path.display());
            let gguf_file = llmmodel_gguf::GGUFFile::parse_header(path)
                .with_context(|| format!("Failed to parse GGUF file: {}", path.display()))?;
            let tok = GgufTokenizer::from_gguf(&gguf_file)
                .with_context(|| "Failed to build GGUF tokenizer")?;
            Ok(Box::new(tok))
        } else if let Some(path) = &self.hf {
            eprintln!("Loading HuggingFace tokenizer from {}", path.display());
            let tok = HFTokenizer::from_file(path)
                .with_context(|| format!("Failed to load HF tokenizer: {}", path.display()))?;
            Ok(Box::new(tok))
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
            Ok(Box::new(tok))
        } else if self.byte {
            eprintln!("Using byte-level tokenizer");
            Ok(Box::new(ByteTokenizer))
        } else {
            bail!("No tokenizer backend specified");
        }
    }
}
