use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Args;
use gguf_api::ParseHeaderGgufArchiveRequest;
use gguf_handler::GgufArchiveHandler;
use gguf_mmap_spi::SpiGgufArchiveSvc;
use llmodel_tokenizer_api::TokenizerSource;
use llmodel_tokenizer_bpe_spi::SpiTokenizerSvc as BpeTokenizerSvc;
use llmodel_tokenizer_hf_spi::SpiTokenizerSvc as HfTokenizerSvc;
use llmodel_tokenizer_std::StdTokenizerSvc;

use super::tokenizer_cmd::TokenizerArgs;
use super::tokenizer_command::TokenizerCommand;

/// Tokenizer backend selection (exactly one required).
#[derive(Args)]
#[group(required = true, multiple = false)]
pub(super) struct Backend {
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
            let gguf = GgufArchiveHandler::parse_header::<SpiGgufArchiveSvc>(
                ParseHeaderGgufArchiveRequest::new(path),
            )
            .map_err(|e| anyhow::anyhow!("{e}"))
            .with_context(|| format!("Failed to parse GGUF file: {}", path.display()))?;
            let tm = gguf
                .tokenizer_metadata()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let src = TokenizerSource::GgufMetadata {
                tokens: tm.tokens().to_vec(),
                scores: tm.scores().to_vec(),
                token_types: tm.token_types().to_vec(),
                merges: tm.merges().to_vec(),
                add_space_prefix: tm.add_space_prefix(),
                is_gpt2_meta: tm.is_gpt2(),
            };
            TokenizerArgs::execute::<StdTokenizerSvc>(command, src)
        } else if let Some(path) = &self.hf {
            eprintln!("Loading HuggingFace tokenizer from {}", path.display());
            let src = TokenizerSource::HuggingFaceFile { path: path.clone() };
            TokenizerArgs::execute::<HfTokenizerSvc>(command, src)
        } else if let Some(paths) = &self.bpe {
            let vocab = &paths[0];
            let merges = &paths[1];
            eprintln!(
                "Loading BPE tokenizer from {} and {}",
                vocab.display(),
                merges.display()
            );
            let src = TokenizerSource::BpeFiles {
                vocab_path: vocab.clone(),
                merges_path: merges.clone(),
            };
            TokenizerArgs::execute::<BpeTokenizerSvc>(command, src)
        } else if self.byte {
            eprintln!("Using byte-level tokenizer");
            TokenizerArgs::execute::<StdTokenizerSvc>(command, TokenizerSource::Byte)
        } else {
            bail!("No tokenizer backend specified");
        }
    }
}
