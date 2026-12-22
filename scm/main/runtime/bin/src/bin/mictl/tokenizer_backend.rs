use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Args;
use llmodel_gguf_api::{GgufValue, ParseHeaderGgufArchiveRequest, ParseHeaderGgufArchiveResponse};
use llmodel_gguf_handler::GgufArchiveHandler;
use llmodel_gguf_mmap_spi::SpiGgufArchiveSvc;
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
    fn gguf_to_source(gguf: &ParseHeaderGgufArchiveResponse) -> Result<TokenizerSource> {
        let tokens = match gguf.metadata().get("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(arr)) => arr
                .iter()
                .enumerate()
                .map(|(i, v)| match v {
                    GgufValue::String(s) => s.clone(),
                    _ => format!("<unk_{i}>"),
                })
                .collect(),
            _ => bail!("GGUF missing tokenizer.ggml.tokens array"),
        };
        let scores = match gguf.metadata().get("tokenizer.ggml.scores") {
            Some(GgufValue::Array(arr)) => arr
                .iter()
                .map(|v| match v {
                    GgufValue::F32(f) => *f,
                    _ => f32::NEG_INFINITY,
                })
                .collect(),
            _ => Vec::new(),
        };
        let token_types = match gguf.metadata().get("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(arr)) => arr
                .iter()
                .map(|v| match v {
                    GgufValue::I32(x) => *x,
                    GgufValue::U32(x) => *x as i32,
                    _ => 0,
                })
                .collect(),
            _ => Vec::new(),
        };
        let merges = match gguf.metadata().get("tokenizer.ggml.merges") {
            Some(GgufValue::Array(arr)) => arr
                .iter()
                .filter_map(|v| match v {
                    GgufValue::String(s) => Some(s.clone()),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        let add_space_prefix = match gguf.metadata().get("tokenizer.ggml.add_space_prefix") {
            Some(GgufValue::Bool(b)) => *b,
            _ => true,
        };
        let is_gpt2_meta = match gguf.metadata().get("tokenizer.ggml.model") {
            Some(GgufValue::String(s)) => s == "gpt2",
            _ => false,
        };
        Ok(TokenizerSource::GgufMetadata {
            tokens,
            scores,
            token_types,
            merges,
            add_space_prefix,
            is_gpt2_meta,
        })
    }

    pub fn run(&self, command: &TokenizerCommand) -> Result<()> {
        if let Some(path) = &self.gguf {
            eprintln!("Loading GGUF tokenizer from {}", path.display());
            let gguf = GgufArchiveHandler::parse_header::<SpiGgufArchiveSvc>(
                ParseHeaderGgufArchiveRequest::new(path),
            )
            .map_err(|e| anyhow::anyhow!("{e}"))
            .with_context(|| format!("Failed to parse GGUF file: {}", path.display()))?;
            let src = Self::gguf_to_source(&gguf)?;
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
