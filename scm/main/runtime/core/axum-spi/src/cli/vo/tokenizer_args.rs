use std::io::{self, BufRead, Read};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use llmodel_tokenizer_api::{
    DecodeTokenizerRequest, EncodeTokenizerRequest, LookupTokenizerRequest, Tokenizer,
    TokenizerSource, TokenizerSvc, ValidateTokenizerRequest, VocabSizeTokenizerRequest,
};
use llmodel_tokenizer_handler::TokenizerHandler;

use super::tokenizer_backend::Backend;
use super::tokenizer_command::TokenizerCommand;

#[derive(Args)]
pub struct TokenizerArgs {
    #[command(flatten)]
    backend: Backend,

    #[command(subcommand)]
    command: TokenizerCommand,
}

impl TokenizerArgs {
    pub fn read_text(text: Option<&str>, file: Option<&PathBuf>) -> Result<String> {
        if let Some(t) = text {
            Ok(t.to_string())
        } else if let Some(path) = file {
            std::fs::read_to_string(path)
                .with_context(|| format!("Failed to read file: {}", path.display()))
        } else {
            eprintln!("Reading from stdin...");
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .context("Failed to read stdin")?;
            Ok(buf)
        }
    }

    pub fn read_ids(ids: &[u32], file: Option<&PathBuf>) -> Result<Vec<u32>> {
        if !ids.is_empty() {
            return Ok(ids.to_vec());
        }

        let raw = if let Some(path) = file {
            std::fs::read_to_string(path)
                .with_context(|| format!("Failed to read file: {}", path.display()))?
        } else {
            eprintln!("Reading IDs from stdin...");
            let mut buf = String::new();
            for line in io::stdin().lock().lines() {
                let line = line.context("Failed to read stdin")?;
                buf.push_str(&line);
                buf.push(' ');
            }
            buf
        };

        raw.split_whitespace()
            .map(|s| {
                s.parse::<u32>()
                    .with_context(|| format!("Invalid token ID: {s}"))
            })
            .collect()
    }

    pub fn run(self) -> Result<()> {
        self.backend.run(&self.command)
    }

    pub fn execute<S: TokenizerSvc + Tokenizer + From<TokenizerSource> + 'static>(
        command: &TokenizerCommand,
        source: TokenizerSource,
    ) -> Result<()> {
        TokenizerHandler::validate::<S, S>(source.clone(), ValidateTokenizerRequest::new())
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        match command {
            TokenizerCommand::Encode { text, file, json } => {
                let input = Self::read_text(text.as_deref(), file.as_ref())?;
                let resp =
                    TokenizerHandler::encode::<S, S>(source, EncodeTokenizerRequest::new(input))
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                let joined: Vec<String> = resp.token_ids().iter().map(u32::to_string).collect();
                if *json {
                    println!("[{}]", joined.join(", "));
                } else {
                    println!("{}", joined.join(" "));
                }
            }

            TokenizerCommand::Decode { ids, file } => {
                let token_ids = Self::read_ids(ids, file.as_ref())?;
                let resp = TokenizerHandler::decode::<S, S>(
                    source,
                    DecodeTokenizerRequest::new(token_ids),
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?;
                print!("{}", resp.text());
            }

            TokenizerCommand::Info { lookup } => {
                let vs = TokenizerHandler::vocab_size::<S, S>(
                    source.clone(),
                    VocabSizeTokenizerRequest::new(),
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?;
                println!("Vocab size: {}", vs.vocab_size());

                for token in lookup {
                    let found = TokenizerHandler::lookup::<S, S>(
                        source.clone(),
                        LookupTokenizerRequest::new(token.clone()),
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                    match found.token_id() {
                        Some(id) => println!("  {token} -> {id}"),
                        None => println!("  {token} -> (not found)"),
                    }
                }
            }
        }

        Ok(())
    }
}
