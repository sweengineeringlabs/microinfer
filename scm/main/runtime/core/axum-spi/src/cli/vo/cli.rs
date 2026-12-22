use anyhow::Result;
use clap::Parser;
use llmodel_model_api::ModelEngine;
use microinfer_generation_lib::PrefixCacheEntry;
use microinfer_prefix_cache_api::PrefixCache;
use swe_cli::{
    Cli as SweCli, VerbosityArgs, apply_logging_filter, init_env_logger, install_panic_hook,
};

use super::command::Command;
use super::gguf_command::GgufCommand;

/// mictl — developer CLI for microinfer.
#[derive(Parser)]
#[command(name = "mictl", version, about)]
pub struct Cli {
    #[command(flatten)]
    verbosity: VerbosityArgs,

    #[command(subcommand)]
    command: Command,
}

impl Cli {
    /// Parse and dispatch `mictl` with handler-injected [`ModelEngine`] factory and prefix cache.
    pub fn run_with<M, FEngine, C>(build_engine: FEngine, cache: C) -> Result<()>
    where
        M: ModelEngine + Sync,
        FEngine: FnOnce() -> M,
        C: PrefixCache<PrefixCacheEntry> + Clone,
    {
        let cli = <Self as Parser>::parse();
        cli.dispatch_with(build_engine, cache)
    }

    /// Dispatch a parsed `Cli` with handler-injected [`ModelEngine`] factory and prefix cache.
    pub fn dispatch_with<M, FEngine, C>(self, build_engine: FEngine, cache: C) -> Result<()>
    where
        M: ModelEngine + Sync,
        FEngine: FnOnce() -> M,
        C: PrefixCache<PrefixCacheEntry> + Clone,
    {
        apply_logging_filter(&self.verbosity.resolve("info"));
        init_env_logger();
        install_panic_hook();
        match self.command {
            Command::Gguf(cmd) => GgufCommand::execute(cmd),
            Command::Tokenizer(args) => args.run(),
            Command::Infer(args) => args.run_with(build_engine, cache),
            Command::Load(args) => args.run(),
        }
    }
}

impl SweCli for Cli {
    fn dispatch(self) -> Result<()> {
        anyhow::bail!("mictl infer must be launched via RuntimeHandler::run_mictl")
    }
}
