use anyhow::Result;
use clap::Parser;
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
    /// Parse and dispatch `mictl` with handler-injected SafeTensors loader and prefix cache.
    pub fn run_with<Ten, FLoad, C>(seed: Ten, load_tensors: FLoad, cache: C) -> Result<()>
    where
        Ten: llmtensor_tensor_api::tensor_ops::TensorOps + 'static,
        FLoad: FnOnce(&std::path::Path) -> Result<std::collections::HashMap<String, Ten>>,
        C: microinfer_prefix_cache_api::PrefixCache<microinfer_generation_lib::PrefixCacheEntry<Ten>> + Clone,
    {
        let cli = <Self as Parser>::parse();
        cli.dispatch_with(seed, load_tensors, cache)
    }

    /// Dispatch a parsed `Cli` with handler-injected SafeTensors loader and prefix cache.
    pub fn dispatch_with<Ten, FLoad, C>(self, seed: Ten, load_tensors: FLoad, cache: C) -> Result<()>
    where
        Ten: llmtensor_tensor_api::tensor_ops::TensorOps + 'static,
        FLoad: FnOnce(&std::path::Path) -> Result<std::collections::HashMap<String, Ten>>,
        C: microinfer_prefix_cache_api::PrefixCache<microinfer_generation_lib::PrefixCacheEntry<Ten>> + Clone,
    {
        apply_logging_filter(&self.verbosity.resolve("info"));
        init_env_logger();
        install_panic_hook();
        let hw = llmmodel_spi::kernel::hardware_spec();
        log::info!(
            "hardware spec: phys={} l1d={}B l2={}B line={}B simd={:?} thp={} bw_saturated_threads={} spin_iters={} barrier={}ns",
            hw.physical_cores(),
            hw.l1d_bytes(),
            hw.l2_bytes(),
            hw.cache_line_bytes(),
            hw.simd_tier_code(),
            hw.huge_pages_supported(),
            hw.bw_saturated_threads(),
            hw.spin_iters(),
            hw.barrier_cost_ns(),
        );
        match self.command {
            Command::Gguf(cmd) => GgufCommand::execute(cmd),
            Command::Tokenizer(args) => args.run(),
            Command::Infer(args) => args.run_with(seed, load_tensors, cache),
            Command::Load(args) => args.run(),
        }
    }
}

impl SweCli for Cli {
    fn dispatch(self) -> Result<()> {
        anyhow::bail!("mictl infer must be launched via RuntimeHandler::run_mictl")
    }
}


