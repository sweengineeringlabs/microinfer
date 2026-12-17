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

impl SweCli for Cli {
    fn dispatch(self) -> Result<()> {
        apply_logging_filter(&self.verbosity.resolve("info"));
        init_env_logger();
        install_panic_hook();
        let hw = llmmodel_kernel::hardware_profile();
        log::info!(
            "hardware profile: phys={} logical={} numa={} l1d={}B l2={}B l3={}B line={}B simd={} thp={} bw_saturated_threads={} spin_iters={} barrier={}ns",
            hw.physical_cores(),
            hw.logical_cores(),
            hw.numa_nodes(),
            hw.l1d_bytes(),
            hw.l2_bytes(),
            hw.l3_bytes(),
            hw.cache_line_bytes(),
            hw.simd_tier().tier(),
            hw.huge_pages_supported(),
            hw.bw_saturated_threads(),
            hw.spin_iters(),
            hw.barrier_cost_ns(),
        );
        match self.command {
            Command::Gguf(cmd) => GgufCommand::execute(cmd),
            Command::Tokenizer(args) => args.run(),
            Command::Infer(args) => args.run(),
            Command::Load(args) => args.run(),
        }
    }
}


