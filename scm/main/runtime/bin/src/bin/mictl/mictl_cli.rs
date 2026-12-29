use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use llmodel_model_api::{
    ModelEngineBuilder, ModelEngineSvc, RegisterWorkloadModelEngineRequest,
};
use llmodel_model_llmtensor_spi::SpiModelEngineSvc;
use llmodel_model_handler::ModelEngineHandler;
use llmtensor_quantization_api::{QuantKernelBuilder, QuantKernelSvc};
use llmtensor_quantization_math2lm_spi::SpiQuantKernelSvc;
use microinfer_prefix_cache_spi::SpiPrefixCache;
use swe_cli::{VerbosityArgs, apply_logging_filter, init_env_logger, install_panic_hook};
use synchronous_workload_pattern::executor::WorkloadExecutor;
use synchronous_workload_pattern::{WorkloadExecutorBuilder, WorkloadExecutorSvc};
use synchronous_workload_std::StdWorkloadExecutorSvc;

use super::gguf_cmd::GgufCommand;
use super::infer_cmd::InferArgs;
use super::load_cmd::LoadArgs;
use super::tokenizer_backend::Backend;
use super::tokenizer_command::TokenizerCommand;

#[derive(Parser)]
#[command(name = "mictl", version, about)]
struct Cli {
    #[command(flatten)]
    verbosity: VerbosityArgs,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show GGUF model summary: version, architecture, tensor count, dimensions, vocab size.
    GgufInfo {
        /// Path to the GGUF model file.
        path: PathBuf,
    },
    /// Dump GGUF metadata key-value pairs.
    GgufMeta {
        /// Path to the GGUF model file.
        path: PathBuf,
        /// Filter to a specific metadata key.
        #[arg(long)]
        key: Option<String>,
    },
    /// List GGUF tensor information: name, dtype, shape, offset.
    GgufTensors {
        /// Path to the GGUF model file.
        path: PathBuf,
        /// Filter tensors whose name contains this pattern.
        #[arg(long)]
        filter: Option<String>,
        /// Compute and display min/max/mean/std for each tensor.
        #[arg(long)]
        stats: bool,
        /// Print first N dequantized f32 values per tensor.
        #[arg(long)]
        head: Option<usize>,
    },
    /// Verify GGUF tokenizer-weight contract checks (header-only).
    GgufVerify {
        /// Path to the GGUF model file.
        path: PathBuf,
    },
    /// Encode text into token IDs.
    TokenizeEncode {
        #[command(flatten)]
        backend: Backend,
        /// Text to encode (reads from stdin if omitted and --file not given).
        text: Option<String>,
        /// Read input text from a file.
        #[arg(long, value_name = "PATH")]
        file: Option<PathBuf>,
        /// Output token IDs as a JSON array instead of space-separated.
        #[arg(long)]
        json: bool,
    },
    /// Decode token IDs back into text.
    TokenizeDecode {
        #[command(flatten)]
        backend: Backend,
        /// Token IDs to decode (reads from stdin if omitted and --file not given).
        ids: Vec<u32>,
        /// Read token IDs from a file (one per line or space-separated).
        #[arg(long, value_name = "PATH")]
        file: Option<PathBuf>,
    },
    /// Display tokenizer info (vocab size, token lookups).
    TokenizeInfo {
        #[command(flatten)]
        backend: Backend,
        /// Look up specific tokens and print their IDs.
        #[arg(long, value_name = "TOKEN")]
        lookup: Vec<String>,
    },
    /// Run text generation on a GGUF or SafeTensors model.
    Infer(InferArgs),
    /// HTTP load test an endpoint — fires N requests at C concurrency.
    Load(LoadArgs),
}

/// Entry-point dispatcher for the `mictl` developer CLI binary.
pub struct MictlCli;

impl MictlCli {
    fn assemble_executor() -> impl WorkloadExecutor {
        StdWorkloadExecutorSvc::builder(
            StdWorkloadExecutorSvc::default(),
            StdWorkloadExecutorSvc::default(),
            StdWorkloadExecutorSvc::default(),
            StdWorkloadExecutorSvc::default(),
        )
        .build()
    }

    /// Run the `mictl` developer CLI.
    pub fn run() -> Result<()> {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .try_init();
        let cli = <Cli as Parser>::parse();
        apply_logging_filter(&cli.verbosity.resolve("info"));
        init_env_logger();
        install_panic_hook();

        let cache = SpiPrefixCache::from(1);
        match cli.command {
            Command::GgufInfo { path } => GgufCommand::execute(GgufCommand::Info { path }),
            Command::GgufMeta { path, key } => GgufCommand::execute(GgufCommand::Meta { path, key }),
            Command::GgufTensors {
                path,
                filter,
                stats,
                head,
            } => GgufCommand::execute(GgufCommand::Tensors {
                path,
                filter,
                stats,
                head,
            }),
            Command::GgufVerify { path } => GgufCommand::execute(GgufCommand::Verify { path }),
            Command::TokenizeEncode {
                backend,
                text,
                file,
                json,
            } => backend.run(&TokenizerCommand::Encode { text, file, json }),
            Command::TokenizeDecode { backend, ids, file } => {
                backend.run(&TokenizerCommand::Decode { ids, file })
            }
            Command::TokenizeInfo { backend, lookup } => {
                backend.run(&TokenizerCommand::Info { lookup })
            }
            Command::Infer(args) => args.run_with(
                || {
                    let exec = microinfer_runtime_spi::SpiWorkloadExecutor::from(
                        std::sync::Arc::new(Self::assemble_executor()),
                    );
                    let kernel = SpiQuantKernelSvc::builder(exec.clone()).build();
                    let engine = SpiModelEngineSvc::builder(kernel).build();
                    let _ = ModelEngineHandler::register_workload(
                        &engine,
                        RegisterWorkloadModelEngineRequest::new(exec),
                    );
                    engine
                },
                cache,
            ),
            Command::Load(args) => args.run(),
        }
    }
}
