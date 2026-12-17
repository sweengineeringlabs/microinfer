//! `infer` — inference HTTP daemon binary entrypoint.

fn main() -> anyhow::Result<()> {
    <inference_runtime::InferCli as swe_cli::Cli>::run()
}
