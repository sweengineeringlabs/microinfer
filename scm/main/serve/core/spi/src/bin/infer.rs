//! `infer` — inference HTTP daemon binary entrypoint.

fn main() -> anyhow::Result<()> {
    <microinfer_runtime_std::InferCli as swe_cli::Cli>::run()
}
