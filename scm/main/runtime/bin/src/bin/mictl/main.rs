//! Developer CLI entry point (`mictl`).

mod gguf_cmd;
mod infer_cmd;
mod load_cmd;
mod mictl_cli;
mod tokenizer_backend;
mod tokenizer_cmd;
mod tokenizer_command;

fn main() -> anyhow::Result<()> {
    mictl_cli::MictlCli::run()
}
