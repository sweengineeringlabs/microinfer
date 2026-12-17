//! `dump-logits-native` — diagnostic logit-dump binary entrypoint.

fn main() -> anyhow::Result<()> {
    microinfer_runtime_std::DumpLogitsCli::run()
}
