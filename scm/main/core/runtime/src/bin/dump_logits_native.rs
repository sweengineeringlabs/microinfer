//! `dump-logits-native` — diagnostic logit-dump binary entrypoint.

fn main() -> anyhow::Result<()> {
    inference_runtime::DumpLogitsCli::run()
}
