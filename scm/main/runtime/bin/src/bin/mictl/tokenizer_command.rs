use std::path::PathBuf;

use clap::Subcommand;

#[derive(Subcommand)]
pub(super) enum TokenizerCommand {
    /// Encode text into token IDs.
    Encode {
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
    Decode {
        /// Token IDs to decode (reads from stdin if omitted and --file not given).
        ids: Vec<u32>,

        /// Read token IDs from a file (one per line or space-separated).
        #[arg(long, value_name = "PATH")]
        file: Option<PathBuf>,
    },

    /// Display tokenizer info (vocab size, token lookups).
    Info {
        /// Look up specific tokens and print their IDs.
        #[arg(long, value_name = "TOKEN")]
        lookup: Vec<String>,
    },
}


