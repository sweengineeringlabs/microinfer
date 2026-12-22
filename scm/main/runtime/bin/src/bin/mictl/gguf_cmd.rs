use std::collections::HashMap;
use std::path::PathBuf;
use std::process;

use anyhow::{Context, Result};
use clap::Subcommand;

use llmodel_gguf_api::{
    GgufTensorInfo, GgufValue, ParseHeaderGgufArchiveRequest, ReadTensorF32GgufArchiveRequest,
};
use llmodel_gguf_handler::GgufArchiveHandler;
use llmodel_gguf_mmap_spi::SpiGgufArchiveSvc;

#[derive(Subcommand)]
pub(super) enum GgufCommand {
    /// Show model summary: version, architecture, tensor count, dimensions, vocab size.
    Info {
        /// Path to the GGUF model file.
        path: PathBuf,
    },

    /// Dump metadata key-value pairs.
    Meta {
        /// Path to the GGUF model file.
        path: PathBuf,

        /// Filter to a specific metadata key.
        #[arg(long)]
        key: Option<String>,
    },

    /// List tensor information: name, dtype, shape, offset.
    Tensors {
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

    /// Verify tokenizer-weight contract checks (header-only).
    Verify {
        /// Path to the GGUF model file.
        path: PathBuf,
    },
}

const LAYER_SUFFIXES: &[&str] = &[
    "attn_norm.weight",
    "ffn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

struct HeaderModelSummary {
    architecture: String,
    dim: usize,
    hidden_dim: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: Option<usize>,
    vocab_size: usize,
    max_seq_len: usize,
    norm_eps: f32,
    rope_theta: f32,
    head_dim: Option<usize>,
    sliding_window: Option<usize>,
}

impl GgufCommand {
    fn meta_usize(meta: &HashMap<String, GgufValue>, key: &str) -> Option<usize> {
        match meta.get(key)? {
            GgufValue::U32(v) => Some(*v as usize),
            GgufValue::U64(v) => Some(*v as usize),
            GgufValue::I32(v) if *v >= 0 => Some(*v as usize),
            GgufValue::I64(v) if *v >= 0 => Some(*v as usize),
            _ => None,
        }
    }

    fn meta_f32(meta: &HashMap<String, GgufValue>, key: &str) -> Option<f32> {
        match meta.get(key)? {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    fn extract_summary(meta: &HashMap<String, GgufValue>) -> Result<HeaderModelSummary> {
        let arch = match meta.get("general.architecture") {
            Some(GgufValue::String(s)) => s.clone(),
            _ => anyhow::bail!("missing general.architecture metadata"),
        };
        let dim = Self::meta_usize(meta, &format!("{arch}.embedding_length"))
            .context("missing embedding_length")?;
        let hidden_dim = Self::meta_usize(meta, &format!("{arch}.feed_forward_length"))
            .unwrap_or(dim * 4);
        let n_layers = Self::meta_usize(meta, &format!("{arch}.block_count"))
            .context("missing block_count")?;
        let n_heads = Self::meta_usize(meta, &format!("{arch}.attention.head_count"))
            .context("missing attention.head_count")?;
        let n_kv_heads = Self::meta_usize(meta, &format!("{arch}.attention.head_count_kv"));
        let vocab_size = Self::meta_usize(meta, &format!("{arch}.vocab_size"))
            .or_else(|| match meta.get("tokenizer.ggml.tokens") {
                Some(GgufValue::Array(arr)) => Some(arr.len()),
                _ => None,
            })
            .unwrap_or(0);
        let max_seq_len = Self::meta_usize(meta, &format!("{arch}.context_length")).unwrap_or(2048);
        let norm_eps =
            Self::meta_f32(meta, &format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-5);
        let rope_theta = Self::meta_f32(meta, &format!("{arch}.rope.freq_base")).unwrap_or(10000.0);
        let head_dim = Self::meta_usize(meta, &format!("{arch}.attention.key_length"));
        let sliding_window = Self::meta_usize(meta, &format!("{arch}.attention.sliding_window"));

        Ok(HeaderModelSummary {
            architecture: arch,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            vocab_size,
            max_seq_len,
            norm_eps,
            rope_theta,
            head_dim,
            sliding_window,
        })
    }

    pub fn format_gguf_value(val: &GgufValue) -> String {
        match val {
            GgufValue::U8(v) => format!("{v}"),
            GgufValue::I8(v) => format!("{v}"),
            GgufValue::U16(v) => format!("{v}"),
            GgufValue::I16(v) => format!("{v}"),
            GgufValue::U32(v) => format!("{v}"),
            GgufValue::I32(v) => format!("{v}"),
            GgufValue::U64(v) => format!("{v}"),
            GgufValue::I64(v) => format!("{v}"),
            GgufValue::F32(v) => format!("{v}"),
            GgufValue::F64(v) => format!("{v}"),
            GgufValue::Bool(v) => format!("{v}"),
            GgufValue::String(v) => {
                if v.len() > 200 {
                    format!("\"{}...\" (len={})", &v[..200], v.len())
                } else {
                    format!("\"{v}\"")
                }
            }
            GgufValue::Array(arr) => format!("[array, len={}]", arr.len()),
        }
    }

    pub fn run_verify(path: &PathBuf) -> Result<()> {
        let gguf = GgufArchiveHandler::parse_header::<SpiGgufArchiveSvc>(
            ParseHeaderGgufArchiveRequest::new(path),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))
        .with_context(|| format!("Failed to parse GGUF: {}", path.display()))?;

        let config = Self::extract_summary(gguf.metadata())
            .with_context(|| "Cannot extract model config (missing architecture metadata)")?;

        let tensor_names: std::collections::HashSet<&str> = gguf
            .tensor_infos()
            .iter()
            .map(GgufTensorInfo::name)
            .collect();

        let find_tensor = |name: &str| -> Option<&GgufTensorInfo> {
            gguf.tensor_infos().iter().find(|t| t.name() == name)
        };

        let mut fails = 0u32;
        let mut warns = 0u32;
        let mut passes = 0u32;

        let embd = find_tensor("token_embd.weight");
        if embd.is_some() {
            println!("PASS  token_embd.weight exists");
            passes += 1;
        } else {
            println!("FAIL  token_embd.weight missing");
            fails += 1;
        }

        if let Some(info) = embd {
            if info.dimensions().len() == 2 && info.dimensions()[0] == config.dim {
                println!(
                    "PASS  token_embd.weight shape [{}x{}] matches dim={}",
                    info.dimensions()[0],
                    info.dimensions()[1],
                    config.dim
                );
                passes += 1;
            } else {
                println!(
                    "FAIL  token_embd.weight shape {:?} — expected dim[0]={}",
                    info.dimensions(),
                    config.dim
                );
                fails += 1;
            }
        }

        if let Some(info) = embd {
            if info.dimensions().len() == 2 {
                let embd_vocab = info.dimensions()[1];
                if embd_vocab == config.vocab_size {
                    println!(
                        "PASS  vocab_size={} matches token_embd.weight[1]",
                        config.vocab_size
                    );
                    passes += 1;
                } else {
                    println!(
                        "FAIL  vocab_size={} != token_embd.weight[1]={}",
                        config.vocab_size, embd_vocab
                    );
                    fails += 1;
                }
            }
        }

        let output = find_tensor("output.weight");
        if output.is_some() {
            println!("PASS  output.weight exists");
            passes += 1;
        } else {
            println!("WARN  output.weight missing (tied embeddings?)");
            warns += 1;
        }

        if let Some(info) = output {
            if info.dimensions().len() == 2
                && info.dimensions()[0] == config.dim
                && info.dimensions()[1] == config.vocab_size
            {
                println!(
                    "PASS  output.weight shape [{}x{}]",
                    info.dimensions()[0],
                    info.dimensions()[1]
                );
                passes += 1;
            } else {
                println!(
                    "FAIL  output.weight shape {:?} — expected [{}x{}]",
                    info.dimensions(),
                    config.dim,
                    config.vocab_size
                );
                fails += 1;
            }
        }

        let mut layer_ok = true;
        for layer in 0..config.n_layers {
            for suffix in LAYER_SUFFIXES {
                let name = format!("blk.{layer}.{suffix}");
                if !tensor_names.contains(name.as_str()) {
                    println!("FAIL  missing {name}");
                    fails += 1;
                    layer_ok = false;
                }
            }
        }
        if layer_ok {
            println!(
                "PASS  all layer tensors present for {} layers ({} suffixes each)",
                config.n_layers,
                LAYER_SUFFIXES.len()
            );
            passes += 1;
        }

        let mut dim_ok = true;
        for layer in 0..config.n_layers {
            for suffix in &["attn_q.weight", "attn_output.weight"] {
                let name = format!("blk.{layer}.{suffix}");
                if let Some(info) = find_tensor(&name) {
                    if info.dimensions().is_empty() || info.dimensions()[0] != config.dim {
                        println!(
                            "FAIL  {name} dim[0]={} != embedding_dim={}",
                            info.dimensions().first().unwrap_or(&0),
                            config.dim
                        );
                        fails += 1;
                        dim_ok = false;
                    }
                }
            }
        }
        if dim_ok {
            println!("PASS  embedding dim consistent across attention projections");
            passes += 1;
        }

        println!("\n--- Summary: {passes} PASS, {fails} FAIL, {warns} WARN ---");

        if fails > 0 {
            process::exit(1);
        }

        Ok(())
    }

    pub fn execute(command: Self) -> Result<()> {
        match &command {
            GgufCommand::Info { path } => {
                let gguf = GgufArchiveHandler::parse_header::<SpiGgufArchiveSvc>(
                    ParseHeaderGgufArchiveRequest::new(path),
                )
                .map_err(|e| anyhow::anyhow!("{e}"))
                .with_context(|| format!("Failed to parse GGUF: {}", path.display()))?;

                println!("GGUF version:  {}", gguf.version());
                println!("Tensor count:  {}", gguf.tensor_infos().len());
                println!("Data offset:   {}", gguf.data_offset());

                match Self::extract_summary(gguf.metadata()) {
                    Ok(config) => {
                        println!("Architecture:  {}", config.architecture);
                        println!("Dimensions:    {}", config.dim);
                        println!("Hidden dim:    {}", config.hidden_dim);
                        println!("Layers:        {}", config.n_layers);
                        println!("Heads:         {}", config.n_heads);
                        if let Some(kv) = config.n_kv_heads {
                            println!("KV heads:      {kv}");
                        }
                        println!("Vocab size:    {}", config.vocab_size);
                        println!("Max seq len:   {}", config.max_seq_len);
                        println!("Norm eps:      {}", config.norm_eps);
                        println!("RoPE theta:    {}", config.rope_theta);
                        if let Some(hd) = config.head_dim {
                            println!("Head dim:      {hd}");
                        }
                        if let Some(sw) = config.sliding_window {
                            println!("Sliding win:   {sw}");
                        }
                    }
                    Err(e) => {
                        eprintln!("Could not extract model config: {e}");
                    }
                }
            }

            GgufCommand::Meta { path, key } => {
                let gguf = GgufArchiveHandler::parse_header::<SpiGgufArchiveSvc>(
                    ParseHeaderGgufArchiveRequest::new(path),
                )
                .map_err(|e| anyhow::anyhow!("{e}"))
                .with_context(|| format!("Failed to parse GGUF: {}", path.display()))?;

                if let Some(filter_key) = key {
                    match gguf.metadata().get(filter_key) {
                        Some(val) => println!("{filter_key} = {}", Self::format_gguf_value(val)),
                        None => eprintln!("Key not found: {filter_key}"),
                    }
                } else {
                    let mut keys: Vec<&String> = gguf.metadata().keys().collect();
                    keys.sort();
                    for k in keys {
                        println!("{k} = {}", Self::format_gguf_value(&gguf.metadata()[k]));
                    }
                }
            }

            GgufCommand::Tensors {
                path,
                filter,
                stats,
                head,
            } => {
                let gguf = GgufArchiveHandler::parse_header::<SpiGgufArchiveSvc>(
                    ParseHeaderGgufArchiveRequest::new(path),
                )
                .map_err(|e| anyhow::anyhow!("{e}"))
                .with_context(|| format!("Failed to parse GGUF: {}", path.display()))?;

                let need_data = *stats || head.is_some();

                let filtered: Vec<_> = gguf
                    .tensor_infos()
                    .iter()
                    .filter(|t| {
                        filter
                            .as_ref()
                            .map_or(true, |pat| t.name().contains(pat.as_str()))
                    })
                    .collect();

                let mut count = 0usize;
                for info in &filtered {
                    println!(
                        "{:<60} {:?}  {:?}  offset={}",
                        info.name(),
                        info.ggml_type(),
                        info.dimensions(),
                        info.offset()
                    );

                    if need_data {
                        match GgufArchiveHandler::read_tensor_f32::<SpiGgufArchiveSvc>(
                            ReadTensorF32GgufArchiveRequest::new(path, info, gguf.data_offset()),
                        ) {
                            Ok(resp) => {
                                let values = resp.values();
                                if *stats {
                                    if let Some(s) = resp.stats() {
                                        println!(
                                            "  stats: min={:.6} max={:.6} mean={:.6} std={:.6} n={}",
                                            s.min(),
                                            s.max(),
                                            s.mean(),
                                            s.std(),
                                            s.n_elements()
                                        );
                                    }
                                }
                                if let Some(n) = head {
                                    let n = (*n).min(values.len());
                                    let slice = &values[..n];
                                    println!("  head({n}): {:?}", slice);
                                }
                            }
                            Err(e) => {
                                eprintln!("  error reading tensor data: {e}");
                            }
                        }
                    }

                    count += 1;
                }
                eprintln!("{count} tensor(s) listed");
            }

            GgufCommand::Verify { path } => {
                Self::run_verify(path)?;
            }
        }

        Ok(())
    }
}
