use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::Args;

use llmodel_model_api::{
    DecodeModelEngineRequest, EncodeModelEngineRequest, LoadModelModelEngineRequest, ModelEngine,
    ModelSource, ModelSummary, OptProfile,
};
use microinfer_generation_api::{CompletionParams, PrefixCacheEntry};
use microinfer_generation_spi::Generator;
use microinfer_prefix_cache_api::PrefixCache;

#[derive(Args)]
pub(super) struct InferModelInputArgs {
    /// Path to a GGUF model file.
    #[arg(conflicts_with = "safetensors")]
    pub(super) gguf_path: Option<PathBuf>,

    /// HuggingFace model ID to load via SafeTensors (e.g. openai-community/gpt2).
    #[arg(long)]
    pub(super) safetensors: Option<String>,

    /// Prompt text. Reads from stdin if omitted.
    #[arg(long, conflicts_with = "batch_file")]
    pub(super) prompt: Option<String>,

    /// File with one prompt per line.
    #[arg(long)]
    pub(super) batch_file: Option<PathBuf>,

    /// Image file(s) for multimodal vision inference (can be repeated).
    #[arg(long = "image")]
    pub(super) images: Vec<PathBuf>,

    /// Video frame image file(s) or directory of frame images (can be repeated).
    #[arg(long = "video")]
    pub(super) video: Vec<PathBuf>,
}

#[derive(Args)]
pub(super) struct InferSamplingArgs {
    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 256)]
    pub(super) max_tokens: usize,

    /// Sampling temperature (0.0 = greedy).
    #[arg(long, default_value_t = 0.8, allow_negative_numbers = true)]
    pub(super) temperature: f32,

    /// Top-k sampling.
    #[arg(long)]
    pub(super) top_k: Option<usize>,

    /// Nucleus (top-p) sampling.
    #[arg(long)]
    pub(super) top_p: Option<f32>,

    /// Repetition penalty.
    #[arg(long)]
    pub(super) repetition_penalty: Option<f32>,
}

#[derive(Args)]
pub(super) struct InferRuntimeArgs {
    /// Print tokens as they are generated.
    #[arg(long)]
    pub(super) stream: bool,

    /// Start an interactive multi-turn chat session (implies --chat --stream).
    #[arg(long, conflicts_with_all = ["prompt", "batch_file"])]
    pub(super) interactive: bool,

    /// Wrap the prompt in a chat template extracted from model metadata.
    #[arg(long)]
    pub(super) chat: bool,

    /// Generation timeout in seconds. Stops generation if exceeded.
    #[arg(long, allow_negative_numbers = true)]
    pub(super) timeout: Option<f64>,

    /// KV cache context length. Auto-sized from prompt + max_tokens if omitted.
    #[arg(long)]
    pub(super) context_len: Option<usize>,

    /// Optimization profile: optimized (default), baseline (all opts off), aggressive (lower thresholds).
    #[arg(long, default_value = "optimized")]
    pub(super) opt_profile: String,
}

#[derive(Args)]
pub(super) struct InferArgs {
    #[command(flatten)]
    input: InferModelInputArgs,

    #[command(flatten)]
    sampling: InferSamplingArgs,

    #[command(flatten)]
    runtime: InferRuntimeArgs,
}

impl InferArgs {
    pub fn read_prompt(args: &InferArgs) -> Result<String> {
        if let Some(ref text) = args.input.prompt {
            Ok(text.clone())
        } else {
            eprintln!("Reading prompt from stdin...");
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .context("Failed to read stdin")?;
            if buf.trim().is_empty() {
                bail!("No prompt provided (use --prompt or pipe text to stdin)");
            }
            Ok(buf)
        }
    }

    pub fn validate_args(args: &InferArgs) -> Result<Option<String>> {
        if args.input.gguf_path.is_none() && args.input.safetensors.is_none() {
            bail!("Provide a GGUF model path or --safetensors <MODEL_ID>");
        }
        if args.sampling.temperature < 0.0 {
            bail!("--temperature must be >= 0.0, got {}", args.sampling.temperature);
        }
        if let Some(k) = args.sampling.top_k {
            if k == 0 {
                bail!("--top-k must be > 0");
            }
        }
        if let Some(p) = args.sampling.top_p {
            if p <= 0.0 || p > 1.0 {
                bail!("--top-p must be in (0.0, 1.0], got {}", p);
            }
        }
        if let Some(rp) = args.sampling.repetition_penalty {
            if rp <= 0.0 {
                bail!("--repetition-penalty must be > 0.0, got {}", rp);
            }
        }
        if let Some(secs) = args.runtime.timeout {
            if secs <= 0.0 {
                bail!("--timeout must be > 0.0, got {}", secs);
            }
        }
        if let Some(cl) = args.runtime.context_len {
            if cl == 0 {
                bail!("--context-len must be > 0");
            }
        }
        if args.runtime.stream && args.input.batch_file.is_some() {
            bail!("--stream is not supported with --batch-file");
        }

        let batch_contents = if let Some(ref batch_path) = args.input.batch_file {
            let contents = fs::read_to_string(batch_path)
                .with_context(|| format!("Failed to read batch file: {}", batch_path.display()))?;
            if contents.lines().all(|l| l.trim().is_empty()) {
                bail!("Batch file is empty: {}", batch_path.display());
            }
            Some(contents)
        } else {
            None
        };

        Ok(batch_contents)
    }

    pub fn parse_opt_profile(s: &str) -> Result<OptProfile> {
        match s {
            "optimized" => Ok(OptProfile::Optimized),
            "baseline" => Ok(OptProfile::Baseline),
            "aggressive" => Ok(OptProfile::Optimized),
            other => bail!(
                "Unknown --opt-profile '{}' (expected: optimized, baseline, aggressive)",
                other
            ),
        }
    }

    pub fn run_generation<M: ModelEngine + Sync, C: PrefixCache<PrefixCacheEntry> + Clone>(
        engine: &M,
        summary: &ModelSummary,
        args: &InferArgs,
        batch_contents: Option<String>,
        profile: OptProfile,
        cache: C,
    ) -> Result<()> {
        let use_chat = args.runtime.chat || args.runtime.interactive;
        let chat_template = summary.chat_template().map(str::to_string);
        if args.runtime.interactive && chat_template.is_none() {
            eprintln!(
                "  [warn] no chat template found in model; interactive mode may produce poor results"
            );
        }

        let (prompts, is_batch) = if args.runtime.interactive {
            (vec![], false)
        } else if let Some(ref contents) = batch_contents {
            let ps: Vec<String> = contents
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(String::from)
                .collect();
            (ps, true)
        } else {
            let prompt = InferArgs::read_prompt(args)?;
            (vec![prompt], false)
        };

        let model_max = summary.max_seq_len();
        let effective_ctx = if args.runtime.interactive {
            match args.runtime.context_len {
                Some(cl) => cl.min(model_max),
                None => model_max.min(8192),
            }
        } else {
            match args.runtime.context_len {
                Some(cl) => cl.min(model_max),
                None => {
                    let max_prompt_tokens = prompts
                        .iter()
                        .map(|p| {
                            engine
                                .encode(EncodeModelEngineRequest::new(p))
                                .map(|r| r.token_ids().len())
                                .unwrap_or(0)
                        })
                        .max()
                        .unwrap_or(0);
                    let margin = if use_chat { 128 } else { 64 };
                    (max_prompt_tokens + args.sampling.max_tokens + margin).min(model_max)
                }
            }
        };

        let cache_bytes =
            2 * summary.n_layers() * summary.n_kv_heads() * effective_ctx * summary.head_dim() * 4;
        let cache_mb = cache_bytes as f64 / (1024.0 * 1024.0);
        eprintln!(
            "  KV cache: {:.1} MB ({}layers x {}heads x {}seq x {}dim x f32 x 2)",
            cache_mb,
            summary.n_layers(),
            summary.n_kv_heads(),
            effective_ctx,
            summary.head_dim()
        );

        let _ = profile;
        let generator = Generator::from_config(
            engine,
            summary.vocab_size(),
            summary.max_seq_len(),
            0.0,
            summary.eos_token_id(),
            summary.bos_token_id(),
            if use_chat { chat_template } else { None },
            Some(effective_ctx),
            Some(cache),
        );
        let deadline = args.runtime.timeout.map(|secs| {
            eprintln!("  Timeout: {:.1}s", secs);
            Instant::now() + Duration::from_secs_f64(secs)
        });
        let params = CompletionParams::from_parts(
            args.sampling.temperature,
            args.sampling.max_tokens,
            args.sampling.top_k,
            args.sampling.top_p,
            args.sampling.repetition_penalty,
            deadline,
            None,
            None,
        );

        if args.runtime.interactive {
            return InferArgs::run_interactive(&generator, engine, &params);
        }

        let g = generator.configured(&params);

        if is_batch {
            let prompt_refs: Vec<&str> = prompts.iter().map(|s| s.as_str()).collect();
            eprintln!("  Batch: {} prompts", prompt_refs.len());
            eprintln!("---");

            let gen_start = Instant::now();
            let mut results = Vec::with_capacity(prompt_refs.len());
            for p in &prompt_refs {
                results.push(g.generate(p, params.max_tokens())?);
            }
            let elapsed = gen_start.elapsed();

            for (i, output) in results.iter().enumerate() {
                println!("[{}] {}", i, output);
            }
            eprintln!("---");
            eprintln!(
                "  {} prompts in {:.2}s ({:.1} prompts/sec)",
                results.len(),
                elapsed.as_secs_f64(),
                results.len() as f64 / elapsed.as_secs_f64().max(1e-9)
            );
        } else {
            let prompt = &prompts[0];
            eprintln!("---");

            let gen_start = Instant::now();

            if !args.input.images.is_empty() || !args.input.video.is_empty() {
                let mut media_bytes: Vec<Vec<u8>> = Vec::new();
                for p in &args.input.images {
                    media_bytes.push(
                        std::fs::read(p)
                            .with_context(|| format!("Failed to read image: {}", p.display()))?,
                    );
                }
                for p in &args.input.video {
                    if p.is_dir() {
                        let mut entries: Vec<PathBuf> = std::fs::read_dir(p)
                            .with_context(|| format!("Failed to read video dir: {}", p.display()))?
                            .filter_map(|e| e.ok().map(|e| e.path()))
                            .filter(|path| path.is_file())
                            .collect();
                        entries.sort();
                        for f in entries {
                            media_bytes.push(
                                std::fs::read(&f).with_context(|| {
                                    format!("Failed to read frame: {}", f.display())
                                })?,
                            );
                        }
                    } else {
                        media_bytes.push(
                            std::fs::read(p).with_context(|| {
                                format!("Failed to read video frame: {}", p.display())
                            })?,
                        );
                    }
                }
                let resp = g.generate_turn_multimodal_stream(
                    &[("user", prompt.as_str())],
                    &media_bytes,
                    params.max_tokens(),
                    |_| true,
                )?;
                println!("{resp}");
            } else if args.runtime.stream {
                let mut token_count: usize = 0;
                let (tx, rx) = std::sync::mpsc::channel();
                let _output = std::thread::scope(|s| {
                    let handle = s.spawn(|| {
                        g.generate_stream(prompt, params.max_tokens(), |tok| tx.send(tok).is_ok())
                    });
                    while let Ok(token_id) = rx.recv() {
                        token_count += 1;
                        match engine.decode(DecodeModelEngineRequest::new(&[token_id])) {
                            Ok(piece) => print!("{}", piece.text()),
                            Err(e) => {
                                eprintln!("[warn] failed to decode token {}: {}", token_id, e)
                            }
                        }
                    }
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("stream worker panicked"))?
                        .map_err(anyhow::Error::from)
                })?;
                println!();
                let elapsed = gen_start.elapsed();
                let tps = if elapsed.as_secs_f64() > 0.0 {
                    token_count as f64 / elapsed.as_secs_f64()
                } else {
                    0.0
                };
                eprintln!("---");
                eprintln!(
                    "  {} tokens in {:.2}s ({:.1} tokens/sec)",
                    token_count,
                    elapsed.as_secs_f64(),
                    tps
                );
            } else {
                let output = g.generate(prompt, params.max_tokens())?;
                let elapsed = gen_start.elapsed();
                println!("{output}");
                eprintln!("---");
                eprintln!("  Generated in {:.2}s", elapsed.as_secs_f64());
            }
        }

        Ok(())
    }

    pub fn run_interactive<M: ModelEngine + Sync, C: PrefixCache<PrefixCacheEntry> + Clone>(
        generator: &Generator<'_, M, C>,
        engine: &M,
        params: &CompletionParams,
    ) -> Result<()> {
        eprintln!(
            "Interactive chat mode. Type 'quit' or 'exit' to leave, '/clear' to reset history."
        );
        eprintln!("---");

        let mut history: Vec<(String, String)> = Vec::new();
        let stdin = io::stdin();

        loop {
            eprint!("> ");
            io::stderr().flush().ok();

            let mut input = String::new();
            match stdin.read_line(&mut input) {
                Ok(0) => {
                    eprintln!("\nGoodbye!");
                    break;
                }
                Ok(_) => {}
                Err(e) => {
                    eprintln!("Error reading input: {}", e);
                    break;
                }
            }

            let input = input.trim();
            if input.is_empty() {
                continue;
            }

            match input {
                "quit" | "exit" => {
                    eprintln!("Goodbye!");
                    break;
                }
                "/clear" => {
                    history.clear();
                    eprintln!("[History cleared]");
                    continue;
                }
                _ => {}
            }

            let mut messages: Vec<(&str, &str)> = Vec::new();
            for (role, content) in &history {
                messages.push((role.as_str(), content.as_str()));
            }
            messages.push(("user", input));

            let gen_start = Instant::now();
            let mut token_count: usize = 0;

            let g = generator.configured(params);
            let (tx, rx) = std::sync::mpsc::channel();
            let response = std::thread::scope(|s| {
                let handle = s.spawn(|| {
                    g.generate_turn_stream(&messages, params.max_tokens(), |tok| {
                        tx.send(tok).is_ok()
                    })
                });
                while let Ok(token_id) = rx.recv() {
                    token_count += 1;
                    match engine.decode(DecodeModelEngineRequest::new(&[token_id])) {
                        Ok(piece) => {
                            print!("{}", piece.text());
                            io::stdout().flush().ok();
                        }
                        Err(e) => eprintln!("[warn] failed to decode token {}: {}", token_id, e),
                    }
                }
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("interactive stream worker panicked"))?
                    .map_err(anyhow::Error::from)
            })?;
            println!();

            let elapsed = gen_start.elapsed();
            let tps = if elapsed.as_secs_f64() > 0.0 {
                token_count as f64 / elapsed.as_secs_f64()
            } else {
                0.0
            };
            eprintln!(
                "  [{} tokens in {:.2}s ({:.1} tok/s)]",
                token_count,
                elapsed.as_secs_f64(),
                tps,
            );

            history.push(("user".to_string(), input.to_string()));
            history.push(("assistant".to_string(), response));
        }

        Ok(())
    }

    pub fn run_with<M, FEngine, C>(self, build_engine: FEngine, cache: C) -> Result<()>
    where
        M: ModelEngine + Sync,
        FEngine: FnOnce() -> M,
        C: PrefixCache<PrefixCacheEntry> + Clone,
    {
        let args = &self;
        let batch_contents = InferArgs::validate_args(args)?;
        let profile = InferArgs::parse_opt_profile(&args.runtime.opt_profile)?;

        eprintln!("  Optimization profile: {:?}", profile);

        let source = if let Some(ref model_id) = args.input.safetensors {
            ModelSource::Safetensors {
                target: model_id.clone(),
                quantization_toml: String::new(),
            }
        } else {
            let gguf_path = args
                .input
                .gguf_path
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing GGUF model path"))?;
            eprintln!("Loading GGUF: {}", gguf_path.display());
            ModelSource::Gguf {
                path: gguf_path.clone(),
            }
        };

        let engine = build_engine();
        let loaded = engine
            .load_model(LoadModelModelEngineRequest::new(source, profile))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let summary = loaded.summary();
        eprintln!(
            "  Config: arch={}, dim={}, layers={}, heads={}, vocab={}",
            summary.architecture(),
            summary.dim(),
            summary.n_layers(),
            summary.n_heads(),
            summary.vocab_size()
        );

        InferArgs::run_generation(&engine, summary, args, batch_contents, profile, cache)
    }
}
