use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::Args;

use llmodel_llmodel_lib::gguf::GGUFFile;
use llmweights::{Download, EdgeHttpDownload};
use llmodel_llmodel_lib::model::{
    GgufBridge, LanguageModel, ModelBuilderRegistry, OptProfile,
};
use microinfer_generation_api::CompletionParams;
use microinfer_generation_lib::Generator;
use llmodel_llmodel_lib::tokenizer::{BpeTokenizer, GgufTokenizer, HFTokenizer, Tokenizer};
use llmtensor_tensor_api::tensor_ops::TensorOps;

impl InferArgs {
pub fn create_registry<Ten: TensorOps + 'static>() -> ModelBuilderRegistry<Ten> {
    let mut reg = ModelBuilderRegistry::new();
    reg.register("llama", Box::new(llmodel_llmodel_lib::arch::llama::LlamaArch));
    reg.register("mistral", Box::new(llmodel_llmodel_lib::arch::llama::LlamaArch));
    reg.register("qwen2", Box::new(llmodel_llmodel_lib::arch::llama::LlamaArch));
    reg.register("phi3", Box::new(llmodel_llmodel_lib::arch::llama::LlamaArch));
    reg.register("gpt2", Box::new(llmodel_llmodel_lib::arch::gpt2::Gpt2Arch));
    reg.register("", Box::new(llmodel_llmodel_lib::arch::gpt2::Gpt2Arch));
    reg.register("falcon", Box::new(llmodel_llmodel_lib::arch::falcon::FalconArch));
    reg.register("mixtral", Box::new(llmodel_llmodel_lib::arch::mixtral::MixtralArch));
    reg.register("gemma2", Box::new(llmodel_llmodel_lib::arch::llama::LlamaArch));
    reg.register("gemma3", Box::new(llmodel_llmodel_lib::arch::gemma3::Gemma3Arch));
    reg.register("gemma3_text", Box::new(llmodel_llmodel_lib::arch::gemma3::Gemma3Arch));
    reg.register("gemma4", Box::new(llmodel_llmodel_lib::arch::gemma4::Gemma4Arch));
    reg.register("gemma4_text", Box::new(llmodel_llmodel_lib::arch::gemma4::Gemma4Arch));
    reg.register("bert", Box::new(llmodel_llmodel_lib::arch::bert::BertArch));
    reg.register("nomic-bert", Box::new(llmodel_llmodel_lib::arch::nomic_bert::NomicBertArch));
    reg.register("qwen35", Box::new(llmodel_llmodel_lib::arch::qwen35::Qwen35Arch));
    reg.register("qwen35moe", Box::new(llmodel_llmodel_lib::arch::qwen35::Qwen35Arch));
    reg.register("qwen3_5", Box::new(llmodel_llmodel_lib::arch::qwen35::Qwen35Arch));
    reg.register("qwen3_5_text", Box::new(llmodel_llmodel_lib::arch::qwen35::Qwen35Arch));
    reg.register("qwen3_vl", Box::new(llmodel_llmodel_lib::arch::llama::LlamaArch));
    reg.register("qwen3_vl_text", Box::new(llmodel_llmodel_lib::arch::llama::LlamaArch));
    reg
}

}

#[derive(Args)]
pub struct InferArgs {
    /// Path to a GGUF model file.
    #[arg(conflicts_with = "safetensors")]
    gguf_path: Option<PathBuf>,

    /// HuggingFace model ID to load via SafeTensors (e.g. openai-community/gpt2).
    #[arg(long)]
    safetensors: Option<String>,

    /// Prompt text. Reads from stdin if omitted.
    #[arg(long, conflicts_with = "batch_file")]
    prompt: Option<String>,

    /// File with one prompt per line. Runs parallel generation via rayon.
    #[arg(long)]
    batch_file: Option<PathBuf>,

    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,

    /// Sampling temperature (0.0 = greedy).
    #[arg(long, default_value_t = 0.8, allow_negative_numbers = true)]
    temperature: f32,

    /// Top-k sampling.
    #[arg(long)]
    top_k: Option<usize>,

    /// Nucleus (top-p) sampling.
    #[arg(long)]
    top_p: Option<f32>,

    /// Repetition penalty.
    #[arg(long)]
    repetition_penalty: Option<f32>,

    /// Print tokens as they are generated.
    #[arg(long)]
    stream: bool,

    /// Start an interactive multi-turn chat session (implies --chat --stream).
    #[arg(long, conflicts_with_all = ["prompt", "batch_file"])]
    interactive: bool,

    /// Wrap the prompt in a chat template extracted from GGUF metadata.
    #[arg(long)]
    chat: bool,

    /// Generation timeout in seconds. Stops generation if exceeded.
    #[arg(long, allow_negative_numbers = true)]
    timeout: Option<f64>,

    /// KV cache context length. Auto-sized from prompt + max_tokens if omitted.
    #[arg(long)]
    context_len: Option<usize>,

    /// Optimization profile: optimized (default), baseline (all opts off), aggressive (lower thresholds).
    #[arg(long, default_value = "optimized")]
    opt_profile: String,

    /// Image file(s) for multimodal vision inference (can be repeated).
    #[arg(long = "image")]
    images: Vec<PathBuf>,

    /// Video frame image file(s) or directory of frame images (can be repeated).
    #[arg(long = "video")]
    video: Vec<PathBuf>,
}

impl InferArgs {
pub fn read_prompt(args: &InferArgs) -> Result<String> {
    if let Some(ref text) = args.prompt {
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
    if args.gguf_path.is_none() && args.safetensors.is_none() {
        bail!("Provide a GGUF model path or --safetensors <MODEL_ID>");
    }
    if args.temperature < 0.0 {
        bail!("--temperature must be >= 0.0, got {}", args.temperature);
    }
    if let Some(k) = args.top_k {
        if k == 0 {
            bail!("--top-k must be > 0");
        }
    }
    if let Some(p) = args.top_p {
        if p <= 0.0 || p > 1.0 {
            bail!("--top-p must be in (0.0, 1.0], got {}", p);
        }
    }
    if let Some(rp) = args.repetition_penalty {
        if rp <= 0.0 {
            bail!("--repetition-penalty must be > 0.0, got {}", rp);
        }
    }
    if let Some(secs) = args.timeout {
        if secs <= 0.0 {
            bail!("--timeout must be > 0.0, got {}", secs);
        }
    }
    if let Some(cl) = args.context_len {
        if cl == 0 {
            bail!("--context-len must be > 0");
        }
    }
    if args.stream && args.batch_file.is_some() {
        bail!("--stream is not supported with --batch-file");
    }

    let batch_contents = if let Some(ref batch_path) = args.batch_file {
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
        other => bail!("Unknown --opt-profile '{}' (expected: optimized, baseline, aggressive)", other),
    }
}

pub fn run_generation<
    Ten: TensorOps,
    M: LanguageModel<Ten> + Sync,
    T: Tokenizer + Sync,
    C: microinfer_prefix_cache_api::PrefixCache<microinfer_generation_lib::PrefixCacheEntry<Ten>> + Clone,
>(
    model: &M,
    tokenizer: &T,
    seed: Ten,
    args: &InferArgs,
    batch_contents: Option<String>,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    chat_template: Option<String>,
    profile: OptProfile,
    cache: C,
) -> Result<()> {
    // Interactive mode auto-enables chat.
    let use_chat = args.chat || args.interactive;
    if args.interactive && chat_template.is_none() {
        eprintln!("  [warn] no chat template found in model; interactive mode may produce poor results");
    }

    // Read prompt(s) early so we can compute effective KV cache context length.
    // Interactive mode doesn't need prompts upfront.
    let (prompts, is_batch) = if args.interactive {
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

    // Compute effective context length for KV cache auto-sizing.
    let model_max = model.max_sequence_length();
    let effective_ctx = if args.interactive {
        // Interactive conversations need all available context.
        match args.context_len {
            Some(cl) => cl.min(model_max),
            None => model_max.min(8192),
        }
    } else {
        match args.context_len {
            Some(cl) => cl.min(model_max),
            None => {
                let max_prompt_tokens = prompts
                    .iter()
                    .map(|p| tokenizer.encode(p).map(|t| t.len()).unwrap_or(0))
                    .max()
                    .unwrap_or(0);
                // Margin: extra 128 if chat template may add tokens, else 64
                let margin = if use_chat { 128 } else { 64 };
                (max_prompt_tokens + args.max_tokens + margin).min(model_max)
            }
        }
    };

    // Print effective KV cache size.
    let n_kv_heads = model.num_kv_heads();
    let head_dim = model.head_dim();
    let n_layers = model.num_layers();
    let cache_bytes = 2 * n_layers * n_kv_heads * effective_ctx * head_dim * 4;
    let cache_mb = cache_bytes as f64 / (1024.0 * 1024.0);
    eprintln!(
        "  KV cache: {:.1} MB ({}layers x {}heads x {}seq x {}dim x f32 x 2)",
        cache_mb, n_layers, n_kv_heads, effective_ctx, head_dim
    );

    let _ = profile;
    let generator = Generator::from_config(
        model,
        tokenizer,
        seed,
        0.0,
        eos_token_id,
        bos_token_id,
        if use_chat { chat_template } else { None },
        Some(model.max_sequence_length()),
        Some(cache),
    );
    let deadline = args.timeout.map(|secs| {
        eprintln!("  Timeout: {:.1}s", secs);
        Instant::now() + Duration::from_secs_f64(secs)
    });
    let params = CompletionParams::from_parts(
        args.temperature,
        args.max_tokens,
        args.top_k,
        args.top_p,
        args.repetition_penalty,
        deadline,
        None,
        None,
    );

    if args.interactive {
        return InferArgs::run_interactive(&generator, tokenizer, &params);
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

        if !args.images.is_empty() || !args.video.is_empty() {
            let mut media_bytes: Vec<Vec<u8>> = Vec::new();
            for p in &args.images {
                media_bytes.push(
                    std::fs::read(p)
                        .with_context(|| format!("Failed to read image: {}", p.display()))?,
                );
            }
            for p in &args.video {
                if p.is_dir() {
                    let mut entries: Vec<PathBuf> = std::fs::read_dir(p)
                        .with_context(|| format!("Failed to read video dir: {}", p.display()))?
                        .filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|path| path.is_file())
                        .collect();
                    entries.sort();
                    for f in entries {
                        media_bytes.push(
                            std::fs::read(&f)
                                .with_context(|| format!("Failed to read frame: {}", f.display()))?,
                        );
                    }
                } else {
                    media_bytes.push(
                        std::fs::read(p)
                            .with_context(|| format!("Failed to read video frame: {}", p.display()))?,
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
        } else if args.stream {
            let mut token_count: usize = 0;
            let (tx, rx) = std::sync::mpsc::channel();
            let _output = std::thread::scope(|s| {
                let handle = s.spawn(|| {
                    g.generate_stream(prompt, params.max_tokens(), |tok| tx.send(tok).is_ok())
                });
                while let Ok(token_id) = rx.recv() {
                    token_count += 1;
                    match tokenizer.decode(&[token_id]) {
                        Ok(piece) => print!("{piece}"),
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

pub fn run_interactive<
    Ten: TensorOps,
    M: LanguageModel<Ten> + Sync,
    T: llmodel_llmodel_lib::tokenizer::Tokenizer + Sync,
    C: microinfer_prefix_cache_api::PrefixCache<microinfer_generation_lib::PrefixCacheEntry<Ten>> + Clone,
>(
    generator: &Generator<'_, Ten, M, T, C>,
    tokenizer: &T,
    params: &CompletionParams,
) -> Result<()> {
    eprintln!("Interactive chat mode. Type 'quit' or 'exit' to leave, '/clear' to reset history.");
    eprintln!("---");

    let mut history: Vec<(String, String)> = Vec::new();
    let stdin = io::stdin();

    loop {
        eprint!("> ");
        io::stderr().flush().ok();

        let mut input = String::new();
        match stdin.read_line(&mut input) {
            Ok(0) => {
                // EOF (Ctrl-D)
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

        // Build messages from history + current input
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
                match tokenizer.decode(&[token_id]) {
                    Ok(piece) => {
                        print!("{piece}");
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

        // Append to history
        history.push(("user".to_string(), input.to_string()));
        history.push(("assistant".to_string(), response));
    }

    Ok(())
}

pub fn run_with<Ten, FLoad, C>(self, seed: Ten, load_tensors: FLoad, cache: C) -> Result<()>
where
    Ten: TensorOps + 'static,
    FLoad: FnOnce(&std::path::Path) -> Result<HashMap<String, Ten>>,
    C: microinfer_prefix_cache_api::PrefixCache<microinfer_generation_lib::PrefixCacheEntry<Ten>> + Clone,
{
    let args = &self;
    let batch_contents = InferArgs::validate_args(&args)?;
    let profile = InferArgs::parse_opt_profile(&args.opt_profile)?;

    eprintln!("  Optimization profile: {:?}", profile);

    if let Some(ref model_id) = args.safetensors {
        InferArgs::run_safetensors(model_id, &args, batch_contents, profile, load_tensors, cache)
    } else {
        let gguf_path = args.gguf_path.as_ref().unwrap();
        InferArgs::run_gguf(gguf_path, &args, batch_contents, profile, seed, cache)
    }
}

pub fn run_safetensors<Ten, FLoad, C>(
    model_id: &str,
    args: &InferArgs,
    batch_contents: Option<String>,
    profile: OptProfile,
    load_tensors: FLoad,
    cache: C,
) -> Result<()>
where
    Ten: TensorOps + 'static,
    FLoad: FnOnce(&std::path::Path) -> Result<HashMap<String, Ten>>,
    C: microinfer_prefix_cache_api::PrefixCache<microinfer_generation_lib::PrefixCacheEntry<Ten>> + Clone,
{
    let downloader = EdgeHttpDownload::new();
    let bundle = match downloader.get_cached(model_id) {
        Some(b) => {
            eprintln!("Using cached model: {}", model_id);
            b
        }
        None => {
            eprintln!("Downloading model: {}", model_id);
            downloader
                .download_model(model_id)
                .with_context(|| format!("Failed to download model: {}", model_id))?
        }
    };

    let json_config: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(bundle.config_path())
            .with_context(|| "Failed to read config.json")?,
    )
    .with_context(|| "Failed to parse config.json")?;
    let model_type = json_config["model_type"].as_str().unwrap_or("").to_string();
    let config = llmodel_llmodel_lib::model::ModelConfig::from_json_value(&json_config)
        .with_context(|| "Failed to parse model config")?;
    eprintln!(
        "  Config: arch={}, dim={}, layers={}, heads={}, vocab={}",
        if model_type.is_empty() { "gpt2" } else { &model_type },
        config.dim(), config.n_layers(), config.n_heads(), config.vocab_size()
    );

    eprintln!("  Loading SafeTensors weights...");
    let weights = load_tensors(&bundle.weights_path())
        .with_context(|| "Failed to load SafeTensors weights")?;
    eprintln!("  {} tensors loaded", weights.len());

    eprintln!("  Building model...");
    let config = config;
    let registry = InferArgs::create_registry();
    let mut model = registry.build_model(&config, weights)
        .with_context(|| format!("Failed to build {} model", if model_type.is_empty() { "gpt2" } else { &model_type }))?;
    model.set_optimization_profile(profile);

    // Quantize all F32 linear layers to Q8_0 for reduced memory bandwidth
    if matches!(
        model.output_weight().dtype(),
        llmtensor_tensor_api::DType::F32
            | llmtensor_tensor_api::DType::F16
            | llmtensor_tensor_api::DType::BF16
    ) {
        match model.quantize_all_weights(None) {
            Ok(n) if n > 0 => eprintln!("  Quantized {} linear layers F32 -> Q8_0", n),
            Ok(_) => {}
            Err(e) => eprintln!("  [warn] weight quantization failed: {}", e),
        }
    }

    // Fuse gate+up projections for gated activations (SwiGLU, GeGLU)
    let fused = model.fuse_gate_up_weights();
    if fused > 0 {
        eprintln!("  Fused {} gate+up projection pairs", fused);
    }

    // Fuse Q+K+V projections in attention layers
    let fused_qkv = model.fuse_qkv_weights();
    if fused_qkv > 0 {
        eprintln!("  Fused {} QKV projection triples", fused_qkv);
    }

    // Warm up M=1 decode path (rayon, SIMD, branch prediction, TLB)
    let warmup_start = Instant::now();
    if let Err(e) = model.warmup_decode() {
        eprintln!("  [warn] decode warmup failed: {}", e);
    }
    eprintln!("  Warmup: {:.0}ms", warmup_start.elapsed().as_secs_f64() * 1000.0);

    let (total_params, _) = model.parameter_count();
    eprintln!("  Model ready: {:.1}M params", total_params as f64 / 1e6);

    let eos = config.eos_token_id().or_else(|| {
        // Fall back to GPT-2 EOS if no eos_token_id in config (legacy GPT-2 models)
        if model_type.is_empty() || model_type == "gpt2" {
            Some(BpeTokenizer::GPT2_EOS_TOKEN_ID)
        } else {
            None
        }
    });

    // Use HFTokenizer if tokenizer.json exists, otherwise fall back to BPE (GPT-2)
    let tokenizer_json = bundle.tokenizer_json_path();
    if tokenizer_json.exists() {
        let hf = HFTokenizer::from_file(&tokenizer_json)
            .with_context(|| "Failed to load HFTokenizer from tokenizer.json")?;
        eprintln!("  Tokenizer: {} tokens (tokenizer.json)", hf.vocab_size());
        InferArgs::run_generation(
            &model,
            &hf,
            model.output_weight().clone(),
            args,
            batch_contents,
            eos,
            config.bos_token_id(),
            config.chat_template().map(str::to_string),
            profile,
            cache,
        )
    } else {
        let bpe = BpeTokenizer::from_files(bundle.vocab_path(), bundle.merges_path())
            .with_context(|| "Failed to load BPE tokenizer")?;
        eprintln!("  Tokenizer: {} tokens (BPE)", bpe.vocab_size());
        InferArgs::run_generation(
            &model,
            &bpe,
            model.output_weight().clone(),
            args,
            batch_contents,
            eos,
            config.bos_token_id(),
            config.chat_template().map(str::to_string),
            profile,
            cache,
        )
    }
}

pub fn run_gguf<
    Ten: TensorOps + 'static,
    C: microinfer_prefix_cache_api::PrefixCache<microinfer_generation_lib::PrefixCacheEntry<Ten>> + Clone,
>(
    gguf_path: &PathBuf,
    args: &InferArgs,
    batch_contents: Option<String>,
    profile: OptProfile,
    seed: Ten,
    cache: C,
) -> Result<()> {
    eprintln!("Loading GGUF: {}", gguf_path.display());
    let gguf = GGUFFile::parse_header(gguf_path)
        .with_context(|| format!("Failed to parse GGUF: {}", gguf_path.display()))?;
    eprintln!(
        "  GGUF v{}, {} tensors",
        gguf.version(),
        gguf.tensor_infos().len()
    );

    let gguf_config = gguf
        .to_model_config()
        .with_context(|| "Failed to extract model config from GGUF")?;
    let config = GgufBridge::gguf_config_to_model_config(&gguf_config)
        .with_context(|| "Failed to convert GGUF config to model config")?;
    eprintln!(
        "  arch={}, dim={}, layers={}, heads={}, vocab={}",
        gguf_config.architecture(), config.dim(), config.n_layers(), config.n_heads(), config.vocab_size()
    );

    let tokenizer = GgufTokenizer::from_gguf(&gguf)
        .with_context(|| "Failed to build tokenizer from GGUF")?;
    eprintln!("  Tokenizer: {} tokens", tokenizer.vocab_size());

    eprintln!("  Loading tensors...");
    let is_qwen4_or_nemotron = matches!(
        gguf_config.architecture(),
        "nemotron_h_moe" | "qwen4_exp" | "qwen4_moe"
    );
    let is_gemma3 = gguf_config.architecture() == "gemma3";
    let is_gemma4 = gguf_config.global_head_dim().is_some() || gguf_config.layer_types().is_some();
    let is_qwen35 = gguf_config.architecture() == "qwen35" || gguf_config.architecture() == "qwen35moe";
    let tensors = if is_qwen4_or_nemotron {
        gguf.load_tensors_mmap(&seed, gguf_path)
            .with_context(|| format!("Failed to mmap {} tensors", gguf_config.architecture()))?
    } else if is_qwen35 {
        gguf.load_and_remap_qwen35_mmap(&seed, gguf_path, config.n_layers())
            .with_context(|| "Failed to load/remap qwen35 tensors")?
    } else if is_gemma4 {
        let loaded_tensors = gguf.load_and_remap_gemma4(gguf_path, config.n_layers())
            .with_context(|| "Failed to load/remap gemma4 tensors")?;
        GgufBridge::convert_tensors(&seed, loaded_tensors)?
    } else if is_gemma3 {
        let loaded_tensors = gguf.load_and_remap_gemma3(gguf_path, config.n_layers())
            .with_context(|| "Failed to load/remap gemma3 tensors")?;
        GgufBridge::convert_tensors(&seed, loaded_tensors)?
    } else {
        let loaded_tensors = gguf.load_and_remap(gguf_path, config.n_layers())
            .with_context(|| "Failed to load/remap tensors")?;
        GgufBridge::convert_tensors(&seed, loaded_tensors)?
    };
    eprintln!("  {} tensors loaded", tensors.len());

    eprintln!("  Building model...");
    let config = config;
    // config.architecture() is already set by gguf_config_to_model_config
    let registry = Self::create_registry();
    let mut model = if is_qwen4_or_nemotron {
        registry.build_model_preremapped(&config, tensors)
    } else {
        registry.build_model(&config, tensors)
    }
    .with_context(|| format!("Failed to build {} model", config.architecture()))?;
    model.set_optimization_profile(profile);

    // Fuse Q+K+V projections in attention layers
    let fused_qkv = model.fuse_qkv_weights();
    if fused_qkv > 0 {
        eprintln!("  Fused {} QKV projection triples", fused_qkv);
    }

    // Warm up M=1 decode path (rayon, SIMD, branch prediction, TLB)
    let warmup_start = Instant::now();
    if let Err(e) = model.warmup_decode() {
        eprintln!("  [warn] decode warmup failed: {}", e);
    }
    eprintln!("  Warmup: {:.0}ms", warmup_start.elapsed().as_secs_f64() * 1000.0);

    let (total_params, _) = model.parameter_count();
    eprintln!("  Model ready: {:.1}M params", total_params as f64 / 1e6);

    let chat_template = config.chat_template().map(str::to_string).or_else(|| {
        match config.architecture() {
            "gemma3" | "gemma3_text" => Some("<start_of_turn>".to_string()),
            "gemma4" | "gemma4_text" => Some("<|turn>".to_string()),
            "qwen2" | "qwen35" | "qwen4_exp" | "qwen4_moe" | "nemotron_h_moe" => {
                Some("<|im_start|>".to_string())
            }
            "llama" | "mistral" => Some("[INST]".to_string()),
            _ => None,
        }
    });

    InferArgs::run_generation(
        &model,
        &tokenizer,
        seed,
        args,
        batch_contents,
        config.eos_token_id(),
        config.bos_token_id(),
        chat_template,
        profile,
        cache,
    )
}
}


