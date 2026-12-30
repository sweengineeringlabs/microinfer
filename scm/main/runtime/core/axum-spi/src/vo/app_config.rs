//! Typed application-config schema for the daemon.

use configbuilder::ConfigSection;
use crate::ModelSpec;
use serde::Deserialize;

use super::generation_spec::GenerationSpec;
use super::logging_spec::LoggingSpec;
use super::runtime_spec::RuntimeSpec;
use super::server_config::ServerConfig;
use super::throttle_spec::ThrottleSpec;

#[derive(Debug, Default, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    server: ServerConfig,
    #[serde(default)]
    model: ModelSpec,
    #[serde(default)]
    runtime: RuntimeSpec,
    #[serde(default)]
    throttle: ThrottleSpec,
    #[serde(default)]
    generation: GenerationSpec,
    #[serde(default)]
    logging: LoggingSpec,
}

impl AppConfig {
    /// Construct an [`AppConfig`] from its sections.
    pub fn new(
        server: ServerConfig,
        model: ModelSpec,
        runtime: RuntimeSpec,
        throttle: ThrottleSpec,
        generation: GenerationSpec,
        logging: LoggingSpec,
    ) -> Self {
        Self {
            server,
            model,
            runtime,
            throttle,
            generation,
            logging,
        }
    }

    pub fn server(&self) -> &ServerConfig {
        &self.server
    }

    pub fn model(&self) -> &ModelSpec {
        &self.model
    }

    pub fn runtime(&self) -> &RuntimeSpec {
        &self.runtime
    }

    pub fn throttle(&self) -> &ThrottleSpec {
        &self.throttle
    }

    pub fn generation(&self) -> &GenerationSpec {
        &self.generation
    }

    pub fn logging(&self) -> &LoggingSpec {
        &self.logging
    }

    /// Consume into `(server, model, runtime, throttle, generation, logging)`.
    pub fn into_parts(
        self,
    ) -> (
        ServerConfig,
        ModelSpec,
        RuntimeSpec,
        ThrottleSpec,
        GenerationSpec,
        LoggingSpec,
    ) {
        (
            self.server,
            self.model,
            self.runtime,
            self.throttle,
            self.generation,
            self.logging,
        )
    }

    /// Parse a runtime optimization profile name.
    pub fn parse_opt_profile(s: &str) -> anyhow::Result<llmodel_model_api::OptProfile> {
        match s {
            "optimized" | "aggressive" => Ok(llmodel_model_api::OptProfile::Optimized),
            "baseline" => Ok(llmodel_model_api::OptProfile::Baseline),
            other => anyhow::bail!(
                "Unknown runtime.opt_profile '{}' (expected: optimized, baseline, aggressive)",
                other
            ),
        }
    }

    /// Apply CLI serve overrides onto an [`AppConfig`].
    pub fn apply_serve_overrides(
        cfg: AppConfig,
        args: &super::serve_args::ServeArgs,
    ) -> anyhow::Result<AppConfig> {
        let (server, mut model, runtime, throttle, generation, logging) = cfg.into_parts();
        let host = args
            .host()
            .map(str::to_string)
            .unwrap_or_else(|| server.host().to_string());
        let port = args.port().unwrap_or_else(|| server.port());
        let server = ServerConfig::new(host, port);

        let max_concurrent = args
            .max_concurrent()
            .unwrap_or_else(|| throttle.semaphore().max_concurrent());
        let throttle = ThrottleSpec::new(
            throttle.provider().to_string(),
            super::semaphore_throttle_spec::SemaphoreThrottleSpec::new(max_concurrent),
        );

        if args.backend().is_some() || args.model().is_some() {
            let backend = match args.backend() {
                Some("native_rust") => crate::ModelBackend::NativeRust,
                Some("llama_cpp") | Some("llama.cpp") => crate::ModelBackend::LlamaCpp,
                Some(other) => anyhow::bail!(
                    "Unknown --backend '{}' (expected: native_rust, llama_cpp)",
                    other
                ),
                None => model.backend(),
            };
            let (source, id, path) = if let Some(m) = args.model() {
                if m.to_ascii_lowercase().ends_with(".gguf") {
                    (crate::ModelSource::Gguf, model.id().map(str::to_string), Some(m.to_string()))
                } else {
                    (crate::ModelSource::Safetensors, Some(m.to_string()), None)
                }
            } else {
                (
                    model.source(),
                    model.id().map(str::to_string),
                    model.path().map(str::to_string),
                )
            };
            let prev_strategy = match model.mmap_strategy() {
                llmodel_model_api::MmapStrategy::PageCache => ("page_cache", None),
                llmodel_model_api::MmapStrategy::Tmpfs { staging_dir, .. } => (
                    "tmpfs",
                    staging_dir.map(|p| p.to_string_lossy().into_owned()),
                ),
            };
            model = ModelSpec::new(
                backend,
                source,
                id,
                path,
                model.mmproj_path().map(str::to_string),
            )
            .with_mmap_strategy(prev_strategy.0, prev_strategy.1);
        }
        Ok(AppConfig::new(
            server,
            model,
            runtime,
            throttle,
            generation,
            logging,
        ))
    }
}

impl ConfigSection for AppConfig {
    fn section_name() -> &'static str {
        "application"
    }
}


