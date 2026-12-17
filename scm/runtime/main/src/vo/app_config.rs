//! Typed application-config schema for the daemon.
//!
//! The schema mirrors the sections of `llminference/main/config/application.toml`.
//! Only sections the daemon consumes are defined here; unknown sections are
//! tolerated and ignored. Backend-selection types (`ModelSpec`,
//! `ModelBackend`, `ModelSource`) live in `inference_backend_api` so backend crates
//! can consume them without pulling in the daemon's HTTP stack.

use configbuilder::ConfigSection;
use inference_backend_api::ModelSpec;
use serde::Deserialize;

#[derive(Debug, Default, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub model: ModelSpec,
    #[serde(default)]
    pub runtime: RuntimeSpec,
    #[serde(default)]
    pub throttle: ThrottleSpec,
    #[serde(default)]
    pub generation: GenerationSpec,
    #[serde(default)]
    pub logging: LoggingSpec,
}

// ConfigSection impls — each sub-section can be loaded independently
// via swe-edge-configbuilder without pulling in the full AppConfig.
impl ConfigSection for AppConfig {
    fn section_name() -> &'static str { "application" }
}
impl ConfigSection for ServerConfig {
    fn section_name() -> &'static str { "server" }
}
impl ConfigSection for RuntimeSpec {
    fn section_name() -> &'static str { "runtime" }
}
impl ConfigSection for ThrottleSpec {
    fn section_name() -> &'static str { "throttle" }
}
impl ConfigSection for GenerationSpec {
    fn section_name() -> &'static str { "generation" }
}
impl ConfigSection for LoggingSpec {
    fn section_name() -> &'static str { "logging" }
}

/// Per-request generation limits applied uniformly by the daemon.
#[derive(Debug, Deserialize)]
pub struct GenerationSpec {
    /// Wall-clock cap on a single completion. `0` disables the deadline,
    /// preserving prior unbounded behavior. Any positive value is wired
    /// into `CompletionParams.deadline` so a stuck forward pass cannot
    /// hold a throttle permit indefinitely.
    #[serde(default)]
    pub request_timeout_secs: u64,
    /// Optional n-gram size for greedy prompt-lookup speculative decoding
    /// (`None` disables speculative decoding).
    #[serde(default)]
    pub spec_ngram: Option<usize>,
    /// Maximum batch size for continuous batched decoding.
    #[serde(default = "default_max_batch_size")]
    pub max_batch_size: usize,
}

fn default_max_batch_size() -> usize {
    4
}

impl Default for GenerationSpec {
    fn default() -> Self {
        Self {
            request_timeout_secs: 0,
            spec_ngram: None,
            max_batch_size: default_max_batch_size(),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
        }
    }
}

fn default_host() -> String {
    "127.0.0.1".into()
}

fn default_port() -> u16 {
    8080
}

#[derive(Debug, Deserialize)]
pub struct RuntimeSpec {
    #[serde(default = "default_opt_profile")]
    pub opt_profile: String,
    #[serde(default)]
    pub threads: usize,
    /// Workload-engine benchmarking mode (`disabled`, `collect`, `log:<N>`).
    #[serde(default = "default_bench_workload")]
    pub bench_workload: String,
}

impl Default for RuntimeSpec {
    fn default() -> Self {
        Self {
            opt_profile: default_opt_profile(),
            threads: 0,
            bench_workload: default_bench_workload(),
        }
    }
}

fn default_opt_profile() -> String {
    "optimized".into()
}

fn default_bench_workload() -> String {
    "disabled".into()
}

/// Admission-control provider selection (DI).
#[derive(Debug, Deserialize)]
pub struct ThrottleSpec {
    #[serde(default = "default_throttle_provider")]
    pub provider: String,
    #[serde(default)]
    pub semaphore: SemaphoreThrottleSpec,
}

impl Default for ThrottleSpec {
    fn default() -> Self {
        Self {
            provider: default_throttle_provider(),
            semaphore: SemaphoreThrottleSpec::default(),
        }
    }
}

fn default_throttle_provider() -> String {
    "semaphore".into()
}

#[derive(Debug, Deserialize)]
pub struct SemaphoreThrottleSpec {
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
}

impl Default for SemaphoreThrottleSpec {
    fn default() -> Self {
        Self {
            max_concurrent: default_max_concurrent(),
        }
    }
}

fn default_max_concurrent() -> usize {
    2
}

#[derive(Debug, Deserialize)]
pub struct LoggingSpec {
    #[serde(default = "default_log_level")]
    pub level: String,
}

impl Default for LoggingSpec {
    fn default() -> Self {
        Self {
            level: default_log_level(),
        }
    }
}

fn default_log_level() -> String {
    "info".into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generation_spec_defaults() {
        let spec: GenerationSpec = toml::from_str("").unwrap();
        assert_eq!(spec.request_timeout_secs, 0);
        assert_eq!(spec.spec_ngram, None);
        assert_eq!(spec.max_batch_size, 4);
    }

    #[test]
    fn test_generation_spec_explicit_toml() {
        let spec: GenerationSpec = toml::from_str(
            r#"
            request_timeout_secs = 30
            spec_ngram = 3
            max_batch_size = 8
            "#,
        )
        .unwrap();
        assert_eq!(spec.request_timeout_secs, 30);
        assert_eq!(spec.spec_ngram, Some(3));
        assert_eq!(spec.max_batch_size, 8);
    }
}
