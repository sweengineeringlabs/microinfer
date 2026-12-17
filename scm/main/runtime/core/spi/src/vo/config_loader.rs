//! Config loader — delegates to configbuilder with repo-config fallback.

use std::path::PathBuf;

use configbuilder::{ConfigError, ConfigLoaderFactory, ConfigSection, Loader, SectionLoaderImpl};
use crate::ModelSpec;

use super::app_config::AppConfig;
use super::generation_spec::GenerationSpec;
use super::logging_spec::LoggingSpec;
use super::runtime_spec::RuntimeSpec;
use super::server_config::ServerConfig;
use super::throttle_spec::ThrottleSpec;

/// Loaded application config and its serialized merged TOML.
pub struct LoadedConfig {
    app: AppConfig,
    merged_toml: String,
}

impl LoadedConfig {
    /// Borrow the loaded application config.
    pub fn app(&self) -> &AppConfig {
        &self.app
    }

    /// Borrow the serialized merged TOML for backend loaders.
    pub fn merged_toml(&self) -> &str {
        &self.merged_toml
    }
    /// Build an XDG-aware section loader for the llminference config path,
    /// falling back to `llmserve/main/config/application.toml` if no XDG config exists.
    pub fn build_loader() -> Result<SectionLoaderImpl, ConfigError> {
        if let Ok(xdg) = ConfigLoaderFactory::create_loader_xdg("llminference") {
            if xdg.load_section::<toml::Table>("server").is_ok()
                || xdg.load_section::<toml::Table>("model").is_ok()
            {
                return Ok(xdg);
            }
        }

        let candidates = [
            PathBuf::from("main/config"),
            PathBuf::from("llmserve/main/config"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../config"),
        ];
        for dir in candidates {
            if dir.join("application.toml").is_file() {
                return Ok(ConfigLoaderFactory::create_loader_for_dir(dir));
            }
        }

        ConfigLoaderFactory::create_loader_xdg("llminference")
    }

    /// Load `AppConfig` by reading each top-level section (`[server]`, `[model]`,
    /// `[runtime]`, `[throttle]`, `[generation]`, `[logging]`), falling back to
    /// `ConfigSection::load` for `[application]` if present.
    pub fn load_app_config(loader: &SectionLoaderImpl) -> Result<AppConfig, ConfigError> {
        if let Ok(app) = AppConfig::load(loader) {
            if app.model().id().is_some() || app.model().path().is_some() {
                return Ok(app);
            }
        }

        Ok(AppConfig::new(
            ServerConfig::load(loader).unwrap_or_default(),
            loader.load_section::<ModelSpec>("model")?,
            RuntimeSpec::load(loader).unwrap_or_default(),
            ThrottleSpec::load(loader).unwrap_or_default(),
            GenerationSpec::load(loader).unwrap_or_default(),
            LoggingSpec::load(loader).unwrap_or_default(),
        ))
    }

    /// Serialize `[model]` and `[quantization]` (or `[application]`) to TOML for backend loaders.
    pub fn load_merged_toml(loader: &SectionLoaderImpl) -> String {
        let mut root = toml::Table::new();
        if let Ok(model) = loader.load_section::<toml::Table>("model") {
            root.insert("model".to_string(), toml::Value::Table(model));
        }
        if let Ok(quant) = loader.load_section::<toml::Table>("quantization") {
            root.insert("quantization".to_string(), toml::Value::Table(quant));
        }
        if !root.is_empty() {
            if let Ok(s) = toml::to_string(&root) {
                return s;
            }
        }
        loader
            .load_section::<toml::Table>("application")
            .ok()
            .and_then(|v| toml::to_string(&v).ok())
            .unwrap_or_default()
    }

    /// Load `AppConfig` and merged TOML via the XDG `llminference` config loader.
    pub fn load_config() -> Result<LoadedConfig, ConfigError> {
        let loader = Self::build_loader()?;
        let app = Self::load_app_config(&loader)?;
        let merged_toml = Self::load_merged_toml(&loader);
        Ok(LoadedConfig { app, merged_toml })
    }
}


