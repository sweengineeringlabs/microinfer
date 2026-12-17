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
}

impl ConfigSection for AppConfig {
    fn section_name() -> &'static str {
        "application"
    }
}


