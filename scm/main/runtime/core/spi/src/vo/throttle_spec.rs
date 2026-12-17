use configbuilder::ConfigSection;
use serde::Deserialize;

use super::semaphore_throttle_spec::SemaphoreThrottleSpec;

/// Admission-control provider selection (DI).
#[derive(Debug, Deserialize)]
pub struct ThrottleSpec {
    #[serde(default = "ThrottleSpec::default_throttle_provider")]
    provider: String,
    #[serde(default)]
    semaphore: SemaphoreThrottleSpec,
}

impl ThrottleSpec {
    /// Construct a [`ThrottleSpec`].
    pub fn new(provider: String, semaphore: SemaphoreThrottleSpec) -> Self {
        Self {
            provider,
            semaphore,
        }
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn semaphore(&self) -> &SemaphoreThrottleSpec {
        &self.semaphore
    }

    pub fn default_throttle_provider() -> String {
        "semaphore".into()
    }
}

impl ConfigSection for ThrottleSpec {
    fn section_name() -> &'static str {
        "throttle"
    }
}

impl Default for ThrottleSpec {
    fn default() -> Self {
        Self {
            provider: Self::default_throttle_provider(),
            semaphore: SemaphoreThrottleSpec::default(),
        }
    }
}


