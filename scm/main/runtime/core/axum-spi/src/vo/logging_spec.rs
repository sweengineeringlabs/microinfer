use configbuilder::ConfigSection;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct LoggingSpec {
    #[serde(default = "LoggingSpec::default_log_level")]
    level: String,
}

impl LoggingSpec {
    pub fn level(&self) -> &str {
        &self.level
    }

    pub fn default_log_level() -> String {
        "info".into()
    }
}

impl ConfigSection for LoggingSpec {
    fn section_name() -> &'static str {
        "logging"
    }
}

impl Default for LoggingSpec {
    fn default() -> Self {
        Self {
            level: Self::default_log_level(),
        }
    }
}


