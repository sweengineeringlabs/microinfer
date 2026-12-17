use configbuilder::ConfigSection;
use serde::Deserialize;

/// Per-request generation limits applied uniformly by the daemon.
#[derive(Debug, Deserialize)]
pub struct GenerationSpec {
    #[serde(default)]
    request_timeout_secs: u64,
    #[serde(default)]
    spec_ngram: Option<usize>,
    #[serde(default = "GenerationSpec::default_max_batch_size")]
    max_batch_size: usize,
}

impl GenerationSpec {
    pub fn request_timeout_secs(&self) -> u64 {
        self.request_timeout_secs
    }

    pub fn spec_ngram(&self) -> Option<usize> {
        self.spec_ngram
    }

    pub fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    pub fn default_max_batch_size() -> usize {
        4
    }
}

impl ConfigSection for GenerationSpec {
    fn section_name() -> &'static str {
        "generation"
    }
}

impl Default for GenerationSpec {
    fn default() -> Self {
        Self {
            request_timeout_secs: 0,
            spec_ngram: None,
            max_batch_size: Self::default_max_batch_size(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generation_spec_defaults() {
        let spec: GenerationSpec = toml::from_str("").unwrap();
        assert_eq!(spec.request_timeout_secs(), 0);
        assert_eq!(spec.spec_ngram(), None);
        assert_eq!(spec.max_batch_size(), 4);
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
        assert_eq!(spec.request_timeout_secs(), 30);
        assert_eq!(spec.spec_ngram(), Some(3));
        assert_eq!(spec.max_batch_size(), 8);
    }
}


