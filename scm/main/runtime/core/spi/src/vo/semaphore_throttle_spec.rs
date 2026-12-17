use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct SemaphoreThrottleSpec {
    #[serde(default = "SemaphoreThrottleSpec::default_max_concurrent")]
    max_concurrent: usize,
}

impl SemaphoreThrottleSpec {
    /// Construct a [`SemaphoreThrottleSpec`].
    pub fn new(max_concurrent: usize) -> Self {
        Self { max_concurrent }
    }

    pub fn max_concurrent(&self) -> usize {
        self.max_concurrent
    }

    pub fn default_max_concurrent() -> usize {
        2
    }
}

impl Default for SemaphoreThrottleSpec {
    fn default() -> Self {
        Self {
            max_concurrent: Self::default_max_concurrent(),
        }
    }
}


