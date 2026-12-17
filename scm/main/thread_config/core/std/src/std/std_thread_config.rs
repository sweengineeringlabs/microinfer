use microinfer_thread_config_api::ThreadConfig;

/// Auto-detected thread configuration.
pub struct StdThreadConfig {
    num_threads: usize,
}

impl Default for StdThreadConfig {
    fn default() -> Self {
        Self {
            num_threads: std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
                .max(1),
        }
    }
}

impl From<usize> for StdThreadConfig {
    fn from(num_threads: usize) -> Self {
        Self {
            num_threads: num_threads.max(1),
        }
    }
}

impl ThreadConfig for StdThreadConfig {
    fn num_threads(&self) -> usize {
        self.num_threads
    }

    fn matmul_parallel_threshold(&self) -> usize {
        8192
    }

    fn softmax_parallel_threshold(&self) -> usize {
        4096
    }

    fn apply(&self) -> Result<(), String> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(self.num_threads)
            .build_global()
            .map_err(|e| e.to_string())
    }

    fn describe(&self) -> &str {
        "Auto-detected thread configuration"
    }
}
