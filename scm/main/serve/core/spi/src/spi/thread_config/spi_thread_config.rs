use microinfer_serve_api::thread_config::ThreadConfig;

/// Auto-detected thread configuration.
///
/// Uses all available CPU cores and applies default parallelism thresholds
/// tuned from benchmarking on typical hardware.
pub struct SpiThreadConfig {
    num_threads: usize,
}

impl Default for SpiThreadConfig {
    fn default() -> Self {
        Self {
            num_threads: llmmodel_kernel::hardware_profile()
                .physical_cores()
                .max(1),
        }
    }
}

impl From<usize> for SpiThreadConfig {
    fn from(num_threads: usize) -> Self {
        Self { num_threads }
    }
}

impl ThreadConfig for SpiThreadConfig {
    fn num_threads(&self) -> usize {
        self.num_threads
    }

    fn matmul_parallel_threshold(&self) -> usize {
        8192 // elements — below this, sequential is faster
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
