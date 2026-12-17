use clap::Args;

/// CLI overrides for `inf serve`.
#[derive(Args, Debug, Default, Clone)]
pub struct ServeArgs {
    /// Override model GGUF path (`.gguf`) or HuggingFace repo ID from config.
    #[arg(long, value_name = "PATH_OR_ID")]
    model: Option<String>,

    /// Override inference backend (`native_rust` or `llama_cpp`).
    #[arg(long, value_name = "BACKEND")]
    backend: Option<String>,

    /// Override server bind host (e.g. `127.0.0.1` or `0.0.0.0`).
    #[arg(long)]
    host: Option<String>,

    /// Override server listen port (e.g. `8080` or `8081`).
    #[arg(long)]
    port: Option<u16>,

    /// Override maximum concurrent inference requests.
    #[arg(long)]
    max_concurrent: Option<usize>,

    /// Workload-engine benchmarking mode (`disabled`, `collect`, `log:<N>`).
    #[arg(long, value_name = "MODE")]
    bench_workload: Option<String>,
}

impl ServeArgs {
    /// Construct [`ServeArgs`].
    pub fn new(
        model: Option<String>,
        backend: Option<String>,
        host: Option<String>,
        port: Option<u16>,
        max_concurrent: Option<usize>,
        bench_workload: Option<String>,
    ) -> Self {
        Self {
            model,
            backend,
            host,
            port,
            max_concurrent,
            bench_workload,
        }
    }

    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    pub fn backend(&self) -> Option<&str> {
        self.backend.as_deref()
    }

    pub fn host(&self) -> Option<&str> {
        self.host.as_deref()
    }

    pub fn port(&self) -> Option<u16> {
        self.port
    }

    pub fn max_concurrent(&self) -> Option<usize> {
        self.max_concurrent
    }

    pub fn bench_workload(&self) -> Option<&str> {
        self.bench_workload.as_deref()
    }
}


