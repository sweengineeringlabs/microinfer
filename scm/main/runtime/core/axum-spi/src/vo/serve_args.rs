/// Runtime serve overrides applied onto [`super::AppConfig`].
#[derive(Debug, Default, Clone)]
pub struct ServeArgs {
    model: Option<String>,
    backend: Option<String>,
    host: Option<String>,
    port: Option<u16>,
    max_concurrent: Option<usize>,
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
