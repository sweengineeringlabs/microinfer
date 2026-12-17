use configbuilder::ConfigSection;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct RuntimeSpec {
    #[serde(default = "RuntimeSpec::default_opt_profile")]
    opt_profile: String,
    #[serde(default)]
    threads: usize,
    /// Workload-engine benchmarking mode (`disabled`, `collect`, `log:<N>`).
    #[serde(default = "RuntimeSpec::default_bench_workload")]
    bench_workload: String,
}

impl RuntimeSpec {
    pub fn opt_profile(&self) -> &str {
        &self.opt_profile
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn bench_workload(&self) -> &str {
        &self.bench_workload
    }

    pub fn default_opt_profile() -> String {
        "optimized".into()
    }

    pub fn default_bench_workload() -> String {
        "disabled".into()
    }
}

impl ConfigSection for RuntimeSpec {
    fn section_name() -> &'static str {
        "runtime"
    }
}

impl Default for RuntimeSpec {
    fn default() -> Self {
        Self {
            opt_profile: Self::default_opt_profile(),
            threads: 0,
            bench_workload: Self::default_bench_workload(),
        }
    }
}


