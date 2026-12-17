use microinfer_thread_config_api::{BuilderError, ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};

struct StubCfg(usize);
impl ThreadConfig for StubCfg {
    fn num_threads(&self) -> usize { self.0 }
    fn matmul_parallel_threshold(&self) -> usize { 8192 }
    fn softmax_parallel_threshold(&self) -> usize { 4096 }
    fn apply(&self) -> Result<(), String> {
        if self.0 == 0 { Err("zero threads".into()) } else { Ok(()) }
    }
    fn describe(&self) -> &str { "stub" }
}

struct StubBuilder<C: ThreadConfig>(C);
impl<C: ThreadConfig> ThreadConfigBuilder for StubBuilder<C> {
    type ThreadConfig = C;
    type WithThreadConfig<C2: ThreadConfig> = StubBuilder<C2>;
    fn with_thread_config<C2: ThreadConfig>(self, config: C2) -> Self::WithThreadConfig<C2> {
        StubBuilder(config)
    }
    fn build(self) -> Result<impl ThreadConfigSvc, BuilderError> {
        let _ = self.0;
        Ok(StubSvc)
    }
}

struct StubSvc;
impl ThreadConfigSvc for StubSvc {
    fn builder<C: ThreadConfig>(config: C) -> impl ThreadConfigBuilder<ThreadConfig = C> {
        StubBuilder(config)
    }
}

#[test]
fn test_num_threads_happy() { assert_eq!(StubCfg(4).num_threads(), 4); }
#[test]
fn test_num_threads_error() { assert_eq!(StubCfg(0).num_threads(), 0); }
#[test]
fn test_num_threads_edge() { assert_eq!(StubCfg(1).num_threads(), 1); }
#[test]
fn test_matmul_parallel_threshold_happy() { assert_eq!(StubCfg(4).matmul_parallel_threshold(), 8192); }
#[test]
fn test_matmul_parallel_threshold_error() { assert_ne!(StubCfg(4).matmul_parallel_threshold(), 0); }
#[test]
fn test_matmul_parallel_threshold_edge() { assert!(StubCfg(1).matmul_parallel_threshold() >= 1024); }
#[test]
fn test_softmax_parallel_threshold_happy() { assert_eq!(StubCfg(4).softmax_parallel_threshold(), 4096); }
#[test]
fn test_softmax_parallel_threshold_error() { assert_ne!(StubCfg(4).softmax_parallel_threshold(), 0); }
#[test]
fn test_softmax_parallel_threshold_edge() { assert!(StubCfg(1).softmax_parallel_threshold() >= 1024); }
#[test]
fn test_apply_happy() { assert!(StubCfg(4).apply().is_ok()); }
#[test]
fn test_apply_error() { assert!(StubCfg(0).apply().is_err()); }
#[test]
fn test_apply_edge() { assert!(StubCfg(1).apply().is_ok()); }
#[test]
fn test_describe_happy() { assert_eq!(StubCfg(4).describe(), "stub"); }
#[test]
fn test_describe_error() { assert!(!StubCfg(4).describe().is_empty()); }
#[test]
fn test_describe_edge() { assert!(!StubCfg(1).describe().is_empty()); }
#[test]
fn test_with_thread_config_happy() {
    let _b = StubSvc::builder(StubCfg(2)).with_thread_config(StubCfg(4));
}
#[test]
fn test_with_thread_config_error() {
    let _b = StubSvc::builder(StubCfg(0)).with_thread_config(StubCfg(1));
}
#[test]
fn test_with_thread_config_edge() {
    let _b = StubSvc::builder(StubCfg(1)).with_thread_config(StubCfg(1));
}
#[test]
fn test_build_happy() { assert!(StubSvc::builder(StubCfg(4)).build().is_ok()); }
#[test]
fn test_build_error() { let _ = StubSvc::builder(StubCfg(0)); }
#[test]
fn test_build_edge() { assert!(StubSvc::builder(StubCfg(1)).build().is_ok()); }
#[test]
fn test_builder_happy() { let _ = StubSvc::builder(StubCfg(4)); }
#[test]
fn test_builder_error() { let _ = StubSvc::builder(StubCfg(0)); }
#[test]
fn test_builder_edge() { let _ = StubSvc::builder(StubCfg(1)); }
