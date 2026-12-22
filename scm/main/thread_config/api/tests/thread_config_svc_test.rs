use microinfer_thread_config_api::{ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};

struct StubConfig(usize);
impl ThreadConfig for StubConfig {
    fn num_threads(&self) -> usize {
        self.0
    }
    fn matmul_parallel_threshold(&self) -> usize {
        1024
    }
    fn softmax_parallel_threshold(&self) -> usize {
        1024
    }
    fn apply(&self) -> Result<(), String> {
        Ok(())
    }
    fn describe(&self) -> &str {
        "stub"
    }
}

struct MockSvc;
impl ThreadConfigSvc for MockSvc {
    fn builder<C: ThreadConfig + 'static>(config: C) -> impl ThreadConfigBuilder {
        MockBuilder(config)
    }
}

struct MockBuilder<C: ThreadConfig>(C);
impl<C: ThreadConfig> ThreadConfigBuilder for MockBuilder<C> {
    fn build(self) -> impl ThreadConfig {
        self.0
    }
}

#[test]
fn test_builder_happy() {
    let built = MockSvc::builder(StubConfig(4)).build();
    assert_eq!(built.num_threads(), 4);
}

#[test]
fn test_builder_error() {
    let built = MockSvc::builder(StubConfig(0)).build();
    assert_eq!(built.num_threads(), 0);
}

#[test]
fn test_builder_edge() {
    let built = MockSvc::builder(StubConfig(1)).build();
    assert_eq!(built.num_threads(), 1);
}
