use microinfer_thread_config_api::{BuilderError, ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};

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
    fn builder<C: ThreadConfig>(config: C) -> impl ThreadConfigBuilder<ThreadConfig = C> {
        MockBuilder(config)
    }
}

struct MockBuilder<C: ThreadConfig>(C);
impl<C: ThreadConfig> ThreadConfigBuilder for MockBuilder<C> {
    type ThreadConfig = C;
    type WithThreadConfig<C2: ThreadConfig> = MockBuilder<C2>;
    fn with_thread_config<C2: ThreadConfig>(self, config: C2) -> Self::WithThreadConfig<C2> {
        MockBuilder(config)
    }
    fn build(self) -> Result<impl ThreadConfigSvc, BuilderError> {
        if self.0.num_threads() == 0 {
            return Err(BuilderError::Config("zero threads".into()));
        }
        Ok(MockSvc)
    }
}

#[test]
fn test_builder_happy() {
    assert!(MockSvc::builder(StubConfig(4)).build().is_ok());
}

#[test]
fn test_builder_error() {
    assert!(MockSvc::builder(StubConfig(0)).build().is_err());
}

#[test]
fn test_builder_edge() {
    assert!(MockSvc::builder(StubConfig(1)).build().is_ok());
}
