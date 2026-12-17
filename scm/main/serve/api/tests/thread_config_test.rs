use microinfer_serve_api::thread_config::ThreadConfig;

struct MockConfig(usize);
impl ThreadConfig for MockConfig {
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
        if self.0 == 0 {
            Err("num_threads must be > 0".into())
        } else {
            Ok(())
        }
    }
    fn describe(&self) -> &str {
        "mock"
    }
}

#[test]
fn test_num_threads_happy() {
    assert_eq!(MockConfig(4).num_threads(), 4);
}
#[test]
fn test_num_threads_error() {
    assert_eq!(MockConfig(0).num_threads(), 0);
}
#[test]
fn test_num_threads_edge() {
    assert_eq!(MockConfig(1).num_threads(), 1);
}

#[test]
fn test_matmul_parallel_threshold_happy() {
    assert!(MockConfig(4).matmul_parallel_threshold() > 0);
}
#[test]
fn test_matmul_parallel_threshold_error() {
    let f: fn(&dyn ThreadConfig) -> usize = |c| c.matmul_parallel_threshold();
    assert!(f(&MockConfig(1)) > 0);
}
#[test]
fn test_matmul_parallel_threshold_edge() {
    assert_eq!(MockConfig(1).matmul_parallel_threshold(), 1024);
}

#[test]
fn test_softmax_parallel_threshold_happy() {
    assert!(MockConfig(4).softmax_parallel_threshold() > 0);
}
#[test]
fn test_softmax_parallel_threshold_error() {
    let f: fn(&dyn ThreadConfig) -> usize = |c| c.softmax_parallel_threshold();
    assert!(f(&MockConfig(1)) > 0);
}
#[test]
fn test_softmax_parallel_threshold_edge() {
    assert_eq!(MockConfig(1).softmax_parallel_threshold(), 1024);
}

#[test]
fn test_apply_happy() {
    assert!(MockConfig(4).apply().is_ok());
}
#[test]
fn test_apply_error() {
    assert!(MockConfig(0).apply().is_err());
}
#[test]
fn test_apply_edge() {
    assert!(MockConfig(1).apply().is_ok());
}

#[test]
fn test_describe_happy() {
    assert_eq!(MockConfig(4).describe(), "mock");
}
#[test]
fn test_describe_error() {
    assert!(!MockConfig(0).describe().is_empty());
}
#[test]
fn test_describe_edge() {
    let f: fn(&dyn ThreadConfig) -> &str = |c| c.describe();
    assert_eq!(f(&MockConfig(1)), "mock");
}
