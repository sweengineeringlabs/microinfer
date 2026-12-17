use inference_thread_config::{AutoThreadConfig, ThreadConfig};

#[test]
fn test_num_threads_happy() {
    let cfg = AutoThreadConfig::from_threads(4);
    assert_eq!(cfg.num_threads(), 4);
}

#[test]
fn test_num_threads_error() {
    let cfg = AutoThreadConfig::from_threads(0);
    assert_eq!(cfg.num_threads(), 0);
}

#[test]
fn test_num_threads_edge() {
    let cfg = AutoThreadConfig::new();
    assert!(cfg.num_threads() >= 1);
}

#[test]
fn test_matmul_parallel_threshold_happy() {
    assert_eq!(AutoThreadConfig::new().matmul_parallel_threshold(), 8192);
}

#[test]
fn test_matmul_parallel_threshold_error() {
    assert!(AutoThreadConfig::new().matmul_parallel_threshold() > 0);
}

#[test]
fn test_matmul_parallel_threshold_edge() {
    assert!(AutoThreadConfig::from_threads(1).matmul_parallel_threshold() > 0);
}

#[test]
fn test_softmax_parallel_threshold_happy() {
    assert_eq!(AutoThreadConfig::new().softmax_parallel_threshold(), 4096);
}

#[test]
fn test_softmax_parallel_threshold_error() {
    assert!(AutoThreadConfig::new().softmax_parallel_threshold() > 0);
}

#[test]
fn test_softmax_parallel_threshold_edge() {
    assert!(AutoThreadConfig::from_threads(1).softmax_parallel_threshold() > 0);
}

#[test]
fn test_apply_happy() {
    let _ = AutoThreadConfig::from_threads(1).apply();
}

#[test]
fn test_apply_error() {
    let cfg = AutoThreadConfig::from_threads(1);
    let _ = cfg.apply();
    // Second call may return Err if global pool already initialized.
    let _ = cfg.apply();
}

#[test]
fn test_apply_edge() {
    let _ = AutoThreadConfig::new().apply();
}

#[test]
fn test_describe_happy() {
    assert!(!AutoThreadConfig::new().describe().is_empty());
}

#[test]
fn test_describe_error() {
    assert_ne!(AutoThreadConfig::new().describe(), "");
}

#[test]
fn test_describe_edge() {
    assert!(AutoThreadConfig::new().describe().contains("thread"));
}
