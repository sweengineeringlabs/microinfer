use microinfer_thread_config_api::{ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};
use microinfer_thread_config_std::{StdThreadConfig, StdThreadConfigSvc};

#[test]
fn test_num_threads_int_happy() { assert_eq!(StdThreadConfig::from(8).num_threads(), 8); }
#[test]
fn test_num_threads_int_error() { assert_eq!(StdThreadConfig::from(0).num_threads(), 1); }
#[test]
fn test_num_threads_int_edge() { assert!(StdThreadConfig::default().num_threads() >= 1); }
#[test]
fn test_matmul_parallel_threshold_int_happy() { assert_eq!(StdThreadConfig::default().matmul_parallel_threshold(), 8192); }
#[test]
fn test_matmul_parallel_threshold_int_error() { assert_ne!(StdThreadConfig::default().matmul_parallel_threshold(), 0); }
#[test]
fn test_matmul_parallel_threshold_int_edge() { assert!(StdThreadConfig::from(1).matmul_parallel_threshold() >= 1024); }
#[test]
fn test_softmax_parallel_threshold_int_happy() { assert_eq!(StdThreadConfig::default().softmax_parallel_threshold(), 4096); }
#[test]
fn test_softmax_parallel_threshold_int_error() { assert_ne!(StdThreadConfig::default().softmax_parallel_threshold(), 0); }
#[test]
fn test_softmax_parallel_threshold_int_edge() { assert!(StdThreadConfig::from(1).softmax_parallel_threshold() >= 1024); }
#[test]
fn test_apply_int_happy() { let _ = StdThreadConfig::default().apply(); }
#[test]
fn test_apply_int_error() { let _ = StdThreadConfig::from(0).apply(); }
#[test]
fn test_apply_int_edge() { let _ = StdThreadConfig::from(1).apply(); }
#[test]
fn test_describe_int_happy() { assert!(!StdThreadConfig::default().describe().is_empty()); }
#[test]
fn test_describe_int_error() { assert_ne!(StdThreadConfig::default().describe(), ""); }
#[test]
fn test_describe_int_edge() { assert!(!StdThreadConfig::from(1).describe().is_empty()); }
#[test]
fn test_with_thread_config_int_happy() {
    let _b = StdThreadConfigSvc::builder(StdThreadConfig::from(2)).with_thread_config(StdThreadConfig::from(4));
}
#[test]
fn test_with_thread_config_int_error() {
    let _b = StdThreadConfigSvc::builder(StdThreadConfig::from(0)).with_thread_config(StdThreadConfig::from(1));
}
#[test]
fn test_with_thread_config_int_edge() {
    let _b = StdThreadConfigSvc::builder(StdThreadConfig::from(1)).with_thread_config(StdThreadConfig::from(1));
}
#[test]
fn test_build_int_happy() { assert!(StdThreadConfigSvc::builder(StdThreadConfig::default()).build().is_ok()); }
#[test]
fn test_build_int_error() { assert!(StdThreadConfigSvc::builder(StdThreadConfig::from(0)).build().is_ok()); }
#[test]
fn test_build_int_edge() { assert!(StdThreadConfigSvc::builder(StdThreadConfig::from(1)).build().is_ok()); }
#[test]
fn test_builder_int_happy() { let _ = StdThreadConfigSvc::builder(StdThreadConfig::default()); }
#[test]
fn test_builder_int_error() { let _ = StdThreadConfigSvc::builder(StdThreadConfig::from(0)); }
#[test]
fn test_builder_int_edge() { let _ = StdThreadConfigSvc::builder(StdThreadConfig::from(1)); }
