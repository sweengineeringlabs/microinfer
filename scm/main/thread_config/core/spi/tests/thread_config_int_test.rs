use microinfer_thread_config_api::{ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};
use microinfer_thread_config_spi::{SpiThreadConfig, SpiThreadConfigSvc};

#[test]
fn test_num_threads_int_happy() { assert_eq!(SpiThreadConfig::from(8).num_threads(), 8); }
#[test]
fn test_num_threads_int_error() { assert_eq!(SpiThreadConfig::from(0).num_threads(), 1); }
#[test]
fn test_num_threads_int_edge() { assert!(SpiThreadConfig::default().num_threads() >= 1); }
#[test]
fn test_matmul_parallel_threshold_int_happy() { assert_eq!(SpiThreadConfig::default().matmul_parallel_threshold(), 8192); }
#[test]
fn test_matmul_parallel_threshold_int_error() { assert_ne!(SpiThreadConfig::default().matmul_parallel_threshold(), 0); }
#[test]
fn test_matmul_parallel_threshold_int_edge() { assert!(SpiThreadConfig::from(1).matmul_parallel_threshold() >= 1024); }
#[test]
fn test_softmax_parallel_threshold_int_happy() { assert_eq!(SpiThreadConfig::default().softmax_parallel_threshold(), 4096); }
#[test]
fn test_softmax_parallel_threshold_int_error() { assert_ne!(SpiThreadConfig::default().softmax_parallel_threshold(), 0); }
#[test]
fn test_softmax_parallel_threshold_int_edge() { assert!(SpiThreadConfig::from(1).softmax_parallel_threshold() >= 1024); }
#[test]
fn test_apply_int_happy() { let _ = SpiThreadConfig::default().apply(); }
#[test]
fn test_apply_int_error() { let _ = SpiThreadConfig::from(0).apply(); }
#[test]
fn test_apply_int_edge() { let _ = SpiThreadConfig::from(1).apply(); }
#[test]
fn test_describe_int_happy() { assert!(!SpiThreadConfig::default().describe().is_empty()); }
#[test]
fn test_describe_int_error() { assert_ne!(SpiThreadConfig::default().describe(), ""); }
#[test]
fn test_describe_int_edge() { assert!(!SpiThreadConfig::from(1).describe().is_empty()); }
#[test]
fn test_with_thread_config_int_happy() {
    let _b = SpiThreadConfigSvc::builder(SpiThreadConfig::from(2)).with_thread_config(SpiThreadConfig::from(4));
}
#[test]
fn test_with_thread_config_int_error() {
    let _b = SpiThreadConfigSvc::builder(SpiThreadConfig::from(0)).with_thread_config(SpiThreadConfig::from(1));
}
#[test]
fn test_with_thread_config_int_edge() {
    let _b = SpiThreadConfigSvc::builder(SpiThreadConfig::from(1)).with_thread_config(SpiThreadConfig::from(1));
}
#[test]
fn test_build_int_happy() { assert!(SpiThreadConfigSvc::builder(SpiThreadConfig::default()).build().is_ok()); }
#[test]
fn test_build_int_error() { assert!(SpiThreadConfigSvc::builder(SpiThreadConfig::from(0)).build().is_ok()); }
#[test]
fn test_build_int_edge() { assert!(SpiThreadConfigSvc::builder(SpiThreadConfig::from(1)).build().is_ok()); }
#[test]
fn test_builder_int_happy() { let _ = SpiThreadConfigSvc::builder(SpiThreadConfig::default()); }
#[test]
fn test_builder_int_error() { let _ = SpiThreadConfigSvc::builder(SpiThreadConfig::from(0)); }
#[test]
fn test_builder_int_edge() { let _ = SpiThreadConfigSvc::builder(SpiThreadConfig::from(1)); }
