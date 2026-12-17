use std::sync::Once;

use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
use infer_hardware_spi::SpiHardwareSvc;
use microinfer_serve_spi::{AutoThreadConfig, ThreadConfig};

static INIT: Once = Once::new();

fn init_hw() {
    INIT.call_once(|| {
        let profile = SpiHardwareSvc::builder(SpiHardwareSvc)
            .build()
            .probe_profile()
            .unwrap();
        llmmodel_kernel::register_hardware_profile(profile);
    });
}

#[test]
fn test_num_threads_positive_happy() {
    init_hw();
    let tc = AutoThreadConfig::new();
    assert!(tc.num_threads() >= 1);
}

#[test]
fn test_num_threads_contract_error() {
    init_hw();
    let f: fn(&dyn ThreadConfig) -> usize = |c| c.num_threads();
    let tc = AutoThreadConfig::new();
    assert_ne!(f(&tc), 0);
}

#[test]
fn test_num_threads_single_edge() {
    init_hw();
    let tc = AutoThreadConfig::new();
    assert!(tc.num_threads() <= 4096);
}

#[test]
fn test_matmul_parallel_threshold_positive_happy() {
    init_hw();
    let tc = AutoThreadConfig::new();
    assert!(tc.matmul_parallel_threshold() > 0);
}

#[test]
fn test_matmul_parallel_threshold_nonzero_error() {
    init_hw();
    let f: fn(&dyn ThreadConfig) -> usize = |c| c.matmul_parallel_threshold();
    assert_ne!(f(&AutoThreadConfig::new()), 0);
}

#[test]
fn test_matmul_parallel_threshold_bounded_edge() {
    init_hw();
    let tc = AutoThreadConfig::new();
    assert!(tc.matmul_parallel_threshold() <= 1_000_000);
}

#[test]
fn test_softmax_parallel_threshold_positive_happy() {
    init_hw();
    let tc = AutoThreadConfig::new();
    assert!(tc.softmax_parallel_threshold() > 0);
}

#[test]
fn test_softmax_parallel_threshold_nonzero_error() {
    init_hw();
    let f: fn(&dyn ThreadConfig) -> usize = |c| c.softmax_parallel_threshold();
    assert_ne!(f(&AutoThreadConfig::new()), 0);
}

#[test]
fn test_softmax_parallel_threshold_bounded_edge() {
    init_hw();
    let tc = AutoThreadConfig::new();
    assert!(tc.softmax_parallel_threshold() <= 1_000_000);
}

#[test]
fn test_apply_succeeds_happy() {
    init_hw();
    let tc = AutoThreadConfig::new();
    let _ = tc.apply();
}

#[test]
fn test_apply_idempotent_error() {
    init_hw();
    let tc = AutoThreadConfig::new();
    let _ = tc.apply();
    let _ = tc.apply();
}

#[test]
fn test_apply_via_trait_edge() {
    init_hw();
    let tc: &dyn ThreadConfig = &AutoThreadConfig::new();
    let _ = tc.apply();
}

#[test]
fn test_describe_nonempty_happy() {
    init_hw();
    let tc = AutoThreadConfig::new();
    assert!(!tc.describe().is_empty());
}

#[test]
fn test_describe_not_blank_error() {
    init_hw();
    let tc = AutoThreadConfig::new();
    assert!(!tc.describe().trim().is_empty());
}

#[test]
fn test_describe_via_trait_edge() {
    init_hw();
    let tc: &dyn ThreadConfig = &AutoThreadConfig::new();
    assert!(!tc.describe().is_empty());
}
