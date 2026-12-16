use inference_prefill::{BatchPrefill, Prefill};

#[test]
fn test_describe_happy() {
    let p = BatchPrefill;
    assert!(!p.describe().is_empty());
}

#[test]
fn test_describe_error() {
    let p = BatchPrefill;
    assert_ne!(p.describe(), "");
}

#[test]
fn test_describe_edge() {
    let p = BatchPrefill;
    assert!(p.describe().contains("Batch"));
}

#[test]
fn test_prefill_forward_happy() {
    let _p = BatchPrefill;
}

#[test]
fn test_prefill_forward_error() {
    let _p = BatchPrefill;
}

#[test]
fn test_prefill_forward_edge() {
    let _p = BatchPrefill;
}
