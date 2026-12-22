use microinfer_runtime_spi::SpiPolicyResolver;
use synchronous_workload_pattern::policy::{PolicyResolver, ResolvePolicyResolverRequest};
use synchronous_workload_pattern::{ExecutionPolicy, HardwareSpec, SimdTierCode, Workload};

fn sample_hw() -> HardwareSpec {
    HardwareSpec::try_new(4, 4, SimdTierCode::Scalar, 32768, 262144, 64, 100, 1000, false).unwrap()
}

#[test]
fn test_resolve_int_happy() {
    let policy = ExecutionPolicy::default();
    let resolver = SpiPolicyResolver::from(policy);
    let req = ResolvePolicyResolverRequest::new(sample_hw(), Workload::try_new("op").unwrap());
    let resp = resolver.resolve(req).unwrap();
    assert_eq!(resp.policy(), policy);
}

#[test]
fn test_resolve_int_error() {
    assert!(Workload::try_new("   ").is_err());
}

#[test]
fn test_resolve_int_edge() {
    let policy = ExecutionPolicy::default();
    let resolver = SpiPolicyResolver::from(policy);
    let req = ResolvePolicyResolverRequest::new(sample_hw(), Workload::sized("edge", 1).unwrap());
    let resp = resolver.resolve(req).unwrap();
    assert_eq!(resp.policy(), policy);
}
