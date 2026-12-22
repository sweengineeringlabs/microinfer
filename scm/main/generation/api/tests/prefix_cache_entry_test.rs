use microinfer_generation_api::PrefixCacheEntry;
use proptest::prelude::*;

#[test]
fn test_try_new_happy() {
    let entry = PrefixCacheEntry::try_new(42, 128).unwrap();
    assert_eq!(entry.handle_id(), 42);
    assert_eq!(entry.token_len(), 128);
}

#[test]
fn test_try_new_zero_handle_error() {
    assert!(PrefixCacheEntry::try_new(0, 10).is_err());
}

#[test]
fn test_try_new_edge_zero_tokens() {
    let entry = PrefixCacheEntry::try_new(1, 0).unwrap();
    assert_eq!(entry.handle_id(), 1);
    assert_eq!(entry.token_len(), 0);
}

proptest! {
    #[test]
    fn prop_prefix_cache_entry_roundtrip(handle_id in 1u64..=u64::MAX, token_len in 0usize..1_000_000) {
        let entry = PrefixCacheEntry::try_new(handle_id, token_len).unwrap();
        prop_assert_eq!(entry.handle_id(), handle_id);
        prop_assert_eq!(entry.token_len(), token_len);
    }
}
