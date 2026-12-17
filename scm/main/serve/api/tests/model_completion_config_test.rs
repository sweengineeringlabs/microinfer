use microinfer_serve_api::model::ModelCompletionConfig;
use proptest::prelude::*;

#[test]
fn test_try_new_config_error() {
    assert!(ModelCompletionConfig::try_new(-0.1, 16, 40, 0.9, 1.0, None, None, false, false).is_err());
    assert!(ModelCompletionConfig::try_new(f32::NAN, 16, 40, 0.9, 1.0, None, None, false, false).is_err());
    assert!(ModelCompletionConfig::try_new(0.5, 0, 40, 0.9, 1.0, None, None, false, false).is_err());
}

proptest! {
    #[test]
    fn test_try_new_config_proptest(
        temp in 0.0f32..2.0f32,
        max_tokens in 1usize..4096usize,
        top_k in 0usize..200usize,
    ) {
        let cfg = ModelCompletionConfig::try_new(
            temp, max_tokens, top_k, 0.9, 1.0, None, None, false, false
        ).unwrap();
        prop_assert_eq!(cfg.max_tokens(), max_tokens);
        prop_assert_eq!(cfg.top_k(), top_k);
    }
}
