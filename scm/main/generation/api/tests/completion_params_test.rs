use microinfer_generation_api::CompletionParams;
use proptest::prelude::*;

#[test]
fn test_try_new_completion_params_error() {
    assert!(CompletionParams::try_new(-0.1, 16).is_err());
    assert!(CompletionParams::try_new(f32::NAN, 16).is_err());
}

proptest! {
    #[test]
    fn test_try_new_completion_params_proptest(
        temp in 0.0f32..=2.0f32,
        max_tokens in 0usize..=4096usize,
    ) {
        let params = CompletionParams::try_new(temp, max_tokens).unwrap();
        prop_assert_eq!(params.temperature(), temp);
        prop_assert_eq!(params.max_tokens(), max_tokens);
    }

    #[test]
    fn test_try_new_completion_params_rejects_negative_proptest(
        temp in -100.0f32..-0.0001f32,
        max_tokens in 0usize..=4096usize,
    ) {
        prop_assert!(CompletionParams::try_new(temp, max_tokens).is_err());
    }
}
