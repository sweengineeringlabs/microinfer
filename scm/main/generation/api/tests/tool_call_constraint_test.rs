use microinfer_generation_api::ToolCallConstraint;
use proptest::prelude::*;

#[test]
fn test_try_new_tool_call_constraint_error() {
    assert!(ToolCallConstraint::try_new(false, true).is_err());
}

proptest! {
    #[test]
    fn test_try_new_tool_call_constraint_proptest(
        enforce in any::<bool>(),
        require in any::<bool>(),
    ) {
        let res = ToolCallConstraint::try_new(enforce, require);
        if require && !enforce {
            prop_assert!(res.is_err());
        } else {
            let c = res.unwrap();
            prop_assert_eq!(c.enforce_tag_closure(), enforce);
            prop_assert_eq!(c.require_tool_call(), require);
        }
    }
}
