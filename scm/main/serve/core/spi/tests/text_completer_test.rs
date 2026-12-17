use microinfer_serve_spi::{CompletionParams, TextCompleter};

#[test]
fn test_text_completer_contract_happy() {
    let _: fn(&mut dyn TextCompleter, &str, &CompletionParams) -> Result<String, _> =
        |completer, prompt, params| completer.complete(prompt, params);
}
