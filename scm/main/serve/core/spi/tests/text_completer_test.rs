use microinfer_serve_spi::{CompletionParams, GenerationResult, TextCompleter};

#[test]
fn test_complete_happy() {
    let _: fn(&mut dyn TextCompleter, &str, &CompletionParams) -> GenerationResult<String> =
        |c, p, params| c.complete(p, params);
}

#[test]
fn test_complete_error() {
    let f: fn(&mut dyn TextCompleter, &str) -> GenerationResult<String> =
        |c, p| c.complete(p, &CompletionParams::new(0.0, 0));
    let _ = f;
}

#[test]
fn test_complete_edge() {
    let f: fn(&mut dyn TextCompleter) -> GenerationResult<String> =
        |c| c.complete("", &CompletionParams::new(0.0, 1));
    let _ = f;
}

#[test]
fn test_complete_stream_happy() {
    let _: fn(
        &mut dyn TextCompleter,
        &str,
        &CompletionParams,
        &mut dyn FnMut(u32) -> bool,
    ) -> GenerationResult<String> = |c, p, params, cb| c.complete_stream(p, params, cb);
}

#[test]
fn test_complete_stream_error() {
    let f: fn(&mut dyn TextCompleter, &str) -> GenerationResult<String> =
        |c, p| c.complete_stream(p, &CompletionParams::new(0.0, 0), &mut |_| false);
    let _ = f;
}

#[test]
fn test_complete_stream_edge() {
    let f: fn(&mut dyn TextCompleter) -> GenerationResult<String> =
        |c| c.complete_stream("", &CompletionParams::new(0.0, 1), &mut |_| true);
    let _ = f;
}

#[test]
fn test_complete_turn_stream_happy() {
    let _: fn(
        &mut dyn TextCompleter,
        &[(&str, &str)],
        &CompletionParams,
        &mut dyn FnMut(u32) -> bool,
    ) -> GenerationResult<String> = |c, msgs, params, cb| c.complete_turn_stream(msgs, params, cb);
}

#[test]
fn test_complete_turn_stream_error() {
    let f: fn(&mut dyn TextCompleter) -> GenerationResult<String> =
        |c| c.complete_turn_stream(&[], &CompletionParams::new(0.0, 0), &mut |_| false);
    let _ = f;
}

#[test]
fn test_complete_turn_stream_edge() {
    let f: fn(&mut dyn TextCompleter) -> GenerationResult<String> = |c| {
        c.complete_turn_stream(
            &[("user", "hi")],
            &CompletionParams::new(0.0, 1),
            &mut |_| true,
        )
    };
    let _ = f;
}

#[test]
fn test_complete_turn_multimodal_stream_happy() {
    let _: fn(
        &mut dyn TextCompleter,
        &[(&str, &str)],
        &[Vec<u8>],
        &CompletionParams,
        &mut dyn FnMut(u32) -> bool,
    ) -> GenerationResult<String> =
        |c, msgs, imgs, params, cb| c.complete_turn_multimodal_stream(msgs, imgs, params, cb);
}

#[test]
fn test_complete_turn_multimodal_stream_error() {
    let f: fn(&mut dyn TextCompleter) -> GenerationResult<String> = |c| {
        c.complete_turn_multimodal_stream(&[], &[], &CompletionParams::new(0.0, 0), &mut |_| false)
    };
    let _ = f;
}

#[test]
fn test_complete_turn_multimodal_stream_edge() {
    let f: fn(&mut dyn TextCompleter) -> GenerationResult<String> = |c| {
        c.complete_turn_multimodal_stream(
            &[("user", "hi")],
            &[],
            &CompletionParams::new(0.0, 1),
            &mut |_| true,
        )
    };
    let _ = f;
}
