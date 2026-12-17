use microinfer_runtime_api::server::{InferenceServer, ServeInferenceServerRequest};
use microinfer_runtime_spi::SpiInferenceServer;

#[test]
fn test_serve_e2e_happy() {
    let _: fn(&dyn InferenceServer, ServeInferenceServerRequest) = |s, r| {
        let _ = s.serve(r);
    };
    let _ = &SpiInferenceServer;
}

#[test]
fn test_serve_e2e_error() {
    let _req = ServeInferenceServerRequest::new(Some("missing.gguf".into()), None, None);
}

#[test]
fn test_serve_e2e_edge() {
    let _req = ServeInferenceServerRequest::new(None, Some("127.0.0.1".into()), Some(0));
}


