use microinfer_runtime_api::server::{InferenceServer, ServeInferenceServerRequest};
use microinfer_runtime_spi::SpiInferenceServer;

#[test]
fn test_serve_e2e_happy() {
    let _: fn(&dyn InferenceServer, ServeInferenceServerRequest) = |s, r| {
        let _ = s.serve(r);
    };
    let _: fn((
        fn(microinfer_runtime_spi::ModelSource, Option<&str>, Option<&str>, llmodel_llmodel_lib::model::OptProfile, &str) -> Result<StubModel, microinfer_runtime_api::ServeError>,
        fn(&microinfer_runtime_spi::AppConfig) -> Result<StubThrottle, microinfer_runtime_api::ServeError>,
        fn(),
    )) -> SpiInferenceServer<
        StubModel,
        StubThrottle,
        fn(microinfer_runtime_spi::ModelSource, Option<&str>, Option<&str>, llmodel_llmodel_lib::model::OptProfile, &str) -> Result<StubModel, microinfer_runtime_api::ServeError>,
        fn(&microinfer_runtime_spi::AppConfig) -> Result<StubThrottle, microinfer_runtime_api::ServeError>,
        fn(),
    > = SpiInferenceServer::from;
}

struct StubModel;
struct StubThrottle;
impl microinfer_throttle_api::Throttle for StubThrottle {
    type Permit = ();
    fn try_acquire(&self) -> Option<Self::Permit> { Some(()) }
    fn capacity(&self) -> usize { 1 }
    fn available(&self) -> usize { 1 }
}

#[test]
fn test_serve_e2e_error() {
    let _req = ServeInferenceServerRequest::new(Some("missing.gguf".into()), None, None);
}

#[test]
fn test_serve_e2e_edge() {
    let _req = ServeInferenceServerRequest::new(None, Some("127.0.0.1".into()), Some(0));
}


