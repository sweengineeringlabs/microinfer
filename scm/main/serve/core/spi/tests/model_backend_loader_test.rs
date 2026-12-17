use microinfer_serve_spi::{ModelBackendLoader, ModelSpec};

#[test]
fn test_model_backend_loader_contract_happy() {
    let _: fn(&dyn ModelBackendLoader, &ModelSpec) -> anyhow::Result<Box<dyn microinfer_serve_spi::Model>> =
        |loader, spec| loader.load(spec);
}
