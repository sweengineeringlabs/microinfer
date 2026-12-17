/// Capability trait describing a serving backend configuration.
pub trait BackendSpec: Send + Sync {
    /// Backend identifier (e.g. `"native_rust"`, `"llama_cpp"`).
    fn backend_name(&self) -> &str;
}
