use microinfer_runtime_api::{
    InferenceServer, LlmServeBuilder, LlmServeSvc, ServeError, ServeInferenceServerRequest,
    ServeInferenceServerResponse,
};

/// Stateless dispatch handler for [`LlmServeSvc`].
pub struct RuntimeHandler;

impl RuntimeHandler {
    /// Start the inference HTTP server through any [`LlmServeSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "runtime", op = "serve"))]
    pub fn serve<S: LlmServeSvc, I: InferenceServer + 'static>(
        server: I,
        req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServeError> {
        let built = <S as LlmServeSvc>::builder(server).build();
        let outcome = built.serve(req);
        match &outcome {
            Ok(resp) => tracing::debug!(
                domain = "runtime",
                op = "serve",
                model_id = resp.model_id(),
                status = "ok"
            ),
            Err(err) => {
                tracing::error!(domain = "runtime", op = "serve", error = %err, status = "err")
            }
        }
        outcome
    }
}
