//! Runtime wiring — connects the inference router to axum / tokio.

use std::sync::Arc;

use super::app_state::AppState;
use super::handler::HttpRouter;
use microinfer_model_api::InferenceModel;
use microinfer_throttle_api::Throttle;
use synchronous_workload_pattern::executor::WorkloadExecutor;

/// HTTP daemon server launcher.
pub struct RuntimeServer;

impl RuntimeServer {
    /// Build and run the infer HTTP daemon on `bind` with Ctrl+C graceful shutdown.
    pub async fn run_server<M, T, W>(
        state: Arc<AppState<M, T, W>>,
        bind: impl Into<String>,
    ) -> std::io::Result<()>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        W: WorkloadExecutor + 'static,
    {
        let bind = bind.into();
        let app = HttpRouter::router(state);
        let listener = tokio::net::TcpListener::bind(&bind).await?;
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
    }
}
