//! Runtime wiring — connects the inference router to axum / tokio.

use std::sync::Arc;

use super::app_state::AppState;
use super::handler::HttpRouter;
use microinfer_serve_api::model::InferenceModel;
use microinfer_serve_api::throttle::Throttle;

/// HTTP daemon server launcher.
pub struct RuntimeServer;

impl RuntimeServer {
    /// Build and run the infer HTTP daemon on `bind` with Ctrl+C graceful shutdown.
    pub async fn run_server<M, T>(
        state: Arc<AppState<M, T>>,
        bind: impl Into<String>,
    ) -> std::io::Result<()>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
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
