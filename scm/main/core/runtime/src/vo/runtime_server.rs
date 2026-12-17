//! Runtime wiring — connects the inference router to axum / tokio.

use std::sync::Arc;

use crate::traits::Throttle;
use super::handler::router;
use super::state::AppState;
use inference_backend_api::Model;

/// Build and run the infer HTTP daemon on `bind` with Ctrl+C graceful shutdown.
pub async fn run_server<M, T>(
    state: Arc<AppState<M, T>>,
    bind: impl Into<String>,
) -> std::io::Result<()>
where
    M: Model + 'static,
    T: Throttle + 'static,
{
    let bind = bind.into();
    let app = router(state);
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
}
