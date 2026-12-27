//! InferenceHandler — implements HttpIngress for the infer daemon.
//!
//! All inference business logic is preserved from the original router.rs;
//! only the transport boundary moves to swe-edge-ingress-http-transport.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};

#[derive(serde::Deserialize)]
struct EmbeddingsRequest {
    model: String,
    input: EmbeddingInput,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum EmbeddingInput {
    Single(String),
    Batch(Vec<String>),
}

impl EmbeddingInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Batch(v) => v,
        }
    }
}

fn l2_normalize(vec: &mut [f32]) {
    let sq_sum: f32 = vec.iter().map(|&x| x * x).sum();
    let norm = sq_sum.sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in vec.iter_mut() {
            *x *= inv;
        }
    }
}

use crate::error::{DaemonError, DaemonResult};
use microinfer_model_api::{
    CompleteInferenceModelRequest, CompleteTurnMultimodalStreamInferenceModelRequest,
    DecodeInferenceModelRequest, EmbedInferenceModelRequest, EncodeInferenceModelRequest,
    InferenceModel, ModelCompletionConfig, ModelIdInferenceModelRequest, PoolingMode,
};
use microinfer_throttle_api::Throttle;
use synchronous_workload_pattern::executor::WorkloadExecutor;
use super::*;
use super::app_state::AppState;

struct ThrottleGuard<M: InferenceModel, T: Throttle, W: WorkloadExecutor>(Arc<AppState<M, T, W>>);

impl<M: InferenceModel, T: Throttle, W: WorkloadExecutor> Drop for ThrottleGuard<M, T, W> {
    fn drop(&mut self) {
        self.0.throttle().release();
    }
}

/// HTTP router and OpenAI-compatible endpoint handlers.
pub struct HttpRouter;

impl HttpRouter {
    /// Build the axum HTTP router for the inference daemon.
    pub fn router<M, T, W>(state: Arc<AppState<M, T, W>>) -> Router
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        W: WorkloadExecutor + 'static,
    {
        Router::new()
            .route("/health", get(Self::handle_health::<M, T, W>))
            .route("/v1/models", get(Self::handle_list_models::<M, T, W>))
            .route("/v1/bench", get(Self::handle_bench::<M, T, W>))
            .route("/v1/bench/reset", post(Self::handle_bench_reset::<M, T, W>))
            .route("/v1/chat/completions", post(Self::handle_chat_completions::<M, T, W>))
            .route("/v1/completions", post(Self::handle_completions::<M, T, W>))
            .route("/v1/embeddings", post(Self::handle_embeddings::<M, T, W>))
            .with_state(state)
    }

    // ── Route handlers ────────────────────────────────────────────────────────────

    async fn handle_health<M, T, W>(State(state): State<Arc<AppState<M, T, W>>>) -> Json<serde_json::Value>
    where
        M: InferenceModel,
        T: Throttle,
        W: WorkloadExecutor,
    {
        let model_id = state
            .model()
            .model_id(ModelIdInferenceModelRequest::new())
            .map(|r| r.id().to_string())
            .unwrap_or_default();
        Json(serde_json::json!({
            "status": "ok",
            "model": model_id
        }))
    }

    async fn handle_list_models<M, T, W>(State(state): State<Arc<AppState<M, T, W>>>) -> Json<serde_json::Value>
    where
        M: InferenceModel,
        T: Throttle,
        W: WorkloadExecutor,
    {
        let model_id = state
            .model()
            .model_id(ModelIdInferenceModelRequest::new())
            .map(|r| r.id().to_string())
            .unwrap_or_default();
        Json(serde_json::json!({
            "object": "list",
            "data": [{
                "id": model_id,
                "object": "model",
                "owned_by": "local"
            }]
        }))
    }

    async fn handle_bench<M, T, W>(State(state): State<Arc<AppState<M, T, W>>>) -> Json<serde_json::Value>
    where
        M: InferenceModel,
        T: Throttle,
        W: WorkloadExecutor,
    {
        match state.bench_report() {
            Some(report) => {
                let mut entries: Vec<_> = report.entries().to_vec();
                entries.sort_by(|a, b| b.total_ns().cmp(&a.total_ns()));
                let total_calls: u64 = entries.iter().map(|e| e.calls()).sum();
                let total_ns: u64 = entries.iter().map(|e| e.total_ns()).sum();
                let total_waste_events: u64 = entries.iter().map(|e| e.waste_events()).sum();
                let total_worker_compute_ns: u64 =
                    entries.iter().map(|e| e.total_worker_compute_ns()).sum();
                let total_barrier_overhead_ns: u64 =
                    entries.iter().map(|e| e.total_barrier_overhead_ns()).sum();
                let total_straggler_skew_ns: u64 =
                    entries.iter().map(|e| e.total_straggler_skew_ns()).sum();
                let serialized: Vec<serde_json::Value> = entries
                    .iter()
                    .map(|e| {
                        let calls = e.calls().max(1);
                        let avg_workers = (e.total_workers_used() as f64) / (calls as f64);
                        let ideal_worker_ns = (e.total_ns() as f64) * avg_workers;
                        let parallel_efficiency_pct = if ideal_worker_ns > 0.0 {
                            ((e.total_worker_compute_ns() as f64) / ideal_worker_ns) * 100.0
                        } else {
                            0.0
                        };
                        serde_json::json!({
                            "op_name": e.op_name(),
                            "parallel": e.parallel(),
                            "bandwidth_bound": e.bandwidth_bound(),
                            "planned_threads": e.planned_threads(),
                            "calls": e.calls(),
                            "total_ms": (e.total_ns() as f64) / 1_000_000.0,
                            "avg_us": (e.total_ns() as f64) / (calls as f64 * 1_000.0),
                            "min_us": (e.min_ns() as f64) / 1_000.0,
                            "max_us": (e.max_ns() as f64) / 1_000.0,
                            "total_items": e.total_items(),
                            "avg_items": (e.total_items() as f64) / (calls as f64),
                            "avg_workers": avg_workers,
                            "waste_events": e.waste_events(),
                            "worker_compute_ms": (e.total_worker_compute_ns() as f64) / 1_000_000.0,
                            "barrier_overhead_ms": (e.total_barrier_overhead_ns() as f64) / 1_000_000.0,
                            "straggler_skew_ms": (e.total_straggler_skew_ns() as f64) / 1_000_000.0,
                            "avg_barrier_us": (e.total_barrier_overhead_ns() as f64) / (calls as f64 * 1_000.0),
                            "avg_straggler_us": (e.total_straggler_skew_ns() as f64) / (calls as f64 * 1_000.0),
                            "parallel_efficiency_pct": parallel_efficiency_pct,
                        })
                    })
                    .collect();
                let total_ms = (total_ns as f64) / 1_000_000.0;
                let wall_ms = (report.wall_ns() as f64) / 1_000_000.0;
                let cpu_ms = (report.cpu_ns() as f64) / 1_000_000.0;
                let unrouted_wall_ms = (wall_ms - total_ms).max(0.0);
                let unrouted_wall_pct = if wall_ms > 0.0 {
                    (unrouted_wall_ms / wall_ms) * 100.0
                } else {
                    0.0
                };
                let logical_cores = report.logical_cores();
                let simd_tier = format!("{:?}", report.simd_tier());
                let effective_cores = if report.wall_ns() == 0 {
                    0.0
                } else {
                    (report.cpu_ns() as f64) / (report.wall_ns() as f64)
                };
                let core_utilization_pct = if logical_cores == 0 {
                    0.0
                } else {
                    (effective_cores / (logical_cores as f64)) * 100.0
                };
                let (alloc_calls, alloc_bytes, dealloc_calls, dealloc_bytes) =
                    CountingAlloc::snapshot();
                let alloc_buckets: Vec<serde_json::Value> = crate::vo::counting_alloc::ALLOC_BUCKET_LABELS
                    .iter()
                    .zip(CountingAlloc::snapshot_buckets().iter())
                    .map(|(&label, &(calls, bytes))| {
                        serde_json::json!({
                            "bucket": label,
                            "calls": calls,
                            "bytes": bytes,
                            "mb": (bytes as f64) / (1024.0 * 1024.0),
                        })
                    })
                    .collect();
                Json(serde_json::json!({
                    "enabled": true,
                    "simd_tier": simd_tier,
                    "total_calls": total_calls,
                    "total_ms": total_ms,
                    "total_worker_compute_ms": (total_worker_compute_ns as f64) / 1_000_000.0,
                    "total_barrier_overhead_ms": (total_barrier_overhead_ns as f64) / 1_000_000.0,
                    "total_straggler_skew_ms": (total_straggler_skew_ns as f64) / 1_000_000.0,
                    "unrouted_wall_ms": unrouted_wall_ms,
                    "unrouted_wall_pct": unrouted_wall_pct,
                    "alloc_calls": alloc_calls,
                    "alloc_bytes": alloc_bytes,
                    "alloc_mb": (alloc_bytes as f64) / (1024.0 * 1024.0),
                    "dealloc_calls": dealloc_calls,
                    "net_alloc_bytes": alloc_bytes.saturating_sub(dealloc_bytes),
                    "alloc_buckets": alloc_buckets,
                    "total_waste_events": total_waste_events,
                    "wall_ms": wall_ms,
                    "cpu_ms": cpu_ms,
                    "logical_cores": logical_cores,
                    "effective_cores": effective_cores,
                    "core_utilization_pct": core_utilization_pct,
                    "entries": serialized
                }))
            }
            None => Json(serde_json::json!({
                "enabled": false,
                "total_calls": 0,
                "total_ms": 0.0,
                "total_worker_compute_ms": 0.0,
                "total_barrier_overhead_ms": 0.0,
                "total_straggler_skew_ms": 0.0,
                "unrouted_wall_ms": 0.0,
                "unrouted_wall_pct": 0.0,
                "total_waste_events": 0,
                "wall_ms": 0.0,
                "cpu_ms": 0.0,
                "logical_cores": 0,
                "effective_cores": 0.0,
                "core_utilization_pct": 0.0,
                "entries": []
            })),
        }
    }

    async fn handle_bench_reset<M, T, W>(
        State(state): State<Arc<AppState<M, T, W>>>,
    ) -> Json<serde_json::Value>
    where
        M: InferenceModel,
        T: Throttle,
        W: WorkloadExecutor,
    {
        state.reset_bench();
        CountingAlloc::reset();
        Json(serde_json::json!({ "reset": true }))
    }

    async fn handle_chat_completions<M, T, W>(
        State(state): State<Arc<AppState<M, T, W>>>,
        Json(req): Json<ChatCompletionRequest>,
    ) -> DaemonResult<Response>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        W: WorkloadExecutor + 'static,
    {
        let model_id = state
            .model()
            .model_id(ModelIdInferenceModelRequest::new())
            .map_err(|e| DaemonError::Internal(e.to_string()))?
            .id()
            .to_string();
        Self::validate_requested_model(req.model(), &model_id)?;
        if req.messages().is_empty() {
            return Err(DaemonError::InvalidRequest(
                "messages array must not be empty".into(),
            ));
        }
        Self::validate_sampling(req.temperature(), req.top_k(), req.top_p(), req.repetition_penalty())?;

        if req.stream() {
            return Self::handle_chat_stream(state, req).await;
        }

        if !state.throttle().try_acquire() {
            return Err(DaemonError::AtCapacity(state.throttle().capacity()));
        }
        let permit = ThrottleGuard(Arc::clone(&state));

        let (owned_messages, images) = Self::collect_messages_and_images(&req)?;
        let prompt_tokens: usize = owned_messages
            .iter()
            .map(|(_, c)| Self::count_tokens(&state, c))
            .sum();

        let (tool_xml, tool_required) = Self::build_tool_flags(&req);
        let config = ModelCompletionConfig::try_new(
            req.temperature(),
            req.max_tokens().max(1),
            req.top_k().unwrap_or(40),
            req.top_p().unwrap_or(0.9),
            req.repetition_penalty().unwrap_or(1.0),
            Self::build_deadline(state.request_timeout()),
            state.spec_ngram(),
            tool_xml,
            tool_required,
        )
        .map_err(DaemonError::InvalidRequest)?;
        let (output, completion_tokens) = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let messages: Vec<(&str, &str)> = owned_messages
                .iter()
                .map(|(r, c)| (r.as_str(), c.as_str()))
                .collect();
            let image_slices: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
            let start = Instant::now();
            let (tok_tx, _tok_rx) = std::sync::mpsc::channel();
            let output = state
                .model()
                .complete_turn_multimodal_stream(
                    CompleteTurnMultimodalStreamInferenceModelRequest::new(
                        &messages, &image_slices, config, tok_tx,
                    ),
                )
                .map_err(|e| DaemonError::GenerationFailed(anyhow::Error::new(e)))?
                .text()
                .to_owned();
            let elapsed = start.elapsed();
            let completion_tokens = Self::count_tokens(&state, &output);
            log::info!(
                "Generated {} tokens in {:.2}s ({:.1} tok/s)",
                completion_tokens,
                elapsed.as_secs_f64(),
                completion_tokens as f64 / elapsed.as_secs_f64().max(1e-9)
            );
            Ok::<_, DaemonError>((output, completion_tokens))
        })
        .await
        .map_err(|e| DaemonError::Internal(format!("task join error: {}", e)))??;

        let (parsed_calls, clean_content) = if req.tools().as_ref().is_some_and(|t| !t.is_empty()) {
            Self::extract_tool_calls(&output)
        } else {
            (Vec::new(), output.clone())
        };
        let (message_json, finish_reason) = if parsed_calls.is_empty() {
            (
                serde_json::json!({"role": "assistant", "content": clean_content}),
                "stop",
            )
        } else {
            (
                serde_json::json!({
                    "role": "assistant",
                    "content": if clean_content.is_empty() { serde_json::Value::Null } else { serde_json::Value::String(clean_content) },
                    "tool_calls": parsed_calls
                }),
                "tool_calls",
            )
        };

        let body = serde_json::json!({
            "id": Self::build_completion_id(),
            "object": "chat.completion",
            "created": chrono::Utc::now().timestamp(),
            "model": model_id,
            "choices": [{"index": 0, "message": message_json, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens}
        });
        Ok(Json(body).into_response())
    }

    async fn handle_chat_stream<M, T, W>(
        state: Arc<AppState<M, T, W>>,
        req: ChatCompletionRequest,
    ) -> DaemonResult<Response>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        W: WorkloadExecutor + 'static,
    {
        if !state.throttle().try_acquire() {
            return Err(DaemonError::AtCapacity(state.throttle().capacity()));
        }
        let permit = ThrottleGuard(Arc::clone(&state));

        let (owned_messages, images) = Self::collect_messages_and_images(&req)?;
        let prompt_tokens: usize = owned_messages
            .iter()
            .map(|(_, c)| Self::count_tokens(&state, c))
            .sum();
        let (tool_xml, tool_required) = Self::build_tool_flags(&req);
        let config = ModelCompletionConfig::try_new(
            req.temperature(),
            req.max_tokens().max(1),
            req.top_k().unwrap_or(40),
            req.top_p().unwrap_or(0.9),
            req.repetition_penalty().unwrap_or(1.0),
            Self::build_deadline(state.request_timeout()),
            state.spec_ngram(),
            tool_xml,
            tool_required,
        )
        .map_err(DaemonError::InvalidRequest)?;
        let model_id = state
            .model()
            .model_id(ModelIdInferenceModelRequest::new())
            .map_err(|e| DaemonError::Internal(e.to_string()))?
            .id()
            .to_string();
        let completion_id = Self::build_completion_id();
        let created = chrono::Utc::now().timestamp();
        let has_tools = req.tools().as_ref().is_some_and(|t| !t.is_empty());

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);

        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let messages: Vec<(&str, &str)> = owned_messages
                .iter()
                .map(|(r, c)| (r.as_str(), c.as_str()))
                .collect();

            let mut generated_ids: Vec<u32> = Vec::new();
            let mut emitted_len = 0usize;
            let mut sent_role = false;
            let start = Instant::now();

            let (tok_tx, tok_rx) = std::sync::mpsc::channel::<u32>();
            let res = std::thread::scope(|s| {
                let gen_ids_ref = &mut generated_ids;
                let tx_ref = &tx;
                let cancel_ref = &cancel_worker;
                let state_ref = &state;
                let mid_ref = &model_id;
                let cid_ref = &completion_id;
                s.spawn(move || {
                    while let Ok(tok) = tok_rx.recv() {
                        if cancel_ref.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        gen_ids_ref.push(tok);
                        if !has_tools {
                            if let Ok(decoded) = state_ref
                                .model()
                                .decode(DecodeInferenceModelRequest::new(gen_ids_ref))
                                .map(|r| r.text().to_owned())
                            {
                                if decoded.len() > emitted_len {
                                    let delta = &decoded[emitted_len..];
                                    if !delta.contains('\u{FFFD}') {
                                        let delta_obj = if !sent_role {
                                            sent_role = true;
                                            serde_json::json!({"role": "assistant", "content": delta})
                                        } else {
                                            serde_json::json!({"content": delta})
                                        };
                                        let chunk = serde_json::json!({
                                            "id": cid_ref, "object": "chat.completion.chunk",
                                            "created": created, "model": mid_ref,
                                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": serde_json::Value::Null}],
                                        });
                                        if tx_ref.send(format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap_or_default())).is_err() {
                                            break;
                                        }
                                        emitted_len = decoded.len();
                                    }
                                }
                            }
                        }
                    }
                });
                let image_slices: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
                state.model().complete_turn_multimodal_stream(
                    CompleteTurnMultimodalStreamInferenceModelRequest::new(
                        &messages, &image_slices, config, tok_tx,
                    ),
                )
            });

            if cancel_worker.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }

            match res {
                Ok(resp) => {
                    let elapsed = start.elapsed();
                    let output = resp.text();
                    let completion_tokens = generated_ids.len().max(Self::count_tokens(&state, &output));
                    if has_tools {
                        let (parsed_calls, clean_content) = Self::extract_tool_calls(&output);
                        let n_calls = parsed_calls.len();
                        let content_chars = clean_content.len();
                        let (delta_json, finish_reason) = if parsed_calls.is_empty() {
                            (serde_json::json!({"role": "assistant", "content": clean_content}), "stop")
                        } else {
                            let indexed_calls: Vec<serde_json::Value> = parsed_calls
                                .into_iter()
                                .enumerate()
                                .map(|(i, mut c)| {
                                    if let Some(obj) = c.as_object_mut() {
                                        obj.insert("index".into(), serde_json::json!(i));
                                    }
                                    c
                                })
                                .collect();
                            (
                                serde_json::json!({
                                    "role": "assistant",
                                    "content": if clean_content.is_empty() { serde_json::Value::Null } else { serde_json::Value::String(clean_content) },
                                    "tool_calls": indexed_calls
                                }),
                                "tool_calls",
                            )
                        };
                        log::info!(
                            "Generated (stream) {} tokens in {:.2}s ({:.1} tok/s) finish_reason={} tool_calls={} content_chars={}",
                            completion_tokens,
                            elapsed.as_secs_f64(),
                            completion_tokens as f64 / elapsed.as_secs_f64().max(1e-9),
                            finish_reason,
                            n_calls,
                            content_chars
                        );
                        let chunk = serde_json::json!({
                            "id": completion_id, "object": "chat.completion.chunk",
                            "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": delta_json, "finish_reason": finish_reason}],
                            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens}
                        });
                        let _ = tx.send(format!("data: {}\n\ndata: [DONE]\n\n", serde_json::to_string(&chunk).unwrap_or_default()));
                    } else {
                        log::info!(
                            "Generated (stream) {} tokens in {:.2}s ({:.1} tok/s) finish_reason=stop content_chars={}",
                            completion_tokens,
                            elapsed.as_secs_f64(),
                            completion_tokens as f64 / elapsed.as_secs_f64().max(1e-9),
                            output.len()
                        );
                        if output.len() > emitted_len {
                            let rem = &output[emitted_len..];
                            let delta_obj = if !sent_role {
                                serde_json::json!({"role": "assistant", "content": rem})
                            } else {
                                serde_json::json!({"content": rem})
                            };
                            let chunk = serde_json::json!({
                                "id": completion_id, "object": "chat.completion.chunk",
                                "created": created, "model": model_id,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": serde_json::Value::Null}],
                            });
                            let _ = tx.send(format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap_or_default()));
                        }
                        let final_chunk = serde_json::json!({
                            "id": completion_id, "object": "chat.completion.chunk",
                            "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens}
                        });
                        let _ = tx.send(format!("data: {}\n\ndata: [DONE]\n\n", serde_json::to_string(&final_chunk).unwrap_or_default()));
                    }
                }
                Err(e) => {
                    log::error!(
                        "Stream generation failed after {:.2}s: {}",
                        start.elapsed().as_secs_f64(),
                        e
                    );
                    let err_chunk = serde_json::json!({"error": {"message": e.to_string(), "type": "server_error"}});
                    let _ = tx.send(format!("data: {}\n\ndata: [DONE]\n\n", serde_json::to_string(&err_chunk).unwrap_or_default()));
                }
            }
        });

        struct CancelGuard(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for CancelGuard {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Release);
            }
        }

        let stream = futures_util::stream::unfold(
            (rx, CancelGuard(cancel)),
            |(mut rx, guard)| async move {
                rx.recv().await.map(|s| {
                    (Ok::<_, std::convert::Infallible>(axum::body::Bytes::from(s)), (rx, guard))
                })
            },
        );

        Ok((
            [
                (header::CONTENT_TYPE, "text/event-stream"),
                (header::CACHE_CONTROL, "no-cache"),
            ],
            axum::body::Body::from_stream(stream),
        )
            .into_response())
    }

    async fn handle_completions<M, T, W>(
        State(state): State<Arc<AppState<M, T, W>>>,
        Json(req): Json<CompletionRequest>,
    ) -> DaemonResult<Json<serde_json::Value>>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        W: WorkloadExecutor + 'static,
    {
        let model_id = state
            .model()
            .model_id(ModelIdInferenceModelRequest::new())
            .map_err(|e| DaemonError::Internal(e.to_string()))?
            .id()
            .to_string();
        Self::validate_requested_model(req.model(), &model_id)?;
        if req.prompt().is_empty() {
            return Err(DaemonError::InvalidRequest(
                "prompt must not be empty".into(),
            ));
        }
        Self::validate_temperature(req.temperature())?;

        if !state.throttle().try_acquire() {
            return Err(DaemonError::AtCapacity(state.throttle().capacity()));
        }
        let permit = ThrottleGuard(Arc::clone(&state));

        let prompt_tokens = Self::count_tokens(&state, &req.prompt());
        let config = ModelCompletionConfig::try_new(
            req.temperature(),
            req.max_tokens().max(1),
            req.top_k().unwrap_or(40),
            req.top_p().unwrap_or(0.9),
            req.repetition_penalty().unwrap_or(1.0),
            Self::build_deadline(state.request_timeout()),
            state.spec_ngram(),
            false,
            false,
        )
        .map_err(DaemonError::InvalidRequest)?;
        let prompt = req.into_prompt();

        let (text, completion_tokens) = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let start = Instant::now();
            let text = state
                .model()
                .complete(CompleteInferenceModelRequest::new(&prompt, config))
                .map_err(|e| DaemonError::GenerationFailed(anyhow::Error::new(e)))?
                .text()
                .to_owned();
            let elapsed = start.elapsed();
            let completion_tokens = Self::count_tokens(&state, &text);
            log::info!(
                "Generated (raw) {} tokens in {:.2}s ({:.1} tok/s)",
                completion_tokens,
                elapsed.as_secs_f64(),
                completion_tokens as f64 / elapsed.as_secs_f64().max(1e-9)
            );
            Ok::<_, DaemonError>((text, completion_tokens))
        })
        .await
        .map_err(|e| DaemonError::Internal(format!("task join error: {}", e)))??;

        Ok(Json(serde_json::json!({
            "id": format!("cmpl-{}", uuid::Uuid::new_v4().simple()),
            "object": "text_completion",
            "created": chrono::Utc::now().timestamp(),
            "model": model_id,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens}
        })))
    }

    async fn handle_embeddings<M, T, W>(
        State(state): State<Arc<AppState<M, T, W>>>,
        Json(req): Json<EmbeddingsRequest>,
    ) -> DaemonResult<Json<serde_json::Value>>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        W: WorkloadExecutor + 'static,
    {
        let model_id = state
            .model()
            .model_id(ModelIdInferenceModelRequest::new())
            .map_err(|e| DaemonError::Internal(e.to_string()))?
            .id()
            .to_string();
        Self::validate_requested_model(&req.model, &model_id)?;
        let inputs = req.input.into_vec();
        if inputs.is_empty() {
            return Err(DaemonError::InvalidRequest(
                "input must not be empty".into(),
            ));
        }

        let mut all_token_ids: Vec<Vec<u32>> = Vec::with_capacity(inputs.len());
        let mut total_tokens: usize = 0;
        for text in &inputs {
            let ids = state
                .model()
                .encode(EncodeInferenceModelRequest::new(text))
                .map_err(|e| DaemonError::InvalidRequest(format!("tokenization failed: {}", e)))?
                .tokens()
                .to_vec();
            total_tokens += ids.len();
            all_token_ids.push(ids);
        }

        if !state.throttle().try_acquire() {
            return Err(DaemonError::AtCapacity(state.throttle().capacity()));
        }
        let permit = ThrottleGuard(Arc::clone(&state));

        let data: Vec<(usize, Vec<f32>)> = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let start = Instant::now();
            let mut results = Vec::with_capacity(all_token_ids.len());
            for (i, ids) in all_token_ids.iter().enumerate() {
                let mut vec = state
                    .model()
                    .embed(EmbedInferenceModelRequest::new(ids, PoolingMode::Mean))
                    .map_err(|e| DaemonError::GenerationFailed(anyhow::Error::new(e).context("embedding failed")))?
                    .embedding()
                    .to_vec();
                l2_normalize(&mut vec);
                results.push((i, vec));
            }
            log::info!(
                "Embedded {} input(s) ({} tokens) in {:.2}s",
                results.len(),
                all_token_ids.iter().map(|v| v.len()).sum::<usize>(),
                start.elapsed().as_secs_f64()
            );
            Ok::<_, DaemonError>(results)
        })
        .await
        .map_err(|e| DaemonError::Internal(format!("task join error: {}", e)))??;

        Ok(Json(serde_json::json!({
            "object": "list",
            "data": data.into_iter().map(|(index, embedding)| serde_json::json!({
                "object": "embedding", "index": index, "embedding": embedding
            })).collect::<Vec<_>>(),
            "model": model_id,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens}
        })))
    }

    // ── Helpers ───────────────────────────────────────────────────────────────────

    fn validate_requested_model(requested: &str, active: &str) -> DaemonResult<()> {
        let requested = requested.trim();
        if !requested.is_empty() && requested != active {
            return Err(DaemonError::ModelNotFound {
                requested: requested.to_string(),
                active: active.to_string(),
            });
        }
        Ok(())
    }

    fn validate_sampling(
        temperature: f32,
        top_k: Option<usize>,
        top_p: Option<f32>,
        repetition_penalty: Option<f32>,
    ) -> DaemonResult<()> {
        Self::validate_temperature(temperature)?;
        if let Some(k) = top_k {
            if k == 0 {
                return Err(DaemonError::InvalidRequest(
                    "top_k must be > 0".into(),
                ));
            }
        }
        if let Some(p) = top_p {
            if !(0.0..=1.0).contains(&p) || p == 0.0 {
                return Err(DaemonError::InvalidRequest(format!(
                    "top_p must be in (0.0, 1.0], got {}",
                    p
                )));
            }
        }
        if let Some(rp) = repetition_penalty {
            if rp <= 0.0 {
                return Err(DaemonError::InvalidRequest(format!(
                    "repetition_penalty must be > 0.0, got {}",
                    rp
                )));
            }
        }
        Ok(())
    }

    fn validate_temperature(temperature: f32) -> DaemonResult<()> {
        if temperature < 0.0 {
            return Err(DaemonError::InvalidRequest(format!(
                "temperature must be >= 0.0, got {}",
                temperature
            )));
        }
        Ok(())
    }

    fn build_deadline(timeout: Option<Duration>) -> Option<Instant> {
        timeout.map(|d| Instant::now() + d)
    }

    fn count_tokens<M: InferenceModel, T: Throttle, W: WorkloadExecutor>(state: &AppState<M, T, W>, text: &str) -> usize {
        state
            .model()
            .encode(EncodeInferenceModelRequest::new(text))
            .map(|r| r.tokens().len())
            .unwrap_or(0)
    }

    fn decode_image_url(url: &str) -> DaemonResult<Vec<u8>> {
        use base64::Engine as _;
        if let Some(rest) = url.strip_prefix("data:") {
            let (_meta, b64) = rest
                .split_once(";base64,")
                .ok_or_else(|| DaemonError::InvalidRequest("data: image URL must use ;base64,".into()))?;
            base64::engine::general_purpose::STANDARD
                .decode(b64.trim())
                .map_err(|e| DaemonError::InvalidRequest(format!("invalid base64 image data: {}", e)))
        } else if let Some(path) = url.strip_prefix("file://") {
            std::fs::read(path)
                .map_err(|e| DaemonError::InvalidRequest(format!("failed to read image '{}': {}", path, e)))
        } else {
            Err(DaemonError::InvalidRequest(format!(
                "unsupported image_url scheme (expected data:image/...;base64,... or file://): {}",
                url
            )))
        }
    }

    fn build_tool_flags(req: &ChatCompletionRequest) -> (bool, bool) {
        let has_tools = req.tools().as_ref().is_some_and(|t| !t.is_empty());
        if !has_tools {
            return (false, false);
        }
        match req.tool_choice().as_ref() {
            Some(v) if v.as_str() == Some("none") => (false, false),
            Some(v) if v.as_str() == Some("required") => (true, true),
            Some(v) if v.get("function").is_some() => (true, true),
            _ => (true, false),
        }
    }

    fn format_tools_prompt(tools: &[serde_json::Value], tool_choice: Option<&serde_json::Value>) -> String {
        let mut out = String::from(
            "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>",
        );
        for t in tools {
            let func = t.get("function").unwrap_or(t);
            let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if name.is_empty() {
                continue;
            }
            let desc = func.get("description").and_then(|v| v.as_str()).unwrap_or("").trim();
            let params = func.get("parameters").cloned().unwrap_or_else(|| serde_json::json!({}));
            out.push_str(&format!("\n<function>\n<name>{name}</name>"));
            if !desc.is_empty() {
                out.push_str(&format!("\n<description>{desc}</description>"));
            }
            out.push_str("\n<parameters>");
            if let Some(props) = params.get("properties").and_then(|v| v.as_object()) {
                for (pname, pfields) in props {
                    out.push_str(&format!("\n<parameter>\n<name>{pname}</name>"));
                    if let Some(ptype) = pfields.get("type").and_then(|v| v.as_str()) {
                        out.push_str(&format!("\n<type>{ptype}</type>"));
                    }
                    if let Some(pdesc) = pfields.get("description").and_then(|v| v.as_str()) {
                        out.push_str(&format!("\n<description>{}</description>", pdesc.trim()));
                    }
                    out.push_str("\n</parameter>");
                }
            }
            if let Some(req) = params.get("required") {
                out.push_str(&format!("\n<required>{req}</required>"));
            }
            out.push_str("\n</parameters>\n</function>");
        }
        out.push_str(
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- When an action requires a tool, emit the <tool_call> block directly — never just say you will run it without emitting <tool_call>\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>",
        );
        if let Some(choice) = tool_choice {
            if choice.as_str() == Some("required") {
                out.push_str("\n\nYou MUST call one of the provided functions using <tool_call>...</tool_call>.");
            } else if let Some(name) = choice
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
            {
                out.push_str(&format!(
                    "\n\nYou MUST call the function `{name}` using <tool_call>...</tool_call>."
                ));
            }
        }
        out
    }

    fn push_tool_call_if_valid(calls: &mut Vec<serde_json::Value>, raw: &str, require_args: bool) -> bool {
        let trimmed = raw.trim();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            let Some(name) = val.get("name").and_then(|v| v.as_str()) else {
                return false;
            };
            if require_args && val.get("arguments").is_none() {
                return false;
            }
            let args = val.get("arguments").cloned().unwrap_or_else(|| serde_json::json!({}));
            let args_str = match args {
                serde_json::Value::String(s) => s,
                other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".into()),
            };
            calls.push(serde_json::json!({
                "id": format!("call_{}", uuid::Uuid::new_v4().simple()),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args_str
                }
            }));
            return true;
        }

        // Handle Nemotron / Qwen3 XML-style: <function=NAME><parameter=KEY>VAL</parameter></function>
        if let Some(fn_start) = trimmed.find("<function=") {
            let after_fn = &trimmed[fn_start + "<function=".len()..];
            if let Some(gt) = after_fn.find('>') {
                let name = after_fn[..gt].trim();
                let body_end = after_fn.find("</function>").unwrap_or(after_fn.len());
                let mut body = &after_fn[gt + 1..body_end];
                let mut args_map = serde_json::Map::new();
                while let Some(p_start) = body.find("<parameter=") {
                    let after_p = &body[p_start + "<parameter=".len()..];
                    let Some(p_gt) = after_p.find('>') else { break; };
                    let key = after_p[..p_gt].trim();
                    let val_area = &after_p[p_gt + 1..];
                    let Some(p_end) = val_area.find("</parameter>") else { break; };
                    let val_str = val_area[..p_end].trim();
                    let parsed_val = serde_json::from_str::<serde_json::Value>(val_str)
                        .unwrap_or_else(|_| serde_json::Value::String(val_str.to_string()));
                    args_map.insert(key.to_string(), parsed_val);
                    body = &val_area[p_end + "</parameter>".len()..];
                }
                if !name.is_empty() {
                    calls.push(serde_json::json!({
                        "id": format!("call_{}", uuid::Uuid::new_v4().simple()),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": serde_json::to_string(&args_map).unwrap_or_else(|_| "{}".into())
                        }
                    }));
                    return true;
                }
            }
        }
        false
    }

    /// Render one OpenAI `tool_calls` entry in the XML layout requested by
    /// [`Self::format_tools_prompt`]: `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>\n`.
    fn render_tool_call_xml(tc: &serde_json::Value) -> Option<String> {
        let func = tc.get("function").unwrap_or(tc);
        let name = func.get("name").and_then(|v| v.as_str()).filter(|n| !n.is_empty())?;
        let args = match func.get("arguments") {
            Some(serde_json::Value::String(s)) if s.trim().is_empty() => serde_json::Map::new(),
            Some(serde_json::Value::String(s)) => match serde_json::from_str::<serde_json::Value>(s) {
                Ok(serde_json::Value::Object(map)) => map,
                _ => {
                    log::warn!("tool call '{name}' has non-object arguments; rendering without parameters");
                    serde_json::Map::new()
                }
            },
            Some(serde_json::Value::Object(map)) => map.clone(),
            _ => serde_json::Map::new(),
        };
        let mut out = format!("<tool_call>\n<function={name}>\n");
        for (key, value) in &args {
            let rendered = match value {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            out.push_str(&format!("<parameter={key}>\n{rendered}\n</parameter>\n"));
        }
        out.push_str("</function>\n</tool_call>\n");
        Some(out)
    }

    fn extract_tool_calls(output: &str) -> (Vec<serde_json::Value>, String) {
        let mut calls = Vec::new();
        let mut remaining = output.to_string();

        while let Some(start) = remaining.find("<tool_call>") {
            let after_start = &remaining[start + "<tool_call>".len()..];
            let Some(end_rel) = after_start.find("</tool_call>") else {
                break;
            };
            Self::push_tool_call_if_valid(&mut calls, &after_start[..end_rel], false);
            let end_abs = start + "<tool_call>".len() + end_rel + "</tool_call>".len();
            remaining.replace_range(start..end_abs, "");
        }

        // A trailing call whose closing tag was cut off by end-of-turn is still a
        // complete call when its body parses; accept it rather than dropping it.
        if let Some(start) = remaining.find("<tool_call>") {
            let body = remaining[start + "<tool_call>".len()..].to_string();
            if Self::push_tool_call_if_valid(&mut calls, &body, false) {
                remaining.truncate(start);
            }
        }

        // Also accept bare `<function=NAME>...</function>` (optionally followed by
        // `</tool_call>`) when the model or tokenizer omitted the opening `<tool_call>` tag.
        while let Some(start) = remaining.find("<function=") {
            let after_start = &remaining[start..];
            let Some(fn_end_rel) = after_start.find("</function>") else {
                break;
            };
            let fn_end_abs = start + fn_end_rel + "</function>".len();
            if !Self::push_tool_call_if_valid(&mut calls, &remaining[start..fn_end_abs], false) {
                break;
            }
            let mut remove_end = fn_end_abs;
            let tail = &remaining[fn_end_abs..];
            let ws_len = tail.len() - tail.trim_start().len();
            if tail[ws_len..].starts_with("</tool_call>") {
                remove_end = fn_end_abs + ws_len + "</tool_call>".len();
            }
            remaining.replace_range(start..remove_end, "");
        }

        if calls.is_empty() {
            // Also extract fenced ```json ... ``` or ``` ... ``` tool-call blocks even when preceded by prose.
            let mut search_from = 0;
            while let Some(rel_start) = remaining[search_from..].find("```") {
                let start = search_from + rel_start;
                let after_ticks = &remaining[start + 3..];
                let body_offset = after_ticks.find('\n').map(|n| n + 1).unwrap_or(0);
                let body = &after_ticks[body_offset..];
                let Some(end_rel) = body.find("```") else {
                    break;
                };
                if Self::push_tool_call_if_valid(&mut calls, &body[..end_rel], true) {
                    let end_abs = start + 3 + body_offset + end_rel + 3;
                    remaining.replace_range(start..end_abs, "");
                    search_from = start;
                } else {
                    search_from = start + 3 + body_offset + end_rel + 3;
                }
            }
        }

        if calls.is_empty() {
            let trimmed = output.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') && Self::push_tool_call_if_valid(&mut calls, trimmed, true) {
                return (calls, String::new());
            }
        }

        (calls, remaining.trim().to_string())
    }

    fn collect_messages_and_images(
        req: &ChatCompletionRequest,
    ) -> DaemonResult<(Vec<(String, String)>, Vec<Vec<u8>>)> {
        let mut messages: Vec<(String, String)> = Vec::new();
        let mut images = Vec::new();
        let tools_none = req
            .tool_choice()
            .and_then(|v| v.as_str())
            .is_some_and(|s| s == "none");
        let tools_prompt = if !tools_none {
            req.tools()
                .filter(|t| !t.is_empty())
                .map(|t| Self::format_tools_prompt(t, req.tool_choice()))
        } else {
            None
        };

        let mut prev_was_tool = false;
        for m in req.messages() {
            let role = match m.role() {
                "system" | "user" | "assistant" => m.role().to_string(),
                "tool" => "user".to_string(),
                _ => continue,
            };
            let mut text = match m.content() {
                None => String::new(),
                Some(ChatContent::Text(s)) => s.clone(),
                Some(ChatContent::Parts(parts)) => {
                    let mut combined = String::new();
                    for part in parts {
                        match part {
                            ContentPart::Text { text } => {
                                if !combined.is_empty() {
                                    combined.push('\n');
                                }
                                combined.push_str(text);
                            }
                            ContentPart::ImageUrl { image_url } => {
                                images.push(Self::decode_image_url(&image_url.url())?);
                                if !combined.is_empty() {
                                    combined.push('\n');
                                }
                                combined.push_str("<image>");
                            }
                        }
                    }
                    combined
                }
            };
            if m.role() == "assistant" {
                let rendered: Vec<String> = m
                    .tool_calls()
                    .unwrap_or_default()
                    .iter()
                    .filter_map(Self::render_tool_call_xml)
                    .collect();
                if !rendered.is_empty() {
                    // Same layout the tools prompt instructs the model to emit, so the
                    // history never primes a second, conflicting tool-call syntax.
                    let mut turn = text.trim().to_string();
                    if !turn.is_empty() {
                        turn.push('\n');
                    }
                    turn.extend(rendered);
                    text = turn;
                }
            } else if m.role() == "tool" {
                let block = format!("<tool_response>\n{text}\n</tool_response>\n");
                if prev_was_tool {
                    if let Some((_, prev_text)) = messages.last_mut() {
                        prev_text.push_str(&block);
                        continue;
                    }
                }
                prev_was_tool = true;
                messages.push((role, block));
                continue;
            }
            prev_was_tool = false;
            messages.push((role, text));
        }

        if let Some(tp) = tools_prompt {
            if let Some((_, sys)) = messages.iter_mut().find(|(r, _)| r == "system") {
                sys.push_str(&tp);
            } else {
                messages.insert(0, ("system".to_string(), tp));
            }
        }
        Ok((messages, images))
    }


    fn build_completion_id() -> String {
        format!("chatcmpl-{}", uuid::Uuid::new_v4().simple())
    }
}

#[cfg(test)]
mod tool_tests {
    use super::*;

    #[test]
    fn test_extract_tool_calls_parses_tag_and_json_block() {
        let (calls, rest) = HttpRouter::extract_tool_calls(
            "Let me check.\n<tool_call>{\"name\":\"run_shell_command\",\"arguments\":{\"command\":\"pwd\"}}</tool_call>",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "run_shell_command");
        assert_eq!(rest, "Let me check.");

        let (calls2, rest2) = HttpRouter::extract_tool_calls(
            "```json\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"/tmp/a\"}}\n```",
        );
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0]["function"]["name"], "read_file");
        assert!(rest2.is_empty());
    }

    #[test]
    fn test_collect_messages_preserves_system_tool_and_tools_prompt() {
        let req = ChatCompletionRequest::from_parts(
            "test".into(),
            vec![
                ChatMessage::new("system".into(), Some(ChatContent::Text("You are helpful.".into())), None, None, None),
                ChatMessage::new("user".into(), Some(ChatContent::Text("hi".into())), None, None, None),
                ChatMessage::new("tool".into(), Some(ChatContent::Text("ok".into())), None, Some("call_1".into()), Some("ping".into())),
            ],
            64,
            0.1,
            None,
            None,
            None,
            false,
            Some(vec![serde_json::json!({
                "type": "function",
                "function": {"name": "ping", "description": "Ping", "parameters": {"type": "object"}}
            })]),
            None,
        );
        let (msgs, _) = HttpRouter::collect_messages_and_images(&req).unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].0, "system");
        assert!(msgs[0].1.contains("<tools>") && msgs[0].1.contains("ping"));
        assert_eq!(msgs[2].0, "user");
        assert_eq!(msgs[2].1, "<tool_response>\nok\n</tool_response>\n");
    }

    #[test]
    fn test_collect_messages_renders_history_in_template_tool_layout() {
        let tc = |id: &str, name: &str, args: &str| {
            serde_json::json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}})
        };
        let req = ChatCompletionRequest::from_parts(
            "test".into(),
            vec![
                ChatMessage::new("user".into(), Some(ChatContent::Text("status?".into())), None, None, None),
                ChatMessage::new(
                    "assistant".into(),
                    Some(ChatContent::Text("Checking. ".into())),
                    Some(vec![
                        tc("call_1", "git", r#"{"args":"status -s"}"#),
                        tc("call_2", "list_files", r#"{"path":"src","depth":2}"#),
                    ]),
                    None,
                    None,
                ),
                ChatMessage::new("tool".into(), Some(ChatContent::Text("?? a.rs".into())), None, Some("call_1".into()), Some("git".into())),
                ChatMessage::new("tool".into(), Some(ChatContent::Text("src/main.rs".into())), None, Some("call_2".into()), Some("list_files".into())),
                ChatMessage::new("user".into(), Some(ChatContent::Text("thanks".into())), None, None, None),
            ],
            64,
            0.1,
            None,
            None,
            None,
            false,
            None,
            None,
        );
        let (msgs, _) = HttpRouter::collect_messages_and_images(&req).unwrap();
        let roles: Vec<&str> = msgs.iter().map(|(r, _)| r.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "user", "user"]);
        assert_eq!(
            msgs[1].1,
            "Checking.\n<tool_call>\n<function=git>\n<parameter=args>\nstatus -s\n</parameter>\n</function>\n</tool_call>\n\
             <tool_call>\n<function=list_files>\n<parameter=depth>\n2\n</parameter>\n<parameter=path>\nsrc\n</parameter>\n</function>\n</tool_call>\n"
        );
        assert_eq!(
            msgs[2].1,
            "<tool_response>\n?? a.rs\n</tool_response>\n<tool_response>\nsrc/main.rs\n</tool_response>\n"
        );
        assert_eq!(msgs[3].1, "thanks");
    }

    #[test]
    fn test_extract_tool_calls_accepts_call_missing_closing_tag() {
        let (calls, rest) = HttpRouter::extract_tool_calls(
            "Let me look.\n<tool_call>\n<function=list_files>\n<parameter=path>\nsrc\n</parameter>\n</function>\n",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "list_files");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"path":"src"}"#);
        assert_eq!(rest, "Let me look.");

        let (none, kept) = HttpRouter::extract_tool_calls("Let me look.\n<tool_call>{\"na");
        assert!(none.is_empty());
        assert_eq!(kept, "Let me look.\n<tool_call>{\"na");
    }

    #[test]
    fn test_extract_tool_calls_accepts_bare_function_missing_opening_tool_call_tag() {
        let (calls, rest) = HttpRouter::extract_tool_calls(
            "<function=list_files>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "list_files");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"path":"."}"#);
        assert!(rest.is_empty(), "expected empty remainder, got {rest:?}");
    }

    #[test]
    fn test_build_tool_constraint_respects_tool_choice() {
        let make_req = |tools: Option<Vec<serde_json::Value>>, tool_choice: Option<serde_json::Value>| {
            ChatCompletionRequest::from_parts(
                "m".into(),
                vec![],
                64,
                0.0,
                None,
                None,
                None,
                false,
                tools,
                tool_choice,
            )
        };
        let tools = Some(vec![serde_json::json!({"type": "function", "function": {"name": "run_shell"}})]);

        assert_eq!(HttpRouter::build_tool_flags(&make_req(None, None)), (false, false));
        assert_eq!(
            HttpRouter::build_tool_flags(&make_req(tools.clone(), Some(serde_json::json!("none")))),
            (false, false)
        );
        assert_eq!(
            HttpRouter::build_tool_flags(&make_req(tools.clone(), Some(serde_json::json!("auto")))),
            (true, false)
        );
        assert_eq!(
            HttpRouter::build_tool_flags(&make_req(tools.clone(), Some(serde_json::json!("required")))),
            (true, true)
        );
        assert_eq!(
            HttpRouter::build_tool_flags(&make_req(
                tools,
                Some(serde_json::json!({"type": "function", "function": {"name": "run_shell"}})),
            )),
            (true, true)
        );
    }

    #[tokio::test]
    async fn test_validate_requested_model_rejects_mismatch_with_404() {
        let active = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M";
        assert!(HttpRouter::validate_requested_model("", active).is_ok());
        assert!(HttpRouter::validate_requested_model("  ", active).is_ok());
        assert!(HttpRouter::validate_requested_model(active, active).is_ok());

        let err = HttpRouter::validate_requested_model("qwen4-35b-a3b-q4_k_m", active).unwrap_err();
        let resp = axum::response::IntoResponse::into_response(err);
        assert_eq!(resp.status(), axum::http::StatusCode::NOT_FOUND);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["type"], "invalid_request_error");
        assert_eq!(json["error"]["code"], "model_not_found");
        let msg = json["error"]["message"].as_str().unwrap();
        assert!(msg.contains("qwen4-35b-a3b-q4_k_m"));
        assert!(msg.contains(active));
    }
}


