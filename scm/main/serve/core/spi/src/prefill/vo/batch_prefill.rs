use crate::prefill::traits::Prefill;
use infer_workload_engine_api::{PlanWorkloadEngineRequest, WorkloadDesc, WorkloadEngine};
use llmmodel_model::{KVCache, LlmModel, ModelError, ModelResult};
use swe_ml_tensor::Tensor;

/// Batch prefill — processes the entire prompt in one forward pass.
///
/// This is the default strategy. Computes all token positions in a
/// single matmul per layer, then populates the KV cache.
pub struct BatchPrefill;

impl Prefill for BatchPrefill {
    fn prefill(
        &self,
        model: &LlmModel,
        input_ids: &Tensor,
        cache: &mut KVCache,
    ) -> ModelResult<Tensor> {
        let seq_len = input_ids.shape().last().copied().unwrap_or(1).max(1);
        let d_model = model.config.dim.max(1);
        let spec = llmmodel_kernel::hardware_spec();
        let desc = WorkloadDesc::try_new(seq_len, d_model, d_model, 4, seq_len <= 4)
            .map_err(|e| ModelError::Model(e.to_string()))?;
        let _validated = llmmodel_kernel::workload_engine()
            .plan(PlanWorkloadEngineRequest::new(spec, desc))
            .map_err(|e| ModelError::Model(e.to_string()))?;
        model.forward_with_cache_pass(input_ids, cache)
    }

    fn describe(&self) -> &str {
        "Batch prefill (full prompt in one pass)"
    }
}
