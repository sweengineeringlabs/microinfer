use llmodel_llmodel_lib::layers::PoolingStrategy;
use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
use infer_hardware_spi::SpiHardwareSvc;
use infer_workload_engine_api::{HardwareSpec, SimdTierCode, WorkloadEngineBuilder, WorkloadEngineSvc};
use infer_workload_engine_std::StdWorkloadEngineSvc;
use llmodel_llmodel_cpu_spi::SpiWorkloadClassifier;
use llmodel_llmodel_lib::kernel::{WorkloadBinding, WorkloadDispatcher};
use llmodel_llmodel_lib::loader::LoadedTokenizer;
use llmodel_llmodel_lib::model::{LanguageModel, LlmModel, OptProfile};
use llmodel_llmodel_lib::tokenizer::{Tokenizer, TokenizerResult};
use microinfer_generation_api::{CompletionParams, ToolCallConstraint};
use microinfer_generation_lib::{Generator, PrefixCacheEntry};
use microinfer_model_api::{
    CompleteInferenceModelRequest, CompleteInferenceModelResponse,
    CompleteStreamInferenceModelRequest, CompleteStreamInferenceModelResponse,
    CompleteTurnMultimodalStreamInferenceModelRequest,
    CompleteTurnMultimodalStreamInferenceModelResponse, CompleteTurnStreamInferenceModelRequest,
    CompleteTurnStreamInferenceModelResponse, DecodeInferenceModelRequest,
    DecodeInferenceModelResponse, EmbedInferenceModelRequest, EmbedInferenceModelResponse,
    EncodeInferenceModelRequest, EncodeInferenceModelResponse, InferenceModel,
    ModelCompletionConfig, ModelError, ModelIdInferenceModelRequest,
    ModelIdInferenceModelResponse, PoolingMode,
};
use microinfer_prefix_cache_api::PrefixCache;
use llmtensor_tensor_api::tensor_ops::{
    FromVecTensorOpsRequest, TensorOps, ToVecTensorOpsRequest,
};

type LoadedParts<Ten> = (
    LlmModel<Ten>,
    LoadedTokenizer,
    String,
    Option<String>,
    Option<u32>,
    Option<u32>,
    OptProfile,
);

/// Native Rust inference model implementation of [`InferenceModel`].
pub struct SpiInferenceModel<Ten: TensorOps, C: PrefixCache<PrefixCacheEntry<Ten>> + Clone> {
    model: LlmModel<Ten>,
    tokenizer: Box<dyn Tokenizer + Send + Sync>,
    model_id: String,
    chat_template: Option<String>,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    profile: OptProfile,
    prefix_cache: C,
    workload_binding: WorkloadBinding,
}

fn detect_hw_spec() -> HardwareSpec {
    let p = SpiHardwareSvc::builder(SpiHardwareSvc)
        .build()
        .probe_profile()
        .ok();
    if let Some(p) = p {
        let simd = if cfg!(target_arch = "x86_64") {
            if is_x86_feature_detected!("avx512f") {
                SimdTierCode::Avx512_512
            } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                SimdTierCode::Avx2
            } else {
                SimdTierCode::Scalar
            }
        } else {
            SimdTierCode::Scalar
        };
        let cores = p.physical_cores().max(1);
        if let Ok(spec) = HardwareSpec::try_new(
            cores,
            p.bw_saturated_threads().max(cores),
            simd,
            p.l1d_bytes(),
            p.l2_bytes(),
            p.cache_line_bytes(),
            p.spin_iters(),
            p.barrier_cost_ns(),
            p.huge_pages_supported(),
        ) {
            return spec;
        }
    }
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1);
    HardwareSpec::try_new(
        cores,
        cores,
        if cfg!(target_arch = "x86_64") {
            SimdTierCode::Avx2
        } else {
            SimdTierCode::Scalar
        },
        32 * 1024,
        512 * 1024,
        64,
        64,
        1500,
        false,
    )
    .expect("fallback HardwareSpec is valid")
}

impl<Ten: TensorOps, C: PrefixCache<PrefixCacheEntry<Ten>> + Clone> From<(LoadedParts<Ten>, C)> for SpiInferenceModel<Ten, C> {
    fn from(((model, tokenizer, model_id, chat_template, eos_token_id, bos_token_id, profile), cache): (LoadedParts<Ten>, C)) -> Self {
        let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
        let hw_spec = detect_hw_spec();
        let workload_binding = WorkloadDispatcher::bind_engine(engine, hw_spec);
        Self {
            model,
            tokenizer: Box::new(tokenizer),
            model_id,
            chat_template,
            eos_token_id,
            bos_token_id,
            profile,
            prefix_cache: cache,
            workload_binding,
        }
    }
}

impl<Ten: TensorOps, C: PrefixCache<PrefixCacheEntry<Ten>> + Clone> SpiInferenceModel<Ten, C> {
    fn with_workload_engine<R>(&self, f: impl FnOnce() -> R) -> R {
        WorkloadDispatcher::with_binding(&self.workload_binding, f)
    }
    fn generator(&self) -> Generator<'_, Ten, LlmModel<Ten>, Self, C> {
        let _ = self.profile;
        Generator::from_config(
            &self.model,
            self,
            self.model.output_weight().clone(),
            0.0,
            self.eos_token_id,
            self.bos_token_id,
            self.chat_template.clone(),
            Some(self.model.max_sequence_length()),
            Some(self.prefix_cache.clone()),
        )
    }

    fn to_params(cfg: &ModelCompletionConfig) -> CompletionParams {
        let constraint = if cfg.tool_xml() {
            ToolCallConstraint::try_new(true, cfg.tool_required()).ok()
        } else {
            None
        };
        CompletionParams::from_parts(
            cfg.temperature(),
            cfg.max_tokens(),
            Some(cfg.top_k()),
            Some(cfg.top_p()),
            Some(cfg.repetition_penalty()),
            cfg.deadline(),
            cfg.spec_ngram(),
            constraint,
        )
    }
}

impl<Ten: TensorOps, C: PrefixCache<PrefixCacheEntry<Ten>> + Clone> Tokenizer for SpiInferenceModel<Ten, C> {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.tokenizer.encode(text)
    }

    fn decode(&self, tokens: &[u32]) -> TokenizerResult<String> {
        self.tokenizer.decode(tokens)
    }

    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }
}

impl<Ten: TensorOps + 'static, C: PrefixCache<PrefixCacheEntry<Ten>> + Clone + 'static> InferenceModel for SpiInferenceModel<Ten, C> {
    fn model_id(
        &self,
        _req: ModelIdInferenceModelRequest,
    ) -> Result<ModelIdInferenceModelResponse, ModelError> {
        Ok(ModelIdInferenceModelResponse::new(self.model_id.clone()))
    }

    fn encode(
        &self,
        req: EncodeInferenceModelRequest<'_>,
    ) -> Result<EncodeInferenceModelResponse, ModelError> {
        let tokens = self
            .tokenizer
            .encode(req.text())
            .map_err(|e| ModelError::Tokenizer(e.to_string()))?;
        Ok(EncodeInferenceModelResponse::new(tokens))
    }

    fn decode(
        &self,
        req: DecodeInferenceModelRequest<'_>,
    ) -> Result<DecodeInferenceModelResponse, ModelError> {
        let text = self
            .tokenizer
            .decode(req.tokens())
            .map_err(|e| ModelError::Tokenizer(e.to_string()))?;
        Ok(DecodeInferenceModelResponse::new(text))
    }

    fn embed(
        &self,
        req: EmbedInferenceModelRequest<'_>,
    ) -> Result<EmbedInferenceModelResponse, ModelError> {
        let strategy = match req.pooling() {
            PoolingMode::Mean => PoolingStrategy::Mean,
            PoolingMode::Cls => PoolingStrategy::Cls,
        };
        let token_ids = req.token_ids();
        let seq_len = token_ids.len();
        let input_data: Vec<f32> = token_ids.iter().map(|&t| t as f32).collect();
        let input_tensor = self
            .model
            .output_weight()
            .from_vec(FromVecTensorOpsRequest::new(input_data, vec![1, seq_len]))
            .map_err(|e| ModelError::Execution(e.to_string()))?
            .tensor()
            .clone();
        self.with_workload_engine(|| {
            let out = self
                .model
                .embed(&input_tensor, strategy)
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            let out_vec = out
                .to_vec(ToVecTensorOpsRequest::new())
                .map_err(|e| ModelError::Execution(e.to_string()))?
                .values()
                .to_vec();
            Ok(EmbedInferenceModelResponse::new(out_vec))
        })
    }

    fn complete(
        &self,
        req: CompleteInferenceModelRequest<'_>,
    ) -> Result<CompleteInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let g = self.generator().configured(&params);
        self.with_workload_engine(|| {
            let text = g
                .generate(req.prompt(), params.max_tokens())
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            Ok(CompleteInferenceModelResponse::new(text))
        })
    }

    fn complete_stream(
        &self,
        req: CompleteStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let g = self.generator().configured(&params);
        let tx = req.token_tx();
        self.with_workload_engine(|| {
            let text = g
                .generate_stream(req.prompt(), params.max_tokens(), |tok| tx.send(tok).is_ok())
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            Ok(CompleteStreamInferenceModelResponse::new(text))
        })
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let g = self.generator().configured(&params);
        let tx = req.token_tx();
        self.with_workload_engine(|| {
            let text = g
                .generate_turn_stream(req.messages(), params.max_tokens(), |tok| {
                    tx.send(tok).is_ok()
                })
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            Ok(CompleteTurnStreamInferenceModelResponse::new(text))
        })
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let g = self.generator().configured(&params);
        let tx = req.token_tx();
        let imgs: Vec<Vec<u8>> = req.images().iter().map(|s| s.to_vec()).collect();
        self.with_workload_engine(|| {
            let text = g
                .generate_turn_multimodal_stream(
                    req.messages(),
                    &imgs,
                    params.max_tokens(),
                    |tok| tx.send(tok).is_ok(),
                )
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            Ok(CompleteTurnMultimodalStreamInferenceModelResponse::new(text))
        })
    }
}

