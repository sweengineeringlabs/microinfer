use crate::traits::ComputeBackend;
use swe_ml_tensor::Tensor;

/// CPU compute backend — scalar + SIMD (AVX2/NEON).
///
/// This is the current default. Uses swe-ml-tensor's built-in
/// matmul, softmax, and activation functions.
pub struct CpuBackend;

impl ComputeBackend for CpuBackend {
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
        a.matmul(b).map_err(|e| e.to_string())
    }

    fn softmax(&self, input: &Tensor) -> Result<Tensor, String> {
        input.softmax(-1).map_err(|e| e.to_string())
    }

    fn gelu(&self, input: &Tensor) -> Result<Tensor, String> {
        Ok(input.gelu())
    }

    fn silu(&self, input: &Tensor) -> Result<Tensor, String> {
        Ok(input.silu())
    }

    fn name(&self) -> &str {
        if cfg!(target_feature = "avx2") {
            "cpu-avx2"
        } else if cfg!(target_arch = "aarch64") {
            "cpu-neon"
        } else {
            "cpu-scalar"
        }
    }

    fn is_available(&self) -> bool {
        true // CPU is always available
    }
}
