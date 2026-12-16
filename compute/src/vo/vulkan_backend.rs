use crate::traits::ComputeBackend;
use swe_ml_tensor::Tensor;

/// Vulkan compute backend — GPU acceleration via compute shaders.
///
/// Not yet implemented. When complete, will provide 10-50x speedup
/// for matmul-bound workloads on any GPU (NVIDIA, AMD, Intel).
pub struct VulkanBackend;

impl ComputeBackend for VulkanBackend {
    fn matmul(&self, _a: &Tensor, _b: &Tensor) -> Result<Tensor, String> {
        Err("Vulkan backend not yet implemented".into())
    }

    fn softmax(&self, _input: &Tensor) -> Result<Tensor, String> {
        Err("Vulkan backend not yet implemented".into())
    }

    fn gelu(&self, _input: &Tensor) -> Result<Tensor, String> {
        Err("Vulkan backend not yet implemented".into())
    }

    fn silu(&self, _input: &Tensor) -> Result<Tensor, String> {
        Err("Vulkan backend not yet implemented".into())
    }

    fn name(&self) -> &str {
        "vulkan"
    }

    fn is_available(&self) -> bool {
        false // Not yet implemented
    }
}
