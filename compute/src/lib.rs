//! # inference-compute
//!
//! Hardware-agnostic compute backend abstraction (CPU SIMD, Vulkan, Metal, CUDA) for matrix and activation kernels.

mod traits;
mod vo;

pub use traits::ComputeBackend;
pub use vo::{CpuBackend, VulkanBackend};

/// ```compile_fail
/// use inference_compute::traits::ComputeBackend;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}

/// ```compile_fail
/// use inference_compute::vo::CpuBackend;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}
