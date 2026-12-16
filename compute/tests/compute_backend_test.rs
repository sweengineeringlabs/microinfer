use inference_compute::{ComputeBackend, CpuBackend, VulkanBackend};
use swe_ml_tensor::Tensor;

#[test]
fn test_matmul_happy() {
    let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let b = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
    let c = CpuBackend.matmul(&a, &b).unwrap();
    assert_eq!(c.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn test_matmul_error() {
    let a = Tensor::zeros(vec![2, 3]);
    let b = Tensor::zeros(vec![4, 2]);
    assert!(CpuBackend.matmul(&a, &b).is_err());
    assert!(VulkanBackend.matmul(&a, &b).is_err());
}

#[test]
fn test_matmul_edge() {
    let a = Tensor::from_vec(vec![2.0f32], vec![1, 1]).unwrap();
    let b = Tensor::from_vec(vec![3.0f32], vec![1, 1]).unwrap();
    assert_eq!(CpuBackend.matmul(&a, &b).unwrap().to_vec(), vec![6.0]);
}

#[test]
fn test_softmax_happy() {
    let x = Tensor::from_vec(vec![0.0f32, 0.0], vec![1, 2]).unwrap();
    let y = CpuBackend.softmax(&x).unwrap();
    assert!((y.to_vec()[0] - 0.5).abs() < 1e-5);
}

#[test]
fn test_softmax_error() {
    let x = Tensor::from_vec(vec![1.0f32], vec![1]).unwrap();
    assert!(VulkanBackend.softmax(&x).is_err());
}

#[test]
fn test_softmax_edge() {
    let x = Tensor::from_vec(vec![1.0f32], vec![1, 1]).unwrap();
    assert!((CpuBackend.softmax(&x).unwrap().to_vec()[0] - 1.0).abs() < 1e-5);
}

#[test]
fn test_gelu_happy() {
    let x = Tensor::from_vec(vec![0.0f32, 1.0], vec![2]).unwrap();
    let y = CpuBackend.gelu(&x).unwrap();
    assert_eq!(y.to_vec().len(), 2);
}

#[test]
fn test_gelu_error() {
    let x = Tensor::from_vec(vec![1.0f32], vec![1]).unwrap();
    assert!(VulkanBackend.gelu(&x).is_err());
}

#[test]
fn test_gelu_edge() {
    let x = Tensor::from_vec(vec![0.0f32], vec![1]).unwrap();
    assert!(CpuBackend.gelu(&x).unwrap().to_vec()[0].abs() < 1e-5);
}

#[test]
fn test_silu_happy() {
    let x = Tensor::from_vec(vec![0.0f32, 1.0], vec![2]).unwrap();
    let y = CpuBackend.silu(&x).unwrap();
    assert_eq!(y.to_vec().len(), 2);
}

#[test]
fn test_silu_error() {
    let x = Tensor::from_vec(vec![1.0f32], vec![1]).unwrap();
    assert!(VulkanBackend.silu(&x).is_err());
}

#[test]
fn test_silu_edge() {
    let x = Tensor::from_vec(vec![0.0f32], vec![1]).unwrap();
    assert!(CpuBackend.silu(&x).unwrap().to_vec()[0].abs() < 1e-5);
}

#[test]
fn test_name_happy() {
    assert!(CpuBackend.name().starts_with("cpu-"));
}

#[test]
fn test_name_error() {
    assert_ne!(VulkanBackend.name(), "");
}

#[test]
fn test_name_edge() {
    assert_eq!(VulkanBackend.name(), "vulkan");
}

#[test]
fn test_is_available_happy() {
    assert!(CpuBackend.is_available());
}

#[test]
fn test_is_available_error() {
    assert!(!VulkanBackend.is_available());
}

#[test]
fn test_is_available_edge() {
    assert_ne!(CpuBackend.is_available(), VulkanBackend.is_available());
}
