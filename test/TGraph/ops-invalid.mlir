// RUN: tgraph-opt %s -split-input-file -verify-diagnostics
func.func @matmul_k_mismatch(%a: tensor<4x8xf32>, %b: tensor<6x4xf32>) -> tensor<4x4xf32> {
  // expected-error @+1 {{'tgraph.matmul' op contracting dimension K mismatch between lhs and rhs}}
  %0 = tgraph.matmul %a, %b : (tensor<4x8xf32>, tensor<6x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}
// -----
func.func @bias_dim_mismatch(%a: tensor<4x8xf32>, %bias: tensor<4xf32>) -> tensor<4x8xf32> {
  // expected-error @+1 {{'tgraph.add' op 1D bias rhs length must match lhs column dimension N}}
  %0 = tgraph.add %a, %bias : (tensor<4x8xf32>, tensor<4xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
// -----
func.func @transpose_shape_mismatch(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  // expected-error @+1 {{'tgraph.transpose' op result shape does not match transposed input shape}}
  %0 = tgraph.transpose %x perm = [1, 0] : tensor<2x3xf32> -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
