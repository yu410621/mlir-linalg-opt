// RUN: tgraph-opt %s --pass-pipeline="builtin.module(func.func(optimize-tgraph))" | FileCheck %s

// Case 1: Involution fold transpose(transpose(x, [1, 0]), [1, 0]) -> x with Pure DCE cleanup.
// CHECK-LABEL: func.func @fold_double_transpose(
// CHECK-SAME: %[[X:.*]]: tensor<4x8xf32>)
func.func @fold_double_transpose(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // CHECK-NOT: tgraph.transpose
  // CHECK: return %[[X]] : tensor<4x8xf32>
  %t1 = tgraph.transpose %x perm = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
  %t2 = tgraph.transpose %t1 perm = [1, 0] : tensor<8x4xf32> -> tensor<4x8xf32>
  return %t2 : tensor<4x8xf32>
}

// Case 2: Identity permutation [0, 1] fold.
// CHECK-LABEL: func.func @fold_identity_transpose(
// CHECK-SAME: %[[X:.*]]: tensor<4x8xf32>)
func.func @fold_identity_transpose(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // CHECK-NOT: tgraph.transpose
  // CHECK: return %[[X]] : tensor<4x8xf32>
  %t = tgraph.transpose %x perm = [0, 1] : tensor<4x8xf32> -> tensor<4x8xf32>
  return %t : tensor<4x8xf32>
}

// Case 3: Multi-consumer fan-out safety (%t1 remains live when referenced by another user).
// CHECK-LABEL: func.func @preserve_shared_first_transpose(
// CHECK-SAME: %[[X:.*]]: tensor<4x8xf32>)
func.func @preserve_shared_first_transpose(%x: tensor<4x8xf32>) -> (tensor<8x4xf32>, tensor<4x8xf32>) {
  // CHECK: %[[T1:.*]] = tgraph.transpose %[[X]] perm = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
  // CHECK-NOT: tgraph.transpose
  // CHECK: return %[[T1]], %[[X]] : tensor<8x4xf32>, tensor<4x8xf32>
  %t1 = tgraph.transpose %x perm = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
  %t2 = tgraph.transpose %t1 perm = [1, 0] : tensor<8x4xf32> -> tensor<4x8xf32>
  return %t1, %t2 : tensor<8x4xf32>, tensor<4x8xf32>
}
