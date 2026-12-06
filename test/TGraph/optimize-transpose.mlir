// RUN: tgraph-opt %s --pass-pipeline="builtin.module(func.func(optimize-tgraph))" | FileCheck %s
// 场景 1：连续两次 [1, 0] 转置完全抵消，连第一个 %t1 也被 Pure DCE 自动清理！
// CHECK-LABEL: func.func @fold_double_transpose(
// CHECK-SAME: %[[X:.*]]: tensor<4x8xf32>)
func.func @fold_double_transpose(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // CHECK-NOT: tgraph.transpose
  // CHECK: return %[[X]] : tensor<4x8xf32>
  %t1 = tgraph.transpose %x perm = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
  %t2 = tgraph.transpose %t1 perm = [1, 0] : tensor<8x4xf32> -> tensor<4x8xf32>
  return %t2 : tensor<4x8xf32>
}
// 场景 2：perm = [0, 1] 恒等转置直接消除
// CHECK-LABEL: func.func @fold_identity_transpose(
// CHECK-SAME: %[[X:.*]]: tensor<4x8xf32>)
func.func @fold_identity_transpose(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // CHECK-NOT: tgraph.transpose
  // CHECK: return %[[X]] : tensor<4x8xf32>
  %t = tgraph.transpose %x perm = [0, 1] : tensor<4x8xf32> -> tensor<4x8xf32>
  return %t : tensor<4x8xf32>
}
// 场景 3（多路扇出安全测试）：%t1 同时被 return 和 %t2 使用！
// 优化后 %t2 直接变成 %x，而 %t1 因为仍被第一个返回值引用，必须安全保留不崩溃！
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
