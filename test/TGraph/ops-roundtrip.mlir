// RUN: tgraph-opt %s | tgraph-opt | FileCheck %s
// CHECK-LABEL: func.func @subgraph_roundtrip
func.func @subgraph_roundtrip(
    %A: tensor<4x8xf32>,
    %B: tensor<4x8xf32>,
    %bias: tensor<4xf32>) -> tensor<4x4xf32> {
  // CHECK: %[[BT:.*]] = tgraph.transpose %arg1 perm = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
  %Bt = tgraph.transpose %B perm = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
  // CHECK: %[[MM:.*]] = tgraph.matmul %arg0, %[[BT]] : (tensor<4x8xf32>, tensor<8x4xf32>) -> tensor<4x4xf32>
  %mm = tgraph.matmul %A, %Bt : (tensor<4x8xf32>, tensor<8x4xf32>) -> tensor<4x4xf32>
  // CHECK: %[[ADD:.*]] = tgraph.add %[[MM]], %arg2 : (tensor<4x4xf32>, tensor<4xf32>) -> tensor<4x4xf32>
  %add = tgraph.add %mm, %bias : (tensor<4x4xf32>, tensor<4xf32>) -> tensor<4x4xf32>
  // CHECK: %[[OUT:.*]] = tgraph.relu %[[ADD]] : tensor<4x4xf32>
  %out = tgraph.relu %add : tensor<4x4xf32>
  return %out : tensor<4x4xf32>
}
