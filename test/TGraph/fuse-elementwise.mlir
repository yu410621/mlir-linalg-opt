// RUN: tgraph-opt %s --pass-pipeline="builtin.module(convert-tgraph-to-linalg,func.func(tgraph-linalg-tile-and-fuse{tile-sizes=0,0 tile-k=0 fuse-elementwise=true interchange-ikj=false}),canonicalize)" | FileCheck %s
// CHECK-LABEL: func.func @fuse_bias_add_and_relu
func.func @fuse_bias_add_and_relu(
    %A: tensor<64x64xf32>,
    %B: tensor<64x64xf32>,
    %bias: tensor<64xf32>) -> tensor<64x64xf32> {
  // CHECK: linalg.matmul
  // 验证 Bias Add 与 ReLU 已融合进同一个 linalg.generic 计算体：
  // CHECK: linalg.generic
  // CHECK:   arith.addf
  // CHECK:   arith.maximumf
  // CHECK:   linalg.yield
  // CHECK-NOT: linalg.generic
  %mm = tgraph.matmul %A, %B : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
  %add = tgraph.add %mm, %bias : (tensor<64x64xf32>, tensor<64xf32>) -> tensor<64x64xf32>
  %out = tgraph.relu %add : tensor<64x64xf32>
  return %out : tensor<64x64xf32>
}
