// RUN: tgraph-opt %s --tgraph-to-llvm="tile-m=16 tile-n=16 tile-k=16" | mlir-runner --O3 -e main -entry-point-result=f32 -shared-libs=%llvm_shlibs/libmlir_c_runner_utils%shlibext,%llvm_shlibs/libmlir_runner_utils%shlibext | FileCheck %s
// Non-multiple-of-16 dimensions (35x50 @ 50x45) verify partial boundary tiles (affine.min).
func.func @main() -> f32 {
  %A = arith.constant dense<1.0> : tensor<35x50xf32>
  %B = arith.constant dense<2.0> : tensor<50x45xf32>
  %bias = arith.constant dense<-30.0> : tensor<45xf32>
  %mm = tgraph.matmul %A, %B : (tensor<35x50xf32>, tensor<50x45xf32>) -> tensor<35x45xf32>
  %add = tgraph.add %mm, %bias : (tensor<35x45xf32>, tensor<45xf32>) -> tensor<35x45xf32>
  %out = tgraph.relu %add : tensor<35x45xf32>
  %c34 = arith.constant 34 : index
  %c44 = arith.constant 44 : index
  %val = tensor.extract %out[%c34, %c44] : tensor<35x45xf32>
  return %val : f32
}
// CHECK: 7.000000e+01
