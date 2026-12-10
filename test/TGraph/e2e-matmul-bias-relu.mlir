// RUN: tgraph-opt %s --tgraph-to-llvm | mlir-runner -e main -entry-point-result=void -shared-libs=%llvm_shlibs/libmlir_c_runner_utils%shlibext,%llvm_shlibs/libmlir_runner_utils%shlibext | FileCheck %s
func.func private @printMemrefF32(tensor<*xf32>)
func.func @main() {
  %A = arith.constant dense<[[1.0, 2.0, 3.0],
                             [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %B = arith.constant dense<[[1.0, 0.0, -1.0],
                             [2.0, 1.0,  0.0]]> : tensor<2x3xf32>
  %bias = arith.constant dense<[1.0, -10.0]> : tensor<2xf32>
  // Wrap %A in a double transpose to exercise OptimizeTGraphPass within the e2e pipeline.
  %At1 = tgraph.transpose %A perm = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf32>
  %A_clean = tgraph.transpose %At1 perm = [1, 0] : tensor<3x2xf32> -> tensor<2x3xf32>
  %Bt = tgraph.transpose %B perm = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf32>
  %mm = tgraph.matmul %A_clean, %Bt : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
  %biased = tgraph.add %mm, %bias : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
  %out = tgraph.relu %biased : tensor<2x2xf32>
  %unranked = tensor.cast %out : tensor<2x2xf32> to tensor<*xf32>
  func.call @printMemrefF32(%unranked) : (tensor<*xf32>) -> ()
  return
}
// CHECK: Unranked Memref base@ = {{.*}} rank = 2 offset = 0 sizes = [2, 2] strides = [2, 1] data =
// CHECK-NEXT: {{\[\[}}0,   0],
// CHECK-NEXT:  [0,   3{{\]\]}}
