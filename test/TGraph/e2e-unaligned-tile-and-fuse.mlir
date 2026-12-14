// RUN: tgraph-opt %s --tgraph-to-llvm="tile-m=16 tile-n=16 tile-k=16" | mlir-runner --O3 -e main -entry-point-result=void -shared-libs=%llvm_shlibs/libmlir_c_runner_utils%shlibext,%llvm_shlibs/libmlir_runner_utils%shlibext | FileCheck %s
// Runtime-initialized non-uniform 35x50 @ 50x45 inputs (tile=16) checking ReLU
// clamping, interior tile seams, and partial M/N/K boundary tiles (affine.min).

#map2d = affine_map<(d0, d1) -> (d0, d1)>
#map1d = affine_map<(d0) -> (d0)>

func.func private @printF32(f32)
func.func private @printNewline()

func.func @kernel(%A: tensor<35x50xf32>, %B: tensor<50x45xf32>, %bias: tensor<45xf32>) -> tensor<35x45xf32> attributes {passthrough = ["noinline"]} {
  %mm = tgraph.matmul %A, %B : (tensor<35x50xf32>, tensor<50x45xf32>) -> tensor<35x45xf32>
  %add = tgraph.add %mm, %bias : (tensor<35x45xf32>, tensor<45xf32>) -> tensor<35x45xf32>
  %out = tgraph.relu %add : tensor<35x45xf32>
  return %out : tensor<35x45xf32>
}

func.func @main() {
  // A[i, k] = 3*i + k + 1
  %eA = tensor.empty() : tensor<35x50xf32>
  %A = linalg.generic {indexing_maps = [#map2d], iterator_types = ["parallel", "parallel"]} outs(%eA : tensor<35x50xf32>) {
  ^bb0(%out: f32):
    %i = linalg.index 0 : index
    %k = linalg.index 1 : index
    %c3 = arith.constant 3 : index
    %c1 = arith.constant 1 : index
    %i3 = arith.muli %i, %c3 : index
    %k1 = arith.addi %k, %c1 : index
    %idx = arith.addi %i3, %k1 : index
    %vi = arith.index_cast %idx : index to i32
    %vf = arith.sitofp %vi : i32 to f32
    linalg.yield %vf : f32
  } -> tensor<35x50xf32>

  // B[k, j] = 2*k + j + 1
  %eB = tensor.empty() : tensor<50x45xf32>
  %B = linalg.generic {indexing_maps = [#map2d], iterator_types = ["parallel", "parallel"]} outs(%eB : tensor<50x45xf32>) {
  ^bb0(%out: f32):
    %k = linalg.index 0 : index
    %j = linalg.index 1 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %k2 = arith.muli %k, %c2 : index
    %j1 = arith.addi %j, %c1 : index
    %idx = arith.addi %k2, %j1 : index
    %vi = arith.index_cast %idx : index to i32
    %vf = arith.sitofp %vi : i32 to f32
    linalg.yield %vf : f32
  } -> tensor<50x45xf32>

  // bias[j] = 100*j - 90000
  %eBias = tensor.empty() : tensor<45xf32>
  %bias = linalg.generic {indexing_maps = [#map1d], iterator_types = ["parallel"]} outs(%eBias : tensor<45xf32>) {
  ^bb0(%out: f32):
    %j = linalg.index 0 : index
    %c100 = arith.constant 100 : index
    %c90000 = arith.constant 90000 : index
    %j100 = arith.muli %j, %c100 : index
    %idx = arith.subi %j100, %c90000 : index
    %vi = arith.index_cast %idx : index to i32
    %vf = arith.sitofp %vi : i32 to f32
    linalg.yield %vf : f32
  } -> tensor<45xf32>

  %out = func.call @kernel(%A, %B, %bias) : (tensor<35x50xf32>, tensor<50x45xf32>, tensor<45xf32>) -> tensor<35x45xf32>

  %c0 = arith.constant 0 : index
  %c15 = arith.constant 15 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c34 = arith.constant 34 : index
  %c44 = arith.constant 44 : index

  // [0, 0]: negative sum (-5425) clamped by ReLU -> 0
  %v0 = tensor.extract %out[%c0, %c0] : tensor<35x45xf32>
  func.call @printF32(%v0) : (f32) -> ()
  func.call @printNewline() : () -> ()

  // [0, 44]: right partial N-tile boundary -> 55075
  %v1 = tensor.extract %out[%c0, %c44] : tensor<35x45xf32>
  func.call @printF32(%v1) : (f32) -> ()
  func.call @printNewline() : () -> ()

  // [15, 16]: seam across interior 16x16 tiles -> 165075
  %v2 = tensor.extract %out[%c15, %c16] : tensor<35x45xf32>
  func.call @printF32(%v2) : (f32) -> ()
  func.call @printNewline() : () -> ()

  // [32, 0]: bottom partial M-tile boundary -> 234575
  %v3 = tensor.extract %out[%c32, %c0] : tensor<35x45xf32>
  func.call @printF32(%v3) : (f32) -> ()
  func.call @printNewline() : () -> ()

  // [34, 44]: bottom-right partial M & N boundary corner -> 534475
  %v4 = tensor.extract %out[%c34, %c44] : tensor<35x45xf32>
  func.call @printF32(%v4) : (f32) -> ()
  func.call @printNewline() : () -> ()
  return
}

// CHECK: 0
// CHECK-NEXT: 55075
// CHECK-NEXT: 165075
// CHECK-NEXT: 234575
// CHECK-NEXT: 534475
