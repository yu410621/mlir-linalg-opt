// RUN: tgraph-opt %s --pass-pipeline="builtin.module(convert-tgraph-to-linalg,func.func(tgraph-linalg-tile-and-fuse{tile-sizes=16,16 tile-k=16 interchange-ikj=false}),canonicalize,cse,one-shot-bufferize{bufferize-function-boundaries},func.func(buffer-loop-hoisting),func.func(promote-buffers-to-stack{max-alloc-size-in-bytes=65536}),buffer-deallocation-pipeline)" | FileCheck %s
// CHECK-LABEL: func.func @hoisted_stack_tile_scratchpad
func.func @hoisted_stack_tile_scratchpad(
    %A: tensor<64x64xf32>,
    %B: tensor<64x64xf32>,
    %bias: tensor<64xf32>) -> tensor<64x64xf32> {
  // Verify the 16x16 accumulator tile is hoisted out of the loop nest and promoted to memref.alloca.
  // CHECK: %[[OUT:.*]] = memref.alloc() {{.*}} : memref<64x64xf32>
  // CHECK: %[[TILE:.*]] = memref.alloca() {{.*}} : memref<16x16xf32>
  // CHECK: scf.for
  // CHECK:   scf.for
  // CHECK-NOT: memref.alloc
  // CHECK:     linalg.fill {{.*}} outs(%[[TILE]] : memref<16x16xf32>)
  // CHECK:     scf.for
  // CHECK:       linalg.matmul {{.*}} outs(%[[TILE]] : memref<16x16xf32>)
  // CHECK:     linalg.generic {{.*}} ins(%[[TILE]],
  %mm = tgraph.matmul %A, %B : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
  %add = tgraph.add %mm, %bias : (tensor<64x64xf32>, tensor<64xf32>) -> tensor<64x64xf32>
  %out = tgraph.relu %add : tensor<64x64xf32>
  return %out : tensor<64x64xf32>
}
