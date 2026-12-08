// RUN: tgraph-opt %s --pass-pipeline="builtin.module(convert-tgraph-to-linalg,func.func(tgraph-linalg-tile-and-fuse{tile-sizes=16,16 tile-k=16 interchange-ikj=false}),canonicalize,cse,one-shot-bufferize{bufferize-function-boundaries},func.func(buffer-loop-hoisting),func.func(promote-buffers-to-stack{max-alloc-size-in-bytes=65536}),buffer-deallocation-pipeline)" | FileCheck %s
// CHECK-LABEL: func.func @hoisted_stack_tile_scratchpad
func.func @hoisted_stack_tile_scratchpad(
    %A: tensor<64x64xf32>,
    %B: tensor<64x64xf32>,
    %bias: tensor<64xf32>) -> tensor<64x64xf32> {
  // 验证 16x16 累加暂存块已被外提至循环外并提升为单块栈上 memref.alloca，循环内零 memref.alloc！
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
