// RUN: tgraph-opt %s --pass-pipeline="builtin.module(convert-tgraph-to-linalg,func.func(tgraph-linalg-tile-and-fuse{tile-sizes=32,32 tile-k=32 interchange-ikj=false}),canonicalize,cse)" | FileCheck %s
// CHECK-LABEL: func.func @tile_and_fuse_3d
func.func @tile_and_fuse_3d(
    %A: tensor<128x128xf32>,
    %B: tensor<128x128xf32>,
    %bias: tensor<128xf32>) -> tensor<128x128xf32> {
  // CHECK: scf.for {{.*}} step %c32
  // CHECK:   scf.for {{.*}} step %c32
  // CHECK:     linalg.fill {{.*}} -> tensor<32x32xf32>
  // CHECK:     scf.for {{.*}} step %c32
  // CHECK:       linalg.matmul {{.*}} -> tensor<32x32xf32>
  // CHECK:     linalg.generic {{.*}} ins({{.*}} : tensor<32x32xf32>, tensor<32xf32>)
  // CHECK:       arith.addf
  // CHECK:       arith.maximumf
  // CHECK:     tensor.insert_slice {{.*}} : tensor<32x32xf32> into tensor<128x128xf32>
  %mm = tgraph.matmul %A, %B : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
  %add = tgraph.add %mm, %bias : (tensor<128x128xf32>, tensor<128xf32>) -> tensor<128x128xf32>
  %out = tgraph.relu %add : tensor<128x128xf32>
  return %out : tensor<128x128xf32>
}
