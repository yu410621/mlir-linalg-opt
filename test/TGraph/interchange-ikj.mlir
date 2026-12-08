// RUN: tgraph-opt %s --pass-pipeline="builtin.module(convert-tgraph-to-linalg,func.func(tgraph-linalg-tile-and-fuse{tile-sizes=0,0 tile-k=0 fuse-elementwise=false interchange-ikj=true}))" | FileCheck %s
// Verify (i, j, k) -> (i, k, j) loop interchange:
// lhs A: (d0, d1, d2) -> (d0, d1) [i, k]
// rhs B: (d0, d1, d2) -> (d1, d2) [k, j] (unit-stride along innermost d2=j!)
// out C: (d0, d1, d2) -> (d0, d2) [i, j] (unit-stride along innermost d2=j!)
// CHECK-DAG: #[[MAP_A:.*]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-DAG: #[[MAP_B:.*]] = affine_map<(d0, d1, d2) -> (d1, d2)>
// CHECK-DAG: #[[MAP_C:.*]] = affine_map<(d0, d1, d2) -> (d0, d2)>
// CHECK-LABEL: func.func @matmul_ikj
func.func @matmul_ikj(%A: tensor<32x32xf32>, %B: tensor<32x32xf32>) -> tensor<32x32xf32> {
  // CHECK-NOT: linalg.matmul
  // CHECK: linalg.generic {indexing_maps = [#[[MAP_A]], #[[MAP_B]], #[[MAP_C]]], iterator_types = ["parallel", "reduction", "parallel"]}
  %mm = tgraph.matmul %A, %B : (tensor<32x32xf32>, tensor<32x32xf32>) -> tensor<32x32xf32>
  return %mm : tensor<32x32xf32>
}
