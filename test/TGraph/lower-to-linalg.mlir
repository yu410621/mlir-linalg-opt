// RUN: tgraph-opt %s --convert-tgraph-to-linalg | FileCheck %s
// CHECK-DAG: #[[MAP_ID:.*]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[MAP_BCAST:.*]] = affine_map<(d0, d1) -> (d1)>
// CHECK-DAG: #[[MAP_TRANS:.*]] = affine_map<(d0, d1) -> (d1, d0)>
// CHECK-LABEL: func.func @lower_full_subgraph
func.func @lower_full_subgraph(
    %A: tensor<2x3xf32>,
    %B: tensor<2x3xf32>,
    %bias: tensor<2xf32>) -> tensor<2x2xf32> {
  // CHECK-NOT: tgraph.
  // CHECK: linalg.generic {indexing_maps = [#[[MAP_TRANS]], #[[MAP_ID]]]
  %Bt = tgraph.transpose %B perm = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf32>
  // CHECK: linalg.fill
  // CHECK: linalg.matmul
  %mm = tgraph.matmul %A, %Bt : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
  // CHECK: linalg.generic {indexing_maps = [#[[MAP_ID]], #[[MAP_BCAST]], #[[MAP_ID]]]
  // CHECK: arith.addf
  %add = tgraph.add %mm, %bias : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
  // CHECK: linalg.generic {indexing_maps = [#[[MAP_ID]], #[[MAP_ID]]]
  // CHECK: arith.maximumf
  %out = tgraph.relu %add : tensor<2x2xf32>
  return %out : tensor<2x2xf32>
}
