#ifndef TGRAPH_PASSES
#define TGRAPH_PASSES
include "mlir/Pass/PassBase.td"
def OptimizeTGraphPass : Pass<"optimize-tgraph", "::mlir::func::FuncOp"> {
  let summary = "Eliminates redundant transpose operations at the tensor graph level.";
  let dependentDialects = ["::mlir::tgraph::TGraphDialect"];
}
def ConvertTGraphToLinalgPass : Pass<"convert-tgraph-to-linalg", "::mlir::ModuleOp"> {
  let summary = "Lowers all tgraph operations into structured linalg operations.";
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::tensor::TensorDialect"
  ];
}
def LinalgTileAndFusePass : Pass<"tgraph-linalg-tile-and-fuse", "::mlir::func::FuncOp"> {
  let summary = "Fuses elementwise consumers, tiles+fuses Linalg producers, and optionally interchanges matmul to (i,k,j).";
  let dependentDialects = [
    "::mlir::linalg::LinalgDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::tensor::TensorDialect"
  ];
  let options = [
    ListOption<"tileSizes", "tile-sizes", "int64_t",
               "2D spatial tile sizes [tileM, tileN] for the root consumer">,
    Option<"tileK", "tile-k", "int64_t", /*default=*/"64",
           "Reduction dimension K tile size for inner matmul (0 disables K tiling)">,
    Option<"fuseElementwise", "fuse-elementwise", "bool", /*default=*/"true",
           "Fuse adjacent elementwise linalg.generic ops before tiling">,
    Option<"fuseProducer", "fuse-producer", "bool", /*default=*/"true",
           "Fuse MatMul producer into consumer tile loop (false = tile MatMul standalone for ablation)">,
    Option<"interchangeIkj", "interchange-ikj", "bool", /*default=*/"true",
           "Generalize and interchange MatMul loops from (i,j,k) to unit-stride (i,k,j)">
  ];
}
#endif // TGRAPH_PASSES
