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
  let summary = "Fuses elementwise consumers and tiles+fuses Linalg producers on tensors before bufferization.";
  let dependentDialects = [
    "::mlir::linalg::LinalgDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::tensor::TensorDialect"
  ];
  let options = [
    ListOption<"tileSizes", "tile-sizes", "int64_t",
               "2D spatial tile sizes [tileM, tileN] for the root consumer">,
    Option<"tileK", "tile-k", "int64_t", /*default=*/"16",
           "Reduction dimension K tile size for inner matmul (0 disables K tiling)">,
    Option<"fuseElementwise", "fuse-elementwise", "bool", /*default=*/"true",
           "Fuse adjacent elementwise linalg.generic ops before tiling">
  ];
}
#endif // TGRAPH_PASSES
