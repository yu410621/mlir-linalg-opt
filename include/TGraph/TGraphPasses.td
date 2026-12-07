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
#endif // TGRAPH_PASSES
