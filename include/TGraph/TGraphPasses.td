#ifndef TGRAPH_PASSES
#define TGRAPH_PASSES
include "mlir/Pass/PassBase.td"
def OptimizeTGraphPass : Pass<"optimize-tgraph", "::mlir::func::FuncOp"> {
  let summary = "Eliminates redundant transpose operations at the tensor graph level.";
  let dependentDialects = ["::mlir::tgraph::TGraphDialect"];
}
#endif // TGRAPH_PASSES
