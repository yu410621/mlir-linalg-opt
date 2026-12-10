#include "mlir/Dialect/Linalg/Transforms/TilingInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/TensorTilingInterfaceImpl.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "TGraph/TGraphDialect.h"
#include "TGraph/TGraphPasses.h"

int main(int argc, char **argv) {
  mlir::registerAllPasses();
  mlir::tgraph::registerTGraphPasses();
  mlir::tgraph::registerTGraphPipelines();

  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  // Register external TilingInterface models for Linalg and Tensor operations.
  mlir::linalg::registerTilingInterfaceExternalModels(registry);
  mlir::tensor::registerTilingInterfaceExternalModels(registry);
  registry.insert<mlir::tgraph::TGraphDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "TGraph modular optimizer driver\n", registry));
}
