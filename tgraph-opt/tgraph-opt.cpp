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
  registry.insert<mlir::tgraph::TGraphDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "TGraph modular optimizer driver\n", registry));
}
