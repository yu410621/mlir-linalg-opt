#include "TGraph/TGraphDialect.h"
#include "TGraph/TGraphOps.h"
using namespace mlir;
using namespace mlir::tgraph;
#include "TGraph/TGraphOpsDialect.cpp.inc"
void TGraphDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "TGraph/TGraphOps.cpp.inc"
      >();
}
