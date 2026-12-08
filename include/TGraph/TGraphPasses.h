#ifndef TGRAPH_TGRAPHPASSES_H
#define TGRAPH_TGRAPHPASSES_H
#include "TGraph/TGraphDialect.h"
#include "TGraph/TGraphOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Pass/Pass.h"
#include <memory>
namespace mlir::tgraph {
#define GEN_PASS_DECL
#include "TGraph/TGraphPasses.h.inc"
#define GEN_PASS_REGISTRATION
#include "TGraph/TGraphPasses.h.inc"
void registerTGraphPipelines();
} // namespace mlir::tgraph
#endif // TGRAPH_TGRAPHPASSES_H
