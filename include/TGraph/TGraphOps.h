#ifndef TGRAPH_TGRAPHOPS_H
#define TGRAPH_TGRAPHOPS_H
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#define GET_OP_CLASSES
#include "TGraph/TGraphOps.h.inc"
#endif // TGRAPH_TGRAPHOPS_H
