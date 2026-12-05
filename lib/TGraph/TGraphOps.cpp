#include "TGraph/TGraphOps.h"
#include "TGraph/TGraphDialect.h"
#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;
using namespace mlir::tgraph;

static bool dimsCompatible(int64_t a, int64_t b) {
  return ShapedType::isDynamic(a) || ShapedType::isDynamic(b) || a == b;
}

LogicalResult MatMulOp::verify() {
  auto lhsType = cast<RankedTensorType>(getLhs().getType());
  auto rhsType = cast<RankedTensorType>(getRhs().getType());
  auto resType = cast<RankedTensorType>(getResult().getType());

  if (lhsType.getRank() != 2 || rhsType.getRank() != 2 || resType.getRank() != 2)
    return emitOpError("expects 2D ranked tensor operands and result");

  if (lhsType.getElementType() != rhsType.getElementType() ||
      lhsType.getElementType() != resType.getElementType())
    return emitOpError("expects matching element types across lhs, rhs, and result");

  if (!dimsCompatible(lhsType.getDimSize(1), rhsType.getDimSize(0)))
    return emitOpError("contracting dimension K mismatch between lhs and rhs");

  if (!dimsCompatible(lhsType.getDimSize(0), resType.getDimSize(0)) ||
      !dimsCompatible(rhsType.getDimSize(1), resType.getDimSize(1)))
    return emitOpError("result shape mismatch with [M, N]");

  return success();
}

LogicalResult AddOp::verify() {
  auto lhsType = cast<RankedTensorType>(getLhs().getType());
  auto rhsType = cast<RankedTensorType>(getRhs().getType());
  auto resType = cast<RankedTensorType>(getResult().getType());

  if (lhsType.getRank() != 2 || resType.getRank() != 2)
    return emitOpError("expects 2D ranked tensor for lhs and result");

  if (lhsType.getElementType() != rhsType.getElementType() ||
      lhsType.getElementType() != resType.getElementType())
    return emitOpError("expects matching element types across lhs, rhs, and result");

  if (!dimsCompatible(lhsType.getDimSize(0), resType.getDimSize(0)) ||
      !dimsCompatible(lhsType.getDimSize(1), resType.getDimSize(1)))
    return emitOpError("result shape must match 2D lhs shape");

  if (rhsType.getRank() == 2) {
    if (!dimsCompatible(lhsType.getDimSize(0), rhsType.getDimSize(0)) ||
        !dimsCompatible(lhsType.getDimSize(1), rhsType.getDimSize(1)))
      return emitOpError("2D rhs shape must match lhs shape");
  } else if (rhsType.getRank() == 1) {
    if (!dimsCompatible(lhsType.getDimSize(1), rhsType.getDimSize(0)))
      return emitOpError("1D bias rhs length must match lhs column dimension N");
  } else {
    return emitOpError("rhs must be either a 2D tensor or a 1D row-broadcast bias tensor");
  }

  return success();
}

LogicalResult TransposeOp::verify() {
  auto inType = cast<RankedTensorType>(getInput().getType());
  auto resType = cast<RankedTensorType>(getResult().getType());

  if (inType.getRank() != 2 || resType.getRank() != 2)
    return emitOpError("expects 2D ranked tensor input and result");

  if (inType.getElementType() != resType.getElementType())
    return emitOpError("expects matching element types for input and result");

  ArrayRef<int64_t> perm = getPerm();
  if (perm.size() != 2 ||
      !((perm[0] == 0 && perm[1] == 1) || (perm[0] == 1 && perm[1] == 0)))
    return emitOpError("perm must be [0, 1] or [1, 0]");

  if (!dimsCompatible(resType.getDimSize(0), inType.getDimSize(perm[0])) ||
      !dimsCompatible(resType.getDimSize(1), inType.getDimSize(perm[1])))
    return emitOpError("result shape does not match transposed input shape");

  return success();
}

#define GET_OP_CLASSES
#include "TGraph/TGraphOps.cpp.inc"