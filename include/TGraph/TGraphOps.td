#ifndef TGRAPH_OPS
#define TGRAPH_OPS

include "TGraph/TGraphDialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

def TGraph_Tensor : RankedTensorOf<[F16, F32]>;

def TGraph_MatMulOp : TGraph_Op<"matmul", [Pure]> {
  let summary = "2D matrix multiplication C = A @ B.";
  let arguments = (ins TGraph_Tensor:$lhs, TGraph_Tensor:$rhs);
  let results = (outs TGraph_Tensor:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` type($result)
  }];
  let hasVerifier = 1;
}

def TGraph_AddOp : TGraph_Op<"add", [Pure]> {
  let summary = "2D elementwise addition or 2D + 1D row-broadcast bias addition.";
  let arguments = (ins TGraph_Tensor:$lhs, TGraph_Tensor:$rhs);
  let results = (outs TGraph_Tensor:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` type($result)
  }];
  let hasVerifier = 1;
}

def TGraph_ReluOp : TGraph_Op<"relu", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise ReLU activation max(x, 0).";
  let arguments = (ins TGraph_Tensor:$input);
  let results = (outs TGraph_Tensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` type($input)
  }];
}

def TGraph_TransposeOp : TGraph_Op<"transpose", [Pure]> {
  let summary = "2D tensor transpose with explicit permutation.";
  let arguments = (ins TGraph_Tensor:$input, DenseI64ArrayAttr:$perm);
  let results = (outs TGraph_Tensor:$result);
  let assemblyFormat = [{
    $input `perm` `=` $perm attr-dict `:` type($input) `->` type($result)
  }];
  let hasVerifier = 1;
}

#endif // TGRAPH_OPS