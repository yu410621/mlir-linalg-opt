#ifndef TGRAPH_DIALECT
#define TGRAPH_DIALECT
include "mlir/IR/OpBase.td"
def TGraph_Dialect : Dialect {
  let name = "tgraph";
  let summary = "High-level 2D tensor graph dialect for lowering and fusion experiments.";
  let cppNamespace = "::mlir::tgraph";
}
class TGraph_Op<string mnemonic, list<Trait> traits = []> :
    Op<TGraph_Dialect, mnemonic, traits>;
#endif // TGRAPH_DIALECT
