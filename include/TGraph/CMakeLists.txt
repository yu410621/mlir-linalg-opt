add_mlir_dialect(TGraphOps tgraph)
set(LLVM_TARGET_DEFINITIONS TGraphPasses.td)
mlir_tablegen(TGraphPasses.h.inc --gen-pass-decls -name TGraph)
add_public_tablegen_target(MLIRTGraphPassesIncGen)
