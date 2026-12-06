add_mlir_dialect_library(MLIRTGraph
  TGraphDialect.cpp
  TGraphOps.cpp
  OptimizeTGraphPass.cpp
  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/TGraph
  DEPENDS
  MLIRTGraphOpsIncGen
  MLIRTGraphPassesIncGen
  LINK_LIBS PUBLIC
  MLIRIR
  MLIRInferTypeOpInterface
  MLIRFuncDialect
  MLIRArithDialect
  MLIRTransforms
)
