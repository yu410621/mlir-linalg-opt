set(LIBS
  MLIRTGraph
  MLIROptLib
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
)
add_llvm_executable(tgraph-opt tgraph-opt.cpp)
llvm_update_compile_flags(tgraph-opt)
target_link_libraries(tgraph-opt PRIVATE ${LIBS})
mlir_check_all_link_libraries(tgraph-opt)
