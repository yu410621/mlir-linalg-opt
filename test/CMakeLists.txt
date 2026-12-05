configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)
set(TGRAPH_TEST_DEPENDS
  FileCheck count not
  tgraph-opt
)
add_lit_testsuite(check-tgraph "Running the TGraph regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TGRAPH_TEST_DEPENDS}
)
set_target_properties(check-tgraph PROPERTIES FOLDER "Tests")
