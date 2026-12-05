import os
import lit.formats
from lit.llvm import llvm_config
config.name = "TGRAPH"
config.test_format = lit.formats.ShTest()
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.tgraph_obj_root, "test")
config.substitutions.append(("%PATH%", config.environment["PATH"]))
config.substitutions.append(("%shlibext", config.llvm_shlib_ext))
config.substitutions.append(("%llvm_shlibs", config.llvm_shlib_dir))
llvm_config.with_system_environment(["HOME", "INCLUDE", "LIB", "TMP", "TEMP"])
llvm_config.use_default_substitutions()
config.excludes = ["Inputs", "Examples", "CMakeLists.txt", "README.txt", "LICENSE.txt"]
config.tgraph_tools_dir = os.path.join(config.tgraph_obj_root, "bin")
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)
tool_dirs = [config.tgraph_tools_dir, config.llvm_tools_dir]
tools = ["mlir-opt", "mlir-runner", "tgraph-opt"]
llvm_config.add_tool_substitutions(tools, tool_dirs)
