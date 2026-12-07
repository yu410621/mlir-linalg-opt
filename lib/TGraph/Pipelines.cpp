#include "TGraph/TGraphPasses.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

namespace mlir::tgraph {

void registerTGraphPipelines() {
  PassPipelineRegistration<>(
      "tgraph-to-llvm",
      "End-to-end lowering pipeline from TGraph tensor ops to executable LLVM dialect IR",
      [](OpPassManager &pm) {
        // 第 1 站：TGraph 图级代数化简（消除双重/恒等转置）
        pm.addNestedPass<func::FuncOp>(createOptimizeTGraphPass());
        pm.addPass(createCanonicalizerPass());

        // 第 2 站：100% 合法化降级至结构化 Linalg（仍在无别名负担的 tensor 层！）
        // 👉 注意：下一阶段（第 3 周）的元素融合与 SCF Tile-and-Fuse 将精准插在第 2 站与第 3 站之间！
        pm.addPass(createConvertTGraphToLinalgPass());

        // 第 3 站：One-Shot Bufferization（不可变 tensor -> 内存描述符 memref）+ 自动插 dealloc 防内存泄漏
        bufferization::OneShotBufferizePassOptions bufOpts;
        bufOpts.bufferizeFunctionBoundaries = true;
        pm.addPass(bufferization::createOneShotBufferizePass(bufOpts));
        bufferization::buildBufferDeallocationPipeline(pm);

        // 第 4 站：Linalg -> SCF 嵌套循环 -> CF 基本块跳转 -> LLVM Dialect 裸指针算术
        pm.addPass(createConvertLinalgToLoopsPass());
        pm.addPass(memref::createExpandStridedMetadataPass());
        pm.addPass(createLowerAffinePass());
        pm.addPass(createSCFToControlFlowPass());
        pm.addPass(createConvertControlFlowToLLVMPass());
        pm.addPass(createArithToLLVMConversionPass());
        pm.addPass(createConvertFuncToLLVMPass());
        pm.addPass(createFinalizeMemRefToLLVMConversionPass());
        pm.addPass(createReconcileUnrealizedCastsPass());
      });
}

} // namespace mlir::tgraph