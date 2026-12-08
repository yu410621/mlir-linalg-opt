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
#include "mlir/Pass/PassOptions.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

namespace mlir::tgraph {

struct TGraphToLLVMPipelineOptions
    : public PassPipelineOptions<TGraphToLLVMPipelineOptions> {
  Option<bool> enableTileAndFuse{
      *this, "enable-tile-and-fuse",
      llvm::cl::desc("Enable elementwise fusion and SCF tile-and-fuse on tensors"),
      llvm::cl::init(true)};
  Option<bool> fuseElementwise{
      *this, "fuse-elementwise",
      llvm::cl::desc("Enable elementwise Linalg generic fusion"),
      llvm::cl::init(true)};
  Option<int64_t> tileM{*this, "tile-m", llvm::cl::desc("Tile size M"),
                        llvm::cl::init(16)};
  Option<int64_t> tileN{*this, "tile-n", llvm::cl::desc("Tile size N"),
                        llvm::cl::init(16)};
  Option<int64_t> tileK{*this, "tile-k", llvm::cl::desc("Tile size K"),
                        llvm::cl::init(16)};
};

void registerTGraphPipelines() {
  PassPipelineRegistration<TGraphToLLVMPipelineOptions>(
      "tgraph-to-llvm",
      "End-to-end lowering pipeline from TGraph tensor ops to executable LLVM dialect IR",
      [](OpPassManager &pm, const TGraphToLLVMPipelineOptions &opts) {
        // 1. TGraph 图级转置代数化简
        pm.addNestedPass<func::FuncOp>(createOptimizeTGraphPass());
        pm.addPass(createCanonicalizerPass());

        // 2. 100% 合法化降级至 Linalg（仍在无指针别名负担的 tensor 层）
        pm.addPass(createConvertTGraphToLinalgPass());

        // 3. Tensor 层逐元素融合 + 3D SCF Tile-and-Fuse（必须在 Bufferization 之前！）
        if (opts.enableTileAndFuse) {
          LinalgTileAndFusePassOptions tfOpts;
          tfOpts.fuseElementwise = opts.fuseElementwise;
          tfOpts.tileSizes = {opts.tileM, opts.tileN};
          tfOpts.tileK = opts.tileK;
          pm.addNestedPass<func::FuncOp>(createLinalgTileAndFusePass(tfOpts));
          pm.addPass(createCanonicalizerPass());
          pm.addPass(createCSEPass());
        } else if (opts.fuseElementwise) {
          LinalgTileAndFusePassOptions tfOpts;
          tfOpts.fuseElementwise = true;
          tfOpts.tileSizes = {0, 0};
          tfOpts.tileK = 0;
          pm.addNestedPass<func::FuncOp>(createLinalgTileAndFusePass(tfOpts));
          pm.addPass(createCanonicalizerPass());
        }

        // 4. One-Shot Bufferization + 循环缓冲外提 + 栈上 L1 暂存块提升 + 自动释放
        bufferization::OneShotBufferizePassOptions bufOpts;
        bufOpts.bufferizeFunctionBoundaries = true;
        pm.addPass(bufferization::createOneShotBufferizePass(bufOpts));
        pm.addNestedPass<func::FuncOp>(
            bufferization::createBufferLoopHoistingPass());
        bufferization::PromoteBuffersToStackPassOptions stackOpts;
        stackOpts.maxAllocSizeInBytes = 65536;
        pm.addNestedPass<func::FuncOp>(
            bufferization::createPromoteBuffersToStackPass(stackOpts));
        bufferization::buildBufferDeallocationPipeline(pm);

        // 5. Linalg -> SCF 循环 -> CF 控制流 -> LLVM Dialect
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