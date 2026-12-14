# mlir-linalg-opt

基于 LLVM/MLIR 官方 `standalone` 示例工程裁剪改造的练习项目。主要围绕常见计算子图 `Y = ReLU(A @ B + Bias)`（测试集也包含带转置的 `A @ B^T`），把自定义高层张量算子降级到 `Linalg`，在 `Tensor` 层做逐元素融合、三维 `SCF` 分块融合与 `(i,j,k) -> (i,k,j)` 循环交换，再经过 `One-Shot Bufferization`、栈上暂存块提升降级到 LLVM IR，由 `mlir-runner` 执行并在本机 CPU 上用 `perf` 分析缓存与向量化行为。

说明：工程脚手架与初版代码在 AI 辅助下搭建，回归测试的非均匀输入改造、基准重测与 `perf` / 汇编分析均在本机实测核对。

## 环境与目录结构

本机环境：
- CPU：Intel Core i9-14900K（测速与 `perf` 均通过 `taskset -c 0` 固定在单颗 P-Core 上；P-Core L1d 为 48 KiB / 12-way / 64 sets / 64B line，私有 L2 为 2 MiB，共享 L3 为 36 MiB）
- 编译工具链：LLVM / MLIR 23.1.5（Release + Assertions），Clang 18.1.3，C++17，CMake + Ninja
- 对照基线：PyTorch 2.11.0 CPU 单线程（Intel oneMKL，`OMP_NUM_THREADS=1`）

核心目录：
- `include/TGraph/`：方言、4 个算子（`matmul`、`add`、`relu`、`transpose`）及 Pass 选项的 TableGen 定义
- `lib/TGraph/TGraphOps.cpp`：兼容静态与动态维度（`?`）的形状与 1D 偏置广播校验（Verifier）
- `lib/TGraph/OptimizeTGraphPass.cpp`：消除恒等转置 `perm=[0,1]` 与连续双重转置（保留多消费者扇出共享节点）
- `lib/TGraph/ConvertTGraphToLinalg.cpp`：用 `DialectConversion` 将 `tgraph` 算子转为 DPS 风格的 `linalg.matmul` 和 `linalg.generic`（2D + 1D 偏置通过 `(d0, d1) -> (d1)` 仿射映射做行广播）
- `lib/TGraph/LinalgTileAndFusePass.cpp`：单消费者逐元素融合、`scf::tileConsumerAndFuseProducersUsingSCF` 空间分块融合、`K` 维归约切分，以及 `generalizeNamedOp` + `interchangeGenericOp` 循环顺序调整
- `lib/TGraph/Pipelines.cpp`：注册 `--tgraph-to-llvm` 管线（串联 `One-Shot Bufferization`、`BufferLoopHoisting`、`PromoteBuffersToStack` 到 LLVM Dialect 降级）
- `test/TGraph/`：10 个 `llvm-lit + FileCheck` 用例（含 `-verify-diagnostics` 负例、多扇出安全、栈分配检查及 `35x50 @ 50x45` 非整除边界的多点数值校验）
- `benchmarks/`：单核耗时消融脚本（含全配置对 NumPy 的逐元素校验）与 AOT `perf stat` 采样脚本

## 编译与运行

```bash
# 运行 10 项 lit + FileCheck 回归测试
ninja -C build check-tgraph

# 固定在 cpu0 (P-Core) 先做全配置 NumPy 逐元素校验，再跑 512 / 1024 消融测速
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 ~/work/venv-ai/bin/python3 benchmarks/bench_tile_fuse.py

# AOT 编译为原生可执行文件并采集 perf 硬件计数器（需 kernel.perf_event_paranoid <= 0）
~/work/venv-ai/bin/python3 benchmarks/profile_perf_cache.py
```

## 实验数据与原因分析

为避免常量矩阵被编译器做跨过程常量折叠或掩盖下标偏移错误，测试函数 `@kernel` 均标记 `noinline`，并在运行时按行列坐标动态生成非均匀输入矩阵。`bench_tile_fuse.py` 启动时先在非对齐尺寸 `35x50 @ 50x45` 上将全部 8 组编译配置的输出与 NumPy 参考结果逐元素比对（`max_abs_err = 9.16e-05`），再在 P-Core `cpu0` 上重复 5 轮计时。

### 1. 单核耗时消融（512x512 与 1024x1024 FP32）

`512x512`：

| Configuration | Latency (mean±std) | Throughput | vs Naive(ijk) | vs Untiled(ikj) | %MKL-Fused |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. Naive (i,j,k) Unfused Untiled | 61.67 ± 1.11 ms | 4.36 GF/s | 1.00x | - | 3.7% |
| 2. Loop Interchange Only (i,k,j) Unfused | 4.39 ± 0.22 ms | 61.27 GF/s | 14.05x | 1.00x | 51.5% |
| 3. 2D Tile+Fuse (32x32, K=0, i,j,k) | 62.62 ± 8.79 ms | 4.30 GF/s | 0.98x | 0.07x | 3.6% |
| 4. 3D Tile Only (16^3, i,j,k, No Fusion) | 5.21 ± 0.04 ms | 51.66 GF/s | 11.85x | 0.84x | 43.4% |
| 5. 3D Tile+Fuse (16^3, i,j,k) | 4.03 ± 0.06 ms | 66.66 GF/s | 15.29x | 1.09x | 56.0% |
| 6. 3D Tile+Fuse (32^3, i,j,k) | 4.55 ± 0.04 ms | 59.06 GF/s | 13.54x | 0.96x | 49.6% |
| 7. 3D Tile+Fuse (64^3, i,j,k) | 55.30 ± 0.18 ms | 4.86 GF/s | 1.12x | 0.08x | 4.1% |
| 8. 3D Tile+Fuse + (i,k,j) (64^3) | 5.69 ± 0.05 ms | 47.25 GF/s | 10.83x | 0.77x | 39.7% |
| Ref: PyTorch MatMul+Bias+ReLU (1T MKL) | 2.26 ± 0.00 ms | 118.97 GF/s | 27.28x | 1.94x | 100.0% |
| Ref: PyTorch Pure MatMul (1T MKL sgemm) | 1.72 ± 0.01 ms | 156.34 GF/s | 35.92x | 2.56x | 131.4% |

`1024x1024`：

| Configuration | Latency (mean±std) | Throughput | vs Naive(ijk) | vs Untiled(ikj) | %MKL-Fused |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. Naive (i,j,k) Unfused Untiled | 3108.62 ± 23.20 ms | 0.69 GF/s | 1.00x | - | 0.5% |
| 2. Loop Interchange Only (i,k,j) Unfused | 89.81 ± 0.33 ms | 23.94 GF/s | 34.62x | 1.00x | 18.4% |
| 3. 2D Tile+Fuse (32x32, K=0, i,j,k) | 3588.05 ± 46.38 ms | 0.60 GF/s | 0.87x | 0.03x | 0.5% |
| 4. 3D Tile Only (16^3, i,j,k, No Fusion) | 58.97 ± 0.41 ms | 36.45 GF/s | 52.71x | 1.52x | 28.0% |
| 5. 3D Tile+Fuse (16^3, i,j,k) | 49.45 ± 0.32 ms | 43.47 GF/s | 62.86x | 1.82x | 33.4% |
| 6. 3D Tile+Fuse (32^3, i,j,k) | 54.22 ± 0.50 ms | 39.65 GF/s | 57.34x | 1.66x | 30.5% |
| 7. 3D Tile+Fuse (64^3, i,j,k) | 414.47 ± 1.07 ms | 5.19 GF/s | 7.50x | 0.22x | 4.0% |
| 8. 3D Tile+Fuse + (i,k,j) (64^3) | 31.50 ± 0.12 ms | 68.24 GF/s | 98.69x | 2.85x | 52.4% |
| Ref: PyTorch MatMul+Bias+ReLU (1T MKL) | 16.52 ± 0.09 ms | 130.15 GF/s | 188.21x | 5.44x | 100.0% |
| Ref: PyTorch Pure MatMul (1T MKL sgemm) | 13.65 ± 0.07 ms | 157.35 GF/s | 227.77x | 6.58x | 120.9% |

### 2. `perf stat` 硬件计数器结果（1024x1024，AOT `clang -O3 -march=native` 单次均值）

| Configuration | Instructions | IPC | L1d Loads | L1d Misses (Rate) | dTLB Misses |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. Naive (i,j,k) Unfused | 5549.2 M | 0.33 | 2190.2 M | 1026.66 M (46.88%) | 0.061 M |
| 2. Untiled (i,k,j) Unfused | 473.8 M | 0.98 | 271.6 M | 31.04 M (11.43%) | 0.004 M |
| 3. 3D Tile+Fuse (16^3, i,j,k) | 649.7 M | 2.43 | 360.3 M | 27.90 M (7.74%) | 0.005 M |
| 4. 3D Tile+Fuse (32^3, i,j,k) | 649.7 M | 2.20 | 300.6 M | 86.49 M (28.77%) | 0.005 M |
| 5. 3D Tile+Fuse (64^3, i,j,k) | 3938.3 M | 1.76 | 2170.2 M | 1027.01 M (47.32%) | 0.038 M |
| 6. 3D Tile Only (64^3, i,k,j) | 733.7 M | 2.54 | 360.7 M | 25.94 M (7.19%) | 0.006 M |
| 7. 3D Tile+Fuse (64^3, i,k,j) | 364.3 M | 2.45 | 154.1 M | 52.45 M (34.03%) | 0.004 M |

### 3. 对实验现象的几点分析

1. 循环交换 `(i,k,j)` 与缓存分块各自的贡献：
   朴素 `(i,j,k)` 最内层循环变 `k`，访问 `B[k][j]` 时每步跨一整行（`1024 * 4 = 4096` 字节），每条 64B 缓存行只用上 1 个 `float`，也无法对连续内存做 AVX2 向量化，所以 `1024x1024` 只有 0.69 GF/s。仅把循环顺序换成 `(i,k,j)` 让 `j` 在最内层连续访问 `B[k][j]` 和 `C[i][j]`（不加分块），就能激活 8 路 AVX2 向量化提到 23.94 GF/s（512 下因为三张矩阵共 3 MB 基本能放进 L2/L3，光做 `i,k,j` 就达到 61.27 GF/s）。但 `1024x1024` 三张矩阵共 12 MB，超过大核 2 MiB 的私有 L2，`IPC` 卡在 0.98；叠加 `64^3` 分块融合把单块工作集收进 L1/L2 后，进一步提升 2.85 倍到 68.24 GF/s（约为单线程 MKL 带尾声版本的 52.4%）。只切空间维不切 `K` 维（配置 3，`K=0`）时，内层仍要扫完长 1024 的整列，耗时与未分块接近。

2. `(i,j,k)` 顺序下 `32^3` 的 L1d 组冲突与 `64^3` 向量化回退：
   i9-14900K 大核的 48 KiB L1d 是 12 路组相联（64 个 set × 64B line，每路跨度恰好为 `64 * 64 = 4096` 字节）。当 `N=1024` 时，`B` 每行正好 4096 字节，同一列不同行的元素地址低 12 位相同，全部落进同一个只有 12 路槽位的 cache set，导致 `32^3 (i,j,k)` 的 L1d miss 升到 86.49 M（28.77%）；单独把列宽改成同样能被 16/32/64 整除的 `N=1088`（行距 4352 字节，错开组号）做对照时，在相同向量化指令形态下 `32^3` 的 L1d miss 会降到约 2.5 M。
   另外，`16^3` 和 `32^3` 在 `(i,j,k)` 下仍能跑出 39–43 GF/s，是因为内层 `k=16/32` 循环较短，被 LLVM `-O3` 完全展开，使第二层的连续 `j` 循环暴露到了最内层完成向量化；升到 `64^3 (i,j,k)` 时，`k=64` 超过默认完全展开阈值未被展开（Clang `-Rpass-missed=loop-vectorize` 提示内层未向量化），退回标量指令（3938.3 M 条），性能跌回 5.19 GF/s。切到 `(i,k,j)` 后 `j` 固定在最内层，不再依赖编译器展开内层 `k`。

3. `64^3 (i,k,j)` 下分块不融合与分块融合的差异（`perf` 表第 6、7 行）：
   从第 6 行（733.7 M 指令）到第 7 行（364.3 M 指令）减少的约 3.7 亿条指令，单靠省掉 $O(N^2)$ 的 `Bias + ReLU` 尾声解释不了。结合生成的 IR 和 `-Rpass=loop-vectorize` 日志可以看到：未融合时 `MatMul` 直接在外层 `1024x1024` 大输出矩阵的跨步子视图（`memref.subview`，行距 4096B）上累加，LLVM 只采用了 `interleave=2`；融合后中间累加结果经过 `BufferLoopHoisting` 和 `PromoteBuffersToStack` 变成循环外一块独立、连续、静态 `64x64` 且 64B 对齐的栈缓冲（`memref.alloca`），相当于对累加块 `C` 做了局部连续打包，使 LLVM 向量交织度提高到 `interleave=4`，同时省去了尾声阶段的主存往返。

4. 距离单线程 Intel MKL（带尾声 130.15 GF/s、纯 `sgemm` 157.35 GF/s）还差在哪里：
   检查反汇编主要有两处差距：一是当前 `(i,k,j)` 最内层每次 `k` 迭代仍要对栈上 `64x64` 暂存块做一次 `C` 的向量读和向量写（且 `B` 分块仍带着 4096B 原始行距，导致第 7 行仍有 52.45 M 次 L1d miss 由 L2 兜底），尚未实现 BLAS 常见的寄存器驻留微内核（例如用 12 个 `ymm` 寄存器一直持有 `6x16` 的 `C` 子块直到 `K` 循环结束才写回一次）和 `B` 块连续 Packing；二是 MLIR 默认生成的 `arith.mulf + arith.addf` 没有附带 `fastmath<contract>`，后端严格按 IEEE-754 生成了分开的 `vmulps + vaddps`，没有合并成单条 `vfmadd` 指令。

## 目前已知的局限

1. 向量化方式：目前走的是 `Linalg -> SCF Loops -> LLVM`，依赖 LLVM 后端 `LoopVectorize` 自动向量化。如果面向没有通用自动向量化兜底的 AI 加速卡/NPU 后端，需要在 MLIR `Linalg` 层显式做向量化降到 `Vector` 方言（或结合 `Transform` 方言组织调度），再映射到硬件向量/矩阵单元。
2. 根消费者的匹配范围：`LinalgTileAndFusePass` 目前按遍历顺序选取函数内最后一个非 `Fill` 的 `LinalgOp` 作为切分起点，只对单条算子链有效；如果同一个函数内存在多条互不相连的算子链，需要改为收集所有无下游 `Linalg` 用户的末端节点逐一分块融合。
3. 转置处理：冗余转置消除目前写成了单独的 `OptimizeTGraphPass`（按 MLIR 惯例也可直接挂在 `TransposeOp` 的 `hasCanonicalizer` 上）；此外，消冗后保留下来的单次转置（如 `A @ B^T`）目前仍会降级成一个独立的 $O(N^2)$ 搬运 `linalg.generic`，尚未直接折叠进 `matmul` 的 `indexing_map`。
