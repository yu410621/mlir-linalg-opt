# mlir-linalg-opt

基于 LLVM/MLIR（C++17）构建的 Out-of-Tree 张量计算图降级、算子融合、三维缓存分块与代码生成实验仓库。

本项目围绕典型深度学习计算子图（通用形式 `Y = ReLU(A @ B + Bias)`，端到端测试同时覆盖含转置子图 `Y = ReLU(A @ B^T + Bias)`），从零搭建独立编译驱动器 `tgraph-opt`：使用 TableGen（ODS）定义高层 `tgraph` 方言与形状校验器（Verifier），在中端依次实现图级转置消冗、基于仿射映射（`AffineMap`）的 `Linalg` 结构化降级、`Tensor` 层逐元素融合、三维 `SCF Tile-and-Fuse` 分块融合及 `(i,j,k) → (i,k,j)` 循环置换，再衔接 `One-Shot Bufferization`、循环缓冲外提与栈上 L1 暂存块提升（`memref.alloca`），最终降级至 LLVM IR 完成 JIT 执行与 Linux `perf` 硬件缓存计数器剖析。

---

## 1. 实验软硬件环境

| 项目 | 参数规格 |
| :--- | :--- |
| **CPU（绑核 P-Core `cpu0`）** | Intel Core i9-14900K（P-Core L1d `48 KiB` [12-way, 64 sets, 64B line]，L2 `2 MiB`，共享 L3 `36 MiB`） |
| **LLVM / MLIR 基线** | `LLVM / MLIR 23.1.5`（Release + Assertions）· `Clang 18.1.3` · C++17 · CMake + Ninja |
| **外部工业算子库对照** | `PyTorch 2.11.0` CPU 单线程后端（`Intel oneMKL / oneDNN v3.10.2`，`OMP_NUM_THREADS=1`） |

---

## 2. 目录结构与快速复现

```text
mlir-linalg-opt/
├── CMakeLists.txt
├── include/TGraph/
│   ├── TGraphDialect.{td,h}       # tgraph 方言声明
│   ├── TGraphOps.{td,h}           # ODS 定义 4 个核心算子 (matmul / add / relu / transpose)
│   └── TGraphPasses.{td,h}        # Pass 与消融参数选项 TableGen 声明
├── lib/TGraph/
│   ├── TGraphDialect.cpp          # 方言初始化注册
│   ├── TGraphOps.cpp              # 静态/动态维度兼容的形状与广播规则 Verifier
│   ├── OptimizeTGraphPass.cpp     # 图级代数优化：恒等转置折叠、双重转置对合消除（含多路扇出安全）
│   ├── ConvertTGraphToLinalg.cpp  # DialectConversion：降级至 DPS 风格 linalg.matmul / linalg.generic
│   ├── LinalgTileAndFusePass.cpp  # Tensor 层逐元素融合 + 三维 Tile-and-Fuse + (i,j,k)->(i,k,j) 循环置换
│   └── Pipelines.cpp              # 可参数化配置的端到端 --tgraph-to-llvm 编译管线
├── tgraph-opt/
│   └── tgraph-opt.cpp             # 模块化编译驱动器入口（挂载 TilingInterface 外部模型）
├── test/TGraph/                   # 10 项 llvm-lit + FileCheck 自动化回归与 JIT 真值测试
└── benchmarks/
    ├── bench_tile_fuse.py         # P-Core 绑核延时消融测试（含 Intel MKL 单线程对照）
    └── profile_perf_cache.py      # AOT 编译原生二进制并采集 perf stat L1d/IPC/dTLB 硬件计数器
```

```bash
# 1. 编译并运行全部 10 项 lit + FileCheck 回归测试
ninja -C build check-tgraph

# 2. 绑核 P-Core (cpu0) 运行消融基准测试与 Intel MKL 单线程对照
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 ~/work/venv-ai/bin/python3 benchmarks/bench_tile_fuse.py

# 3. 采集 AOT 机器码的 Linux perf 硬件缓存计数器（需 kernel.perf_event_paranoid <= 0）
~/work/venv-ai/bin/python3 benchmarks/profile_perf_cache.py
```

---

## 3. 端到端编译管线架构（`--tgraph-to-llvm`）

```text
TGraph Tensor IR  (tgraph.transpose / matmul / add / relu)
   │
   ▼  [1] OptimizeTGraphPass (OpRewritePattern + Pure DCE)
消除恒等转置 perm=[0,1] 与对合双重转置 transpose(transpose(x)) -> x（保留多消费者共享节点）
   │
   ▼  [2] ConvertTGraphToLinalgPass (DialectConversion, TGraph 100% 清零)
转为 DPS 风格 Linalg on Tensors；2D+1D Bias 采用仿射映射 (d0, d1) -> (d1) 零拷贝行广播
   │
   ▼  [3] LinalgTileAndFusePass (严格置于 Bufferization 之前的纯值语义 Tensor 层)
单消费者 Add+ReLU 合并 ──▶ [tileM, tileN] 切分消费者并融合 MatMul/Fill ──▶ [0,0,tileK] 归约切分 ──▶ (i,k,j) 置换
   │
   ▼  [4] One-Shot Bufferization + BufferLoopHoisting + PromoteBuffersToStack + Deallocation
tensor 原地转换为 memref；分块累加块外提至循环外并提升为单块 64B 对齐栈内存 memref.alloca（L1d 驻留）
   │
   ▼  [5] Linalg-to-Loops ──▶ ExpandStridedMetadata ──▶ SCF-to-CF ──▶ LLVM Dialect ──▶ mlir-runner (--O3)
```

---

## 4. P-Core 绑核消融实验与 `perf stat` 硬件微架构归因

所有延时测试均通过 `taskset -c 0` 绑定于同一颗 P-Core，使用 `@rtclock()` 在 JIT 机器码内计时并重复采样取 `均值 ± 标准差`；计算子图为无转置标准形 `Y = ReLU(A @ B + Bias)`。

### 4.1 `512x512` 与 `1024x1024` FP32 消融结果（对标朴素基线、循环交换强基线与 Intel MKL 单核）

#### `512x512` FP32
| Configuration | Latency (mean±std) | Throughput | vs Naive(ijk) | vs Untiled(ikj) | %MKL-1T |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. Naive `(i,j,k)` Unfused Untiled | 59.44 ± 0.80 ms | 4.52 GF/s | 1.00x | - | 3.7% |
| 2. Loop Interchange Only `(i,k,j)` Unfused | 4.02 ± 0.01 ms | 66.92 GF/s | 14.79x | 1.00x | 54.1% |
| 3. 2D Tile+Fuse (`32x32, K=0, i,j,k`) | 56.62 ± 0.07 ms | 4.75 GF/s | 1.05x | 0.07x | 3.8% |
| 4. 3D Tile Only (`16^3, i,j,k`, No Fusion) | 4.72 ± 0.06 ms | 57.00 GF/s | 12.60x | 0.85x | 46.1% |
| **5. 3D Tile+Fuse (`16^3, i,j,k`)** | **3.78 ± 0.01 ms** | **71.06 GF/s** | **15.71x** | **1.06x** | **57.4%** |
| 6. 3D Tile+Fuse (`32^3, i,j,k`) | 4.39 ± 0.03 ms | 61.26 GF/s | 13.54x | 0.92x | 49.5% |
| 7. 3D Tile+Fuse (`64^3, i,j,k`) | 53.84 ± 0.11 ms | 5.00 GF/s | 1.10x | 0.07x | 4.0% |
| 8. 3D Tile+Fuse + `(i,k,j)` (`64^3`) | 5.52 ± 0.01 ms | 48.76 GF/s | 10.78x | 0.73x | 39.4% |
| **Ref: PyTorch CPU (1-Thread Intel MKL)** | **2.17 ± 0.01 ms** | **123.75 GF/s** | **27.35x** | **1.85x** | **100.0%** |

#### `1024x1024` FP32
| Configuration | Latency (mean±std) | Throughput | vs Naive(ijk) | vs Untiled(ikj) | %MKL-1T |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. Naive `(i,j,k)` Unfused Untiled | 3014.36 ± 5.96 ms | 0.71 GF/s | 1.00x | - | 0.5% |
| 2. Loop Interchange Only `(i,k,j)` Unfused | 86.51 ± 0.22 ms | 24.85 GF/s | 34.84x | 1.00x | 17.0% |
| 3. 2D Tile+Fuse (`32x32, K=0, i,j,k`) | 3171.19 ± 32.08 ms | 0.68 GF/s | 0.95x | 0.03x | 0.5% |
| 4. 3D Tile Only (`16^3, i,j,k`, No Fusion) | 54.58 ± 1.20 ms | 39.39 GF/s | 55.23x | 1.59x | 27.0% |
| 5. 3D Tile+Fuse (`16^3, i,j,k`) | 46.57 ± 0.20 ms | 46.16 GF/s | 64.73x | 1.86x | 31.7% |
| 6. 3D Tile+Fuse (`32^3, i,j,k`) | 50.96 ± 0.21 ms | 42.18 GF/s | 59.15x | 1.70x | 28.9% |
| 7. 3D Tile+Fuse (`64^3, i,j,k`) | 401.16 ± 1.22 ms | 5.36 GF/s | 7.51x | 0.22x | 3.7% |
| **8. 3D Tile+Fuse + `(i,k,j)` (`64^3`)** | **26.29 ± 0.05 ms** | **81.76 GF/s** | **114.65x** | **3.29x** | **56.1%** |
| **Ref: PyTorch CPU (1-Thread Intel MKL)** | **14.74 ± 0.07 ms** | **145.84 GF/s** | **204.51x** | **5.87x** | **100.0%** |

---

### 4.2 Linux `perf stat` 硬件计数器实证（AOT `-O3 -march=native`，单次 `1024x1024` 均值）

将 `--tgraph-to-llvm` 产物经 `mlir-translate | clang -O3 -march=native` AOT 编译为独立原生可执行文件（彻底剥离 JIT 编译期噪声），在 P-Core `cpu0` 采集硬件 PMU 计数：

| Configuration | Instructions | IPC | L1d Loads | L1d Misses (Rate) | dTLB Misses |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. Naive `(i,j,k)` Unfused | 5424.9 M | 0.33 | 2160.3 M | 1025.00 M (47.45%) | 0.009 M |
| 2. Untiled `(i,k,j)` Unfused | 468.5 M | 0.99 | 270.2 M | 32.14 M (11.90%) | 0.001 M |
| 3. 3D Tile+Fuse (`16^3, i,j,k`) | 644.2 M | 2.42 | 359.2 M | 27.68 M (7.71%) | 0.002 M |
| 4. 3D Tile+Fuse (`32^3, i,j,k`) | 645.6 M | 2.30 | 299.8 M | 86.26 M (28.77%) | 0.002 M |
| 5. 3D Tile+Fuse (`64^3, i,j,k`) | 3919.3 M | 1.81 | 2166.0 M | 1025.80 M (47.36%) | 0.008 M |
| 6. 3D Tile Only (`64^3, i,k,j`, No Fusion) | 729.7 M | 2.63 | 359.9 M | 21.54 M (5.98%) | 0.004 M |
| **7. 3D Tile+Fuse (`64^3, i,k,j`)** | **361.0 M** | **2.51** | **153.6 M** | **51.13 M (33.29%)** | **0.002 M** |

### 4.3 核心微架构与编译机理结论（基于 `perf`、`-Rpass` 与汇编实证）

1. **剥离 `(i,k,j)` 强基线后的分块收益**：
   * 仅将朴素 `(i,j,k)` 置换为连续访存 `(i,k,j)`（未分块），即可在 `1024x1024` 上激活 8 路 AVX2 向量化，指令数从 `5424.9 M` 降至 `468.5 M`，吞吐从 `0.71 GF/s` 升至 `24.85 GF/s`。
   * 但 `1024x1024` 三矩阵工作集（`12 MB`）超出单核 `2 MiB` L2 Cache，未分块 `(i,k,j)` 的 IPC 受限于 `0.99`；进一步叠加三维分块与栈暂存块融合（`64^3, i,k,j`）后，**相对未分块 `(i,k,j)` 强基线继续提速 `3.29x` 达 `81.76 GF/s`（Intel MKL 单核性能的 `56.1%`）**。
2. **融合与栈暂存块（Stack Scratchpad）的联合收益分析**：
   * 在 `64^3 (i,k,j)` 的 `perf` 对比（Row 6 vs Row 7）中，总指令数从 `729.7 M` 降至 `361.0 M`、L1d 加载从 `359.9 M` 降至 `153.6 M`。由于 $O(N^2)$ 逐元素尾声仅占千万级指令，结合 `-Rpass=loop-vectorize` 诊断（向量交织度从 `interleave=2` 升至 `interleave=4`）可推断：该联合收益主要源于生产者-消费者融合促成了独立、连续、静态形状且 64B 对齐的 `memref<64x64xf32>` 栈暂存块分配（等效于对累加块 `C` 做局部 Packing，改善了后端向量化代码形态），同时省去了尾声阶段的主存往返（在 `16^3 i,j,k` 下融合组合带来 `+17.2%` [1024] 与 `+24.7%` [512] 的耗时缩减）。
3. **无混杂填充对照实验与 `-Rpass` 实证 `(i,j,k)` 的性能退化**：
   * **4096B 步长 L1d 12 路组冲突（`N=1088` 无边界混杂验证）**：P-Core 的 `48 KiB` L1d 为 `12-way × 64 sets × 64B`（单路跨度 `4096 B`）。`N=1024` 时 `B` 行距正好 `4096 B`，同列元素落入同一 Cache Set（`16^3` 产生 `27.68 M` 次 Miss；`32^3` 在相同指令数 `~645 M` / `300.2 M` Loads 下激增至 `86.26 M` 次 Miss，`41.00 GF/s`）。选用同时整除 `16/32/64`（无 `affine.min` 边界块混杂）的 **`N=1088`（行距 `4352 B` 错开组索引）**做对照：`32^3` 保持完全相同的向量化形态（`775.8 M` 指令 / `360.0 M` Loads），而 **L1d Miss 从 `85.35 M (28.43%)` 骤降 34.7 倍至 `2.46 M (0.68%)`，吞吐跃升至 `65.51 GF/s`**（`16^3` 与 `64^3` 的绝对 L1d Miss 亦分别降至 `5.62 M` 与 `2.60 M`），严格坐实了组冲突机理。
   * **向量化失败实证（`-Rpass-missed=loop-vectorize`）**：`32^3 (i,j,k)` 因内层 `k=32` 完全展开使 `j` 暴露为最内层循环而完成 8 路向量化；升至 `64^3 (i,j,k)` 时，`k=64` 未被完全展开导致 `LoopVectorize` 报 `loop not vectorized` 回退为标量代码（指令数增至 `3919.3 M`）。切换为 `(i,k,j)` 后最内层变为连续 `j` 维，恢复满幅向量化并达 `81.76 GF/s`（此时 `51.13 M` 绝对 L1d Miss 来自 `B` 分块组冲突并由 L2 承接，保持 `IPC = 2.51`）。
4. **与 Intel MKL 单核天花板（`145.84 GF/s`）的剩余差距分析**：
   * **寄存器级累加微内核与 B Packing 缺失（主因）**：当前 `(i,k,j)` 内层每次 `k` 迭代仍需对 L1 栈暂存块执行 `C` 的向量 `Load + Store`（受限于 L1 访存端口与每 MAC 约 2.7 条指令开销），尚未引入 BLAS 级 `6×16` 寄存器驻留微内核（将 `C` 保活于 `ymm` 寄存器直至 `K` 循环结束仅写回一次）及 `B` 子块连续 Packing；
   * **浮点融合乘加契约（前提条件）**：MLIR 默认 `arith.mulf + arith.addf` 未附带 `fastmath<contract>`，后端遵循严格 IEEE-754 生成 `vmulps + vaddps`；未来只有在引入寄存器驻留微内核消除 `C` 的内层 Load/Store 后，开启 FMA 契约（`vfmadd231ps`）才能充分兑现算术端口峰值。

---

## 5. 自动化回归测试矩阵（`test/TGraph/`，10 项全绿）

| 测试用例 | 覆盖检验点 |
| :--- | :--- |
| `ops-roundtrip.mlir` | 4 个 `tgraph` 算子的自定义汇编格式解析与打印往返一致性 |
| `ops-invalid.mlir` | `-verify-diagnostics` 反向测试：校验 `K` 维失配、1D Bias 长度失配与转置形状失配拦截 |
| `optimize-transpose.mlir` | 双重转置对合消除、恒等转置消除及**多消费者扇出节点安全保留** |
| `lower-to-linalg.mlir` | `TGraph` 100% 合法化清零校验及 `(d0, d1) -> (d1)` 行广播 `AffineMap` 生成验证 |
| `fuse-elementwise.mlir` | `Bias Add` 与 `ReLU` 合并为单 `linalg.generic` 计算体校验 |
| `tile-and-fuse.mlir` | 三层 `scf.for` 空间维融合 + `K` 维归约切分结构校验 |
| `interchange-ikj.mlir` | `linalg.matmul` 泛化与 `{0, 2, 1}`（`i,j,k → i,k,j`）连续访存映射变换校验 |
| `buffer-stack-scratchpad.mlir` | 分块暂存块外提至循环外并提升为 `memref.alloca`（循环内零 `memref.alloc`）校验 |
| `e2e-matmul-bias-relu.mlir` | 非方阵含冗余转置子图的 `--tgraph-to-llvm` + `mlir-runner` 端到端真值验证 |
| `e2e-unaligned-tile-and-fuse.mlir` | 非分块整数倍维度（`35x50 @ 50x45`, `tile=16`）残余边界块（`affine.min`）端到端数值验证 |