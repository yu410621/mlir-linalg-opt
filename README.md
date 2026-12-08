# mlir-linalg-opt

基于 LLVM/MLIR（C++17）构建的 Out-of-Tree 张量计算图降级、算子融合、三维缓存分块与代码生成实验仓库。

本项目围绕典型深度学习计算子图 `Y = ReLU(A @ B^T + Bias)`，从零搭建独立的命令行编译驱动器 `tgraph-opt`：通过 TableGen（ODS）定义高层 `tgraph` 张量方言与形状不变量校验器（Verifier），在中端依次实现图级转置代数消冗、基于仿射映射（`AffineMap`）的 `Linalg` 结构化降级、`Tensor` 层逐元素融合与三维 `SCF Tile-and-Fuse` 分块融合，再衔接 `One-Shot Bufferization`、循环缓冲外提与栈上暂存块提升（`memref.alloca`），最终降级至 LLVM Dialect 并通过 `mlir-runner` JIT 执行引擎完成端到端数值与性能验证。

---

## 1. 实验软硬件环境

| 项目 | 参数规格 |
| :--- | :--- |
| **CPU** | Intel Core i9-14900K（P-Core 单核 L1d Cache `48 KiB`，L2 Cache `2 MiB`，共享 L3 Cache `36 MiB`） |
| **LLVM / MLIR 基线** | `LLVM / MLIR 23.1.5`（Release + Assertions，启用 `mlir-opt` / `mlir-runner` / `llvm-lit` / `FileCheck`） |
| **构建工具链** | Ubuntu 24.04 · `Clang 18.1.3` · C++17 · CMake `>= 3.20` · Ninja |

---

## 2. 目录结构与快速复现

```text
mlir-linalg-opt/
├── CMakeLists.txt
├── include/TGraph/
│   ├── TGraphDialect.{td,h}       # tgraph 方言声明
│   ├── TGraphOps.{td,h}           # ODS 定义 4 个核心算子 (matmul / add / relu / transpose)
│   └── TGraphPasses.{td,h}        # Pass 与参数选项 TableGen 声明
├── lib/TGraph/
│   ├── TGraphDialect.cpp          # 方言初始化注册
│   ├── TGraphOps.cpp              # 静态/动态维度兼容的形状与广播规则 Verifier
│   ├── OptimizeTGraphPass.cpp     # 图级代数优化：恒等转置折叠、双重转置对合消除（含多路扇出安全）
│   ├── ConvertTGraphToLinalg.cpp  # DialectConversion：降级至 DPS 风格 linalg.matmul / linalg.generic
│   ├── LinalgTileAndFusePass.cpp  # Tensor 层单消费者逐元素融合 + [M, N] 消费者分块融合 + K 维归约切分
│   └── Pipelines.cpp              # 注册可参数化配置的端到端 --tgraph-to-llvm 编译管线
├── tgraph-opt/
│   └── tgraph-opt.cpp             # 模块化编译驱动器入口（挂载 TilingInterface 外部模型）
├── test/TGraph/                   # 9 项 llvm-lit + FileCheck 自动化回归与 JIT 真值测试
└── benchmarks/
    └── bench_tile_fuse.py         # 基于 @rtclock() 机器码内计时的 CPU 分块融合消融测试脚本
```

```bash
# 1. 配置并编译 tgraph-opt（需指向本地已构建的 LLVM/MLIR build 目录）
cmake -S . -B build -G Ninja \
  -DCMAKE_C_COMPILER=/usr/bin/clang \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DMLIR_DIR=$HOME/work/llvm-project/build/lib/cmake/mlir \
  -DLLVM_DIR=$HOME/work/llvm-project/build/lib/cmake/llvm \
  -DMLIR_INCLUDE_TESTS=ON \
  -DLLVM_EXTERNAL_LIT=$HOME/work/llvm-project/build/bin/llvm-lit

# 2. 运行全部 9 项 lit + FileCheck 回归与端到端数值测试
ninja -C build check-tgraph

# 3. 复现 512x512 与 1024x1024 CPU 分块融合性能消融实验
python3 benchmarks/bench_tile_fuse.py
```

---

## 3. 端到端编译管线架构（`--tgraph-to-llvm`）

```text
TGraph Tensor IR  (tgraph.transpose / matmul / add / relu)
   │
   ▼  [1] OptimizeTGraphPass (OpRewritePattern + Pure DCE)
消除恒等转置 perm=[0,1] 与对合双重转置 transpose(transpose(x)) -> x
   │
   ▼  [2] ConvertTGraphToLinalgPass (DialectConversion, TGraph 100% 清零)
转为 DPS 风格 Linalg on Tensors；2D+1D Bias 采用仿射映射 (d0, d1) -> (d1) 零拷贝行广播
   │
   ▼  [3] LinalgTileAndFusePass (严格置于 Bufferization 之前的纯值语义 Tensor 层)
单消费者 Add+ReLU 合并 ──▶ [tileM, tileN] 切分消费者并逆向融合 MatMul/Fill ──▶ [0, 0, tileK] 归约维切分
   │
   ▼  [4] One-Shot Bufferization + BufferLoopHoisting + PromoteBuffersToStack + Deallocation
不可变 tensor 原地转换为 memref；分块累加暂存块外提至循环外并提升为 64B 对齐栈内存 memref.alloca
   │
   ▼  [5] Linalg-to-Loops ──▶ ExpandStridedMetadata ──▶ SCF-to-CF ──▶ LLVM Dialect ──▶ mlir-runner (--O3)
生成嵌套循环与裸指针算术指令，JIT 编译为原生机器码执行
```

### 关键工程设计取舍
1. **在 `Bufferization` 之前执行分块与融合**：在 `tensor` 值语义层不存在指针别名（Pointer Aliasing），可直接依托 SSA `Def-Use` 链与上游 `TilingInterface` / `scf::tileConsumerAndFuseProducersUsingSCF` 安全完成跨算子切片融合；若推迟至 `memref` 层则受制于复杂的内存别名分析。
2. **消除循环内临时堆内存分配**：分块融合后，原本 `[M, N]`（如 `1024x1024` 下 `4 MB`）的 `MatMul` 中间缓冲收缩为 `[tileM, tileN]`（`16x16` 下仅 `1 KB`）的局部累加块。管线串联 `BufferLoopHoisting` 与 `PromoteBuffersToStack` 将其外提至函数入口并提升为单块 CPU 栈内存（`memref.alloca`），消除了分块循环内的反复 `malloc/free` 调用，同时避免循环内 `alloca` 引起的栈指针累加增长。

---

## 4. CPU 缓存分块融合消融实验与体系结构分析

使用 `libmlir_c_runner_utils.so` 提供的 `@rtclock()` 在 `mlir-runner --O3` JIT 编译后的机器码内部测量单线程纯内核耗时（排除编译期与 JIT 启动开销），在 `512x512` 与 `1024x1024` FP32 子图 `Y = ReLU(A @ B + Bias)` 上的实测结果如下：

### 4.1 `512x512` FP32 实测结果

| Configuration | Avg Latency | Throughput | Speedup |
| :--- | ---: | ---: | ---: |
| Unfused Untiled (Baseline) | 91.02 ms | 2.95 GF/s | 1.00x |
| Elementwise Fused Only | 86.68 ms | 3.10 GF/s | 1.05x |
| 2D Tile+Fuse (32x32, K=0) | 88.99 ms | 3.02 GF/s | 1.02x |
| **3D Tile+Fuse (16x16x16)** | **9.62 ms** | **27.96 GF/s** | **9.46x** |
| 3D Tile+Fuse (32x32x32) | 13.68 ms | 19.67 GF/s | 6.66x |
| 3D Tile+Fuse (64x64x64) | 73.87 ms | 3.64 GF/s | 1.23x |

### 4.2 `1024x1024` FP32 实测结果

| Configuration | Avg Latency | Throughput | Speedup |
| :--- | ---: | ---: | ---: |
| Unfused Untiled (Baseline) | 1529.50 ms | 1.41 GF/s | 1.00x |
| Elementwise Fused Only | 1682.06 ms | 1.28 GF/s | 0.91x |
| 2D Tile+Fuse (32x32, K=0) | 1648.10 ms | 1.30 GF/s | 0.93x |
| **3D Tile+Fuse (16x16x16)** | **98.82 ms** | **21.75 GF/s** | **15.48x** |
| 3D Tile+Fuse (32x32x32) | 136.06 ms | 15.80 GF/s | 11.24x |
| 3D Tile+Fuse (64x64x64) | 860.94 ms | 2.50 GF/s | 1.78x |

### 4.3 核心性能拐点剖析
1. **为何仅做逐元素融合或 `2D Tile+Fuse (K=0)` 几乎无加速（`~0.9x–1.05x`）？**
   在 `O(N^3)` 矩阵乘主导的子图中，逐元素阶段仅占 `O(N^2)` 访存。`ConvertLinalgToLoops` 生成默认循环顺序 `i -> j -> k`，当归约维 `K=1024` 未切分（`K=0`）时，最内层循环沿行优先右矩阵 `B[k, j]` 的列方向跨步访问，单步跨度高达 `1024 * 4B = 4096 Bytes`（恰好跨一页虚拟内存），导致严重的 **L1d Cache 与 DTLB 抖动（Thrashing）**，并阻碍后端 LLVM `-O3` 对内层循环进行 SIMD 向量化。
2. **为何引入归约维切分后 `3D Tile+Fuse (16x16x16)` 单核吞吐暴涨 `9.46x` / `15.48x`（达 `21.75–27.96 GF/s`）？**
   * `16x16x16` 下 `A_tile + B_tile + C_tile` 三个子块工作集总计仅 `3 * 1 KB = 3 KB`（`32x32x32` 下为 `12 KB`），完全驻留于 P-Core `48 KiB` L1 数据缓存与少量 DTLB 表项内；
   * 固定小边界内层循环使 LLVM `-O3` 后端成功实施循环展开与 AVX2/FMA 自动向量化；
   * 累加完毕的 `1 KB` 栈上暂存块趁热在 L1 Cache 内直接执行融合后的 `Bias Add + ReLU` 并写回结果切片，彻底消除了 `4 MB`（`1024x1024`）中间结果矩阵的主存往返。
3. **为何分块继续放大至 `64x64x64` 时性能显著回落（`15.48x → 1.78x`）？**
   `64x64x64` 下三个子块体积增至 `3 * 16 KB = 48 KiB`，触及单核 `48 KiB` L1d 容量天花板，且 `B_tile` 跨越 64 个 `4 KB` 页对齐地址引发高比例 **Cache 组相联冲突缺失（Conflict Miss）与 TLB Miss**，导致吞吐回落。

---

## 5. 自动化回归测试矩阵（`test/TGraph/`）

| 测试用例 | 覆盖检验点 |
| :--- | :--- |
| `ops-roundtrip.mlir` | 4 个 `tgraph` 算子的自定义汇编格式解析与打印往返一致性 |
| `ops-invalid.mlir` | `-verify-diagnostics` 反向测试：校验 `K` 维失配、1D Bias 长度失配与转置形状失配拦截 |
| `optimize-transpose.mlir` | 双重转置对合消除、恒等转置消除及**多消费者扇出节点安全保留** |
| `lower-to-linalg.mlir` | `TGraph` 100% 合法化清零校验及 `(d0, d1) -> (d1)` 行广播 `AffineMap` 生成验证 |
| `fuse-elementwise.mlir` | `Bias Add` 与 `ReLU` 合并为单 `linalg.generic` 计算体校验 |
| `tile-and-fuse.mlir` | 三层 `scf.for` 空间维融合 + `K` 维归约切分结构校验 |
| `buffer-stack-scratchpad.mlir` | 分块暂存缓冲外提至循环外并提升为 `memref.alloca`（循环内零 `memref.alloc`）校验 |
| `e2e-matmul-bias-relu.mlir` | 非方阵含冗余转置子图的 `--tgraph-to-llvm` + `mlir-runner` 端到端真值验证 |
| `e2e-unaligned-tile-and-fuse.mlir` | 非分块整数倍维度（`35x50 @ 50x45`, `tile=16`）残余边界块（`affine.min`）端到端数值验证 |