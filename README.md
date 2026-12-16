# mlir-linalg-opt

基于 MLIR 的小型算子编译管线：用自定义 `tgraph` 方言描述 `Y = ReLU(A @ B + Bias)`，逐级降到 Linalg → SCF → LLVM。中间在 Tensor 层做融合、分块和循环交换，最后在 x86 单核上用 `perf` 和 `-Rpass` 报告逐项核对每一步优化的效果。

> 工程脚手架与初版代码借助 AI 生成；非均匀输入回归、基准重测、`perf` 计数与汇编分析在本机完成并核对。

## 概览

| 项 | 内容 |
| :--- | :--- |
| 输入 | `tgraph` 方言，4 个算子：`matmul`、`add`（支持 1D 偏置行广播）、`relu`、`transpose` |
| 自研 Pass | 冗余转置消除 → TGraph 转 Linalg → 逐元素融合 / 分块融合 / K 切分 / 循环交换 |
| 后端 | One-Shot Bufferize → 累加块提升到栈 → SCF / CF → LLVM Dialect → `mlir-runner` JIT 或 `clang` AOT |
| 测试 | 10 个 `lit + FileCheck` 用例；9 组编译配置在非对齐尺寸上逐元素对比 NumPy |
| 结果 | 1024² FP32 单核：0.68 → **68.05 GF/s**（100.1×），约为单线程 MKL 同算子的 52% |

**技术栈**

| 类别 | 使用 |
| :--- | :--- |
| 语言 | C++17、TableGen（ODS 算子定义、Pass 选项）、Python（基准与校验脚本） |
| 编译框架 | LLVM / MLIR 23.1.5（`llvmorg-23.1.5` 源码自编译，Release + Assertions） |
| MLIR 组件 | ODS + Verifier、DialectConversion、Greedy Pattern Rewrite、TilingInterface（`scf::tileConsumerAndFuseProducersUsingSCF`）、One-Shot Bufferization、PassPipelineRegistration |
| 构建 / 测试 | CMake + Ninja、`llvm-lit` + `FileCheck`、`-verify-diagnostics` |
| 分析 | `perf stat`（PMU 计数、`fp_arith_inst_retired` 浮点指令计数）、`perf annotate`、`-Rpass` / `-Rpass-missed=loop-vectorize`、反汇编 |
| 对照 | NumPy（数值正确性）、PyTorch 2.11 CPU 单线程 / oneMKL（性能上限参照） |

## 编译管线

```mermaid
flowchart TD
  A["tgraph 方言<br/>matmul / add / relu / transpose"] -->|"optimize-tgraph<br/>消除冗余转置"| B["tgraph<br/>（化简后）"]
  B -->|"convert-tgraph-to-linalg<br/>DialectConversion"| C["Linalg on Tensor<br/>fill + matmul + generic"]
  C -->|"tgraph-linalg-tile-and-fuse"| D["SCF 分块循环<br/>tile 内完成全部计算"]
  D -->|"one-shot-bufferize<br/>buffer-loop-hoisting<br/>promote-buffers-to-stack"| E["Linalg on MemRef<br/>累加块在栈上"]
  E -->|"linalg → loops<br/>scf → cf → llvm"| F["LLVM Dialect"]
  F --> G["mlir-runner --O3<br/>JIT 计时"]
  F --> H["mlir-translate + clang -O3<br/>AOT + perf"]
```

`tgraph-linalg-tile-and-fuse` 内部分四步，每一步都能用 Pass 选项单独开关，方便做消融：

```mermaid
flowchart LR
  S1["① 逐元素融合<br/>add + relu 合成一个 generic<br/>（只融单消费者）"] --> S2["② 空间分块融合<br/>以末端 generic 为根切 M×N<br/>把 matmul、fill<br/>拉进同一循环"]
  S2 --> S3["③ K 维切分<br/>只切融进来的 matmul<br/>（消费者本身没有 K 维）"]
  S3 --> S4["④ 循环交换<br/>matmul 泛化为 generic<br/>(i,j,k) → (i,k,j)"]
```

第 ② 步之后的 IR 结构如下（简化示意，以 `test/TGraph/tile-and-fuse.mlir` 的 CHECK 为准）：

```mlir
scf.for %i = ... step %c32 {                  // M 方向 tile
  scf.for %j = ... step %c32 {                // N 方向 tile
    %acc = linalg.fill ... -> tensor<32x32xf32>
    %mm  = scf.for %k = ... step %c32 {       // ③ K 切分
      linalg.matmul ... -> tensor<32x32xf32>
    }
    %y = linalg.generic ins(%mm, %bias_tile : tensor<32x32xf32>, tensor<32xf32>) {
      arith.addf ... ; arith.maximumf ...     // Bias + ReLU 在 tile 内完成
    }
    tensor.insert_slice %y into ... : tensor<32x32xf32> into tensor<128x128xf32>
  }
}
```

Bufferize 之后，tile 的累加块被 `BufferLoopHoisting` 提到循环外，再由 `PromoteBuffersToStack` 换成 `memref.alloca`（见 `buffer-stack-scratchpad.mlir`），整个计算过程中不再有堆分配。

## 目录结构

```text
mlir-linalg-opt/
├── include/TGraph/               # 方言、算子、Pass 选项（TableGen）
├── lib/TGraph/
│   ├── TGraphOps.cpp             # Verifier：形状、元素类型、1D 偏置广播，兼容 ? 维度
│   ├── OptimizeTGraphPass.cpp    # 恒等转置、双重转置消除；扇出时保留共享节点
│   ├── ConvertTGraphToLinalg.cpp # tgraph → linalg.matmul / linalg.generic（DPS 风格）
│   ├── LinalgTileAndFusePass.cpp # 融合、分块、K 切分、循环交换
│   └── Pipelines.cpp             # --tgraph-to-llvm 端到端管线
├── tgraph-opt/                   # opt 驱动：注册方言、Pass、TilingInterface 外部模型
├── test/TGraph/                  # 10 个 lit + FileCheck 用例
└── benchmarks/
    ├── bench_tile_fuse.py        # NumPy 全矩阵校验 + 单核耗时消融
    └── profile_perf_cache.py     # AOT 编译 + perf stat 采样
```

## 构建与运行

依赖一份已经构建好的 LLVM/MLIR 23.1.5（`LLVM_ENABLE_PROJECTS="clang;mlir"`，需要 `llvm-lit`、`FileCheck`、`mlir-runner`、`clang`）。

```bash
export LLVM_BUILD_DIR=$HOME/work/llvm-project/build

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMLIR_DIR=$LLVM_BUILD_DIR/lib/cmake/mlir \
  -DLLVM_EXTERNAL_LIT=$LLVM_BUILD_DIR/bin/llvm-lit
ninja -C build check-tgraph                 # 10 个回归用例

pip install numpy torch tabulate

# 先在 35x50 @ 50x45 上校验 9 组配置，再测 512 / 1024
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 python3 benchmarks/bench_tile_fuse.py

# PMU 采样（需要 kernel.perf_event_paranoid <= 0）
python3 benchmarks/profile_perf_cache.py            # N = 1024
python3 benchmarks/profile_perf_cache.py --n 1088   # 组冲突对照：行距 4352 B
```

单独跑某一步：

```bash
build/bin/tgraph-opt test/TGraph/tile-and-fuse.mlir \
  --pass-pipeline="builtin.module(convert-tgraph-to-linalg,func.func(tgraph-linalg-tile-and-fuse{tile-sizes=32,32 tile-k=32 interchange-ikj=false}),canonicalize,cse)"

# 端到端：tile 大小、融合、循环交换都是管线选项
build/bin/tgraph-opt input.mlir --tgraph-to-llvm="tile-m=64 tile-n=64 tile-k=64 interchange-ikj=true"
```

## 测试环境

- CPU：Intel i9-14900K，测量固定在 P-Core `cpu0`（`taskset -c 0`）
  - P-Core L1d 48 KiB，12 路 × 64 组，64 B 行；私有 L2 2 MiB；共享 L3 36 MiB
  - AVX2 + FMA，无 AVX-512；两个 FMA 端口，单核 FP32 峰值 32 FLOP/cycle
  - 按 `perf` 周期数与耗时推算，测试时运行在约 5.4 GHz，对应单核峰值约 173 GF/s
- 工具链：LLVM / MLIR 23.1.5。系统 Clang 18.1.3 只用于编译 `tgraph-opt` 本身；被测代码由 `mlir-runner` JIT 或自编译的 23.1.5 版 `clang` 生成
- 基线：PyTorch 2.11.0 CPU，`torch.set_num_threads(1)`，matmul 走 oneMKL
- 正确性：输入按行列坐标在运行时生成，避免常量折叠掩盖下标错误；9 组配置在 `35x50 @ 50x45` 上与 NumPy 逐元素一致（`max_abs_err = 9.16e-05`）。测量程序给 `@kernel` 写的 `noinline` 在 LLVM 23 下没有生效，见关键问题 7

## 性能结果

### 1. 单核耗时消融（1024×1024 FP32，`mlir-runner --O3`，5 轮均值）

| # | 配置 | 循环序 | 分块 M,N,K | 融合 | 耗时 (ms) | GF/s | 相对朴素 | 占 MKL |
| :-- | :--- | :-- | :-- | :-- | --: | --: | --: | --: |
| 1 | 朴素 | i,j,k | — | 否 | 3162.43 ± 12.14 | 0.68 | 1.00× | 0.5% |
| 2 | 只做循环交换 | i,k,j | — | 否 | 88.85 ± 1.13 | 24.19 | 35.59× | 18.4% |
| 3 | 只切空间维 | i,j,k | 32,32,— | 是 | 3512.62 ± 83.92 | 0.61 | 0.90× | 0.5% |
| 4 | 只分块不融合 | i,j,k | 16³ | 否 | 58.38 ± 0.54 | 36.82 | 54.17× | 28.0% |
| 5 | 分块 + 融合 | i,j,k | 16³ | 是 | 49.08 ± 0.31 | 43.80 | 64.44× | 33.4% |
| 6 | 分块 + 融合 | i,j,k | 32³ | 是 | 53.82 ± 0.41 | 39.94 | 58.76× | 30.4% |
| 7 | 分块 + 融合 | i,j,k | 64³ | 是 | 413.61 ± 1.18 | 5.20 | 7.65× | 4.0% |
| **8** | **分块 + 融合 + 交换** | **i,k,j** | **64³** | **是** | **31.59 ± 0.23** | **68.05** | **100.11×** | **51.8%** |
| 9 | 只分块不融合 + 交换 | i,k,j | 64³ | 否 | 53.21 ± 0.16 | 40.40 | 59.44× | 30.8% |
| — | PyTorch matmul + bias + relu | | | | 16.37 ± 0.11 | 131.31 | | 100% |
| — | PyTorch 纯 sgemm | | | | 13.55 ± 0.07 | 158.52 | | 120.7% |

“融合”指 producer 融合与逐元素融合两个开关同时打开或同时关闭。

<details>
<summary>512×512 结果</summary>

| # | 配置 | 耗时 (ms) | GF/s | 相对朴素 | 相对仅交换 | 占 MKL |
| :-- | :--- | --: | --: | --: | --: | --: |
| 1 | 朴素 (i,j,k) | 63.30 ± 3.14 | 4.25 | 1.00× | — | 3.6% |
| 2 | 只做循环交换 (i,k,j) | 4.11 ± 0.02 | 65.47 | 15.41× | 1.00× | 54.9% |
| 3 | 只切空间维 32×32 | 58.75 ± 0.19 | 4.58 | 1.08× | 0.07× | 3.8% |
| 4 | 只分块不融合 16³ | 5.32 ± 0.19 | 50.51 | 11.89× | 0.77× | 42.4% |
| 5 | 分块 + 融合 16³ | 4.05 ± 0.04 | 66.34 | 15.61× | 1.01× | 55.7% |
| 6 | 分块 + 融合 32³ | 4.50 ± 0.02 | 59.70 | 14.05× | 0.91× | 50.1% |
| 7 | 分块 + 融合 64³ | 55.10 ± 0.36 | 4.88 | 1.15× | 0.07× | 4.1% |
| 8 | 分块 + 融合 + 交换 64³ | 5.64 ± 0.02 | 47.67 | 11.22× | 0.73× | 40.0% |
| 9 | 只分块不融合 + 交换 64³ | 6.51 ± 0.02 | 41.32 | 9.72× | 0.63× | 34.7% |
| — | PyTorch matmul + bias + relu | 2.26 ± 0.01 | 119.17 | 28.05× | 1.82× | 100% |
| — | PyTorch 纯 sgemm | 1.71 ± 0.00 | 157.29 | 37.09× | 2.41× | 132.0% |

</details>

### 2. PMU 计数（1024×1024，AOT `clang -O3 -march=native`，每次 kernel 调用的均值）

| 配置 | 指令数 | IPC | L1d 加载 | L1d 未命中（率） | dTLB 未命中 |
| :--- | --: | --: | --: | --: | --: |
| 朴素 (i,j,k) | 5549.2 M | 0.33 | 2190.2 M | 1026.66 M（46.88%） | 0.061 M |
| 只做循环交换 (i,k,j) | 473.8 M | 0.98 | 271.6 M | 31.04 M（11.43%） | 0.004 M |
| 分块 + 融合 16³ (i,j,k) | 649.7 M | 2.43 | 360.3 M | 27.90 M（7.74%） | 0.005 M |
| 分块 + 融合 32³ (i,j,k) | 649.7 M | 2.20 | 300.6 M | 86.49 M（28.77%） | 0.005 M |
| 分块 + 融合 64³ (i,j,k) | 3938.3 M | 1.76 | 2170.2 M | 1027.01 M（47.32%） | 0.038 M |
| 只分块不融合 64³ (i,k,j) | 733.7 M | 2.54 | 360.7 M | 25.94 M（7.19%） | 0.006 M |
| 分块 + 融合 64³ (i,k,j) | 364.3 M | 2.45 | 154.1 M | 52.45 M（34.03%） | 0.004 M |

两张表测的不是同一份机器码：耗时表来自 `mlir-runner` JIT，PMU 表来自 AOT 二进制（按总计数除以迭代次数折算，含少量输入初始化的均摊）。前几个配置由周期数和耗时推算出的频率都在 5.4 GHz 左右；最佳配置按同样频率推算，AOT 版本约 27.5 ms，比 JIT 计时的 31.6 ms 快一些。AOT 二进制里 `@kernel` 实际被内联进了 `main`，PMU 表反映的是内联后的代码（见关键问题 7）。

## 关键问题与分析

<details>
<summary><b>1. 循环顺序决定能不能向量化（配置 1 → 2，35.6×）</b></summary>

- 现象：朴素 (i,j,k) 只有 0.68 GF/s，IPC 0.33，L1d 未命中率 46.9%。
- 原因有两层：
  - 最内层是 k，`B[k][j]` 每步跨一整行（4096 B），一条 64 B cache line 只用到 1 个 float；
  - k 循环是浮点有序归约，IR 里没有 `reassoc` 标志，LLVM 不允许把它向量化。
- 改法：把 `linalg.matmul` 泛化成 `linalg.generic`，用 `interchangeGenericOp` 换成 (i,k,j)。最内层 j 连续访问 B 和 C，LLVM 生成 8 路 AVX2。

</details>

<details>
<summary><b>2. 同样只做循环交换，512 有 65 GF/s，1024 只有 24 GF/s：看 B 能不能留在 L2</b></summary>

- (i,k,j) 下，外层每个 i 迭代都要把整张 B 扫一遍。
  - 512：B = 1 MiB，能留在 2 MiB 私有 L2；
  - 1024：B = 4 MiB，留不住，每行 i 都要从 L3 重读，IPC 停在 0.98。
- 只切 M、N 不切 K（配置 3）没用：tile 里还是要扫完长 1024 的 K，耗时和朴素版差不多。
- 三维分块把 tile 的工作集压到几十 KB，再配合 (i,k,j)，得到 68.05 GF/s（配置 8，比只做交换快 2.81×）。

</details>

<details>
<summary><b>3. 4096 B 行距引发 L1d 组冲突：32³ (i,j,k) 未命中率升到 28.8%</b></summary>

- L1d 是 12 路 × 64 组，每路跨度正好 4096 B。N = 1024 时 B 一行正好 4096 B，同一列、不同行的元素低 12 位地址相同，落在同一个 set。
- 分块后 B tile 的各行都挤在同一组 set 上：16³ 是 16 行争 12 路，32³ 是 32 行争 12 路。冲突随 tile 行数加重，L1d 未命中从 27.90 M（7.74%）升到 86.49 M（28.77%）。
- 对照：矩阵宽度改为 1088（行距 4352 B，各行错开到不同 set），工作量多了约 20%，L1d 未命中反而大幅下降（`profile_perf_cache.py --n 1088`）：

  | 配置 | N = 1024 | N = 1088 |
  | :--- | --: | --: |
  | 分块 + 融合 32³ (i,j,k) | 86.49 M（28.77%） | 2.46 M（0.68%） |
  | 分块 + 融合 64³ (i,k,j)，最佳配置 | 52.45 M（34.03%） | 1.55 M（0.84%），IPC 2.45 → 3.36 |

</details>

<details>
<summary><b>4. 64³ (i,j,k) 掉回 5 GF/s：之前的向量化其实靠编译器展开</b></summary>

- 16³、32³ 在 (i,j,k) 下还能跑 40 GF/s 左右，是因为长 16 / 32 的 k 循环被 LLVM `-O3` 完全展开，j 循环变成最内层被向量化了。
- k = 64 超过完全展开阈值，最内层仍是有序浮点归约。`-Rpass-missed=loop-vectorize` 提示内层未向量化，代码退回标量：指令数 3938.3 M，是 64³ (i,k,j) 版本的 10.8 倍。`fp_arith_inst_retired.scalar_single` 每次调用 2147.48 M，正好等于 2 × 1024³，乘和加全部是标量指令。
- 换成 (i,k,j) 后 j 固定在最内层，不再依赖编译器展开。

</details>

<details>
<summary><b>5. 融合后指令数减半：累加块变成连续的栈缓冲（PMU 表最后两行，耗时表配置 9 → 8）</b></summary>

- 64³ (i,k,j) 只分块不融合是 733.7 M 条指令，分块 + 融合只有 364.3 M。少掉的约 3.7 亿条，远超 Bias + ReLU 尾声 O(N²) 的工作量。
- 耗时上，1024 从 53.21 ms 降到 31.59 ms（1.68×），512 从 6.51 ms 降到 5.64 ms（1.15×）。
- 两种情况下累加位置不同：
  - 不融合：matmul 直接在 1024×1024 输出矩阵的跨步 subview（行距 4096 B）上累加；
  - 融合：累加块是循环外一块 64×64、64 B 对齐的栈缓冲（`memref.alloca`），相当于对 C 做了一次局部打包。
- PMU 表里融合版的热循环把 C 的一行在整个 k 循环中常驻 `ymm0`–`ymm7`，每次调用只有 2.74 M 次 store（kernel 被内联，见第 7 点）；同时省掉了尾声对主存的一次往返。
- 另一个可能的因素：栈缓冲不可能和函数参数别名，LLVM 不用再为它生成运行时别名检查。
- 注意：这两行同时切换了 producer 融合和逐元素融合两个开关。

</details>

<details>
<summary><b>6. 离 MKL 还差在哪：寄存器微内核、B 打包、FMA</b></summary>

| 差距 | 现状 | BLAS 的做法 |
| :--- | :--- | :--- |
| 寄存器微内核 | 只有 1×64：内联后的热循环把 C 的一行留在 8 个 `ymm` 里，但每个 k 要从内存读 8 个 B 向量、只广播 1 次 A，读进来的 B 只用一次；不内联时每个 k 还要读写一次栈上的 C（第 7 点） | 12 个 `ymm` 常驻 6×16 的 C 子块，每个 k 读 2 个 B 向量、广播 6 次 A，做 12 次 FMA，K 循环结束才写回 |
| B 打包 | B tile 仍带 4096 B 原始行距，最佳配置有 52.45 M 次 L1d 未命中；行距错开到 4352 B 后降到 1.55 M、IPC 从 2.45 升到 3.36，说明这部分基本都是组冲突 | 把 B 块拷成连续布局再算 |
| FMA | `arith.mulf + arith.addf` 没有 `fastmath<contract>`，生成分开的 `vmulps + vaddps` | 一条 `vfmadd` |

按约 173 GF/s 的单核峰值算，MKL sgemm 达到约 91%，本项目约 39%。

</details>

<details>
<summary><b>7. <code>noinline</code> 没有生效：AOT 程序里 kernel 被内联，内联版比不内联快 1.87×</b></summary>

- 发现过程：`perf report` 里 `main` 占 99.97%，`perf annotate kernel` 没有样本；`objdump` 显示 `main` 里没有对 `kernel` 的调用。生成的 `.ll` 里 `@kernel` 的 `define` 行没有任何属性：`func.func` 上的 `passthrough = ["noinline"]` 在 LLVM 23 的降级中丢了，改用 `no_inline` 属性结果相同。二进制里的 `kernel` 符号是一份从未被调用的独立副本，只看这个函数的反汇编或 `-Rpass` 记录，看到的不是实际执行的代码。
- 内联没有删掉计算：最佳配置每次调用的 `fp_arith_inst_retired.256b_packed_single` 为 268.72 M，乘以 8 个通道约 2150 M，等于 2 × 1024³。
- 对照：在 LLVM IR 上手动给 `@kernel` 补上 `noinline`，用同一份 IR 编出不内联版本（最佳配置，N = 1024，每次调用）：

| | 内联进 `main` | 不内联 |
| :--- | --: | --: |
| cycles | 146.00 M | 272.50 M（1.87×） |
| 指令数 | 363.91 M | 613.50 M |
| IPC | 2.49 | 2.25 |
| 加载指令（`mem_inst_retired.all_loads`） | 154.06 M | 337.66 M |
| 存储指令（`mem_inst_retired.all_stores`） | 2.74 M | 134.99 M |

- 差别在 C 是否留在寄存器里（`perf annotate` 热循环）：
  - 内联版每个 k：1 条 `vbroadcastss` 广播 A[i][k]，8 条 `vmulps` 直接从内存读 B 的一行（256 B），8 条 `vaddps` 累加到 `ymm0`–`ymm7`，循环里没有栈读写。C 的一行（64 个 float）在 64 次的 k 循环里一直留在寄存器，循环结束才写回；
  - 不内联版每个 k 都要用 8 条 `vaddps [rsp + …]` 读 C、8 条 `vmovaps [rsp + …]` 写回。
- 计数和反汇编对得上：每次调用最内层的 (i, k) 步共 1024³ ÷ 64 ≈ 16.8 M 次。不内联时每步写回 8 个 `ymm`，8 × 16.8 M ≈ 134 M 次 store；内联时每 64 步才写回一次，约 2.1 M 次，和实测的 2.74 M 同一量级。内联版每步 9 次加载（1 次广播 A、8 次读 B），约 151 M 次，实测 154.06 M。
- 排除了参数别名：给不内联版 `@kernel` 的 6 个指针参数都加上 `noalias`，cycles（274.01 M）和 store 数（134.99 M）都没有变化。这里的 `noalias` 只是实验手段：同一个 memref 的 allocated 和 aligned 指针指向同一块内存，不能作为正式写法。
- 还没查清：为什么只有内联之后，LLVM 才把 C 留在寄存器里。
- 对本文数据的影响：PMU 表、第 3 点和第 5 点的计数都来自内联版。测量脚本保持原样，以便复现表中数据。JIT 计时脚本用的是同样的写法，kernel 在 JIT 里是否被内联没有单独核实。

复现（在仓库根目录执行，`LLVM_BUILD_DIR` 同上）：

```bash
CFG="enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=64 tile-n=64 tile-k=64 interchange-ikj=true"
python3 -c "import sys; sys.path.insert(0, 'benchmarks')
from profile_perf_cache import make_aot_mlir
print(make_aot_mlir(1024, 10))" > c7.mlir
build/bin/tgraph-opt --tgraph-to-llvm="$CFG" c7.mlir -o c7.llvm.mlir
$LLVM_BUILD_DIR/bin/mlir-translate --mlir-to-llvmir c7.llvm.mlir -o c7.ll
# define 行没有属性组，行尾是 ") {"，在这里补上 noinline
sed -E '/^define .*@kernel\(/ s/\) \{$/) noinline {/' c7.ll > c7_noinline.ll
for f in c7 c7_noinline; do
  $LLVM_BUILD_DIR/bin/clang -O3 -march=native -Wno-override-module $f.ll -o $f -lm
  echo "$f: main 里有 $(objdump -d --no-show-raw-insn $f | grep -c 'call.*<kernel>') 处 call kernel"
  taskset -c 0 perf stat -e cpu_core/cycles/,cpu_core/instructions/ ./$f
  taskset -c 0 perf stat -e mem_inst_retired.all_loads,mem_inst_retired.all_stores ./$f
done   # perf stat 给的是 10 次调用的总和（含一次输入初始化），除以 10 得到每次调用的值
```

</details>

## 测试用例

| 用例 | 验证内容 |
| :--- | :--- |
| `ops-roundtrip` | 4 个算子 parse / print 往返 |
| `ops-invalid` | 3 个 Verifier 负例（`-verify-diagnostics`） |
| `optimize-transpose` | 双重转置、恒等转置消除；多消费者扇出时保留共享节点 |
| `lower-to-linalg` | 降级后的 indexing_map：恒等、1D 行广播、转置 |
| `fuse-elementwise` | add + relu 融成一个 `linalg.generic` |
| `tile-and-fuse` | 三层 `scf.for`；fill、matmul、generic 都在 tile 内 |
| `interchange-ikj` | matmul 泛化后的映射符合 (i,k,j) |
| `buffer-stack-scratchpad` | 累加块提到循环外并换成 `memref.alloca` |
| `e2e-matmul-bias-relu` | 全管线 + `mlir-runner` 执行，含双重转置消除 |
| `e2e-unaligned-tile-and-fuse` | `35x50 @ 50x45`、tile = 16：边界 tile、tile 接缝、ReLU 截断共 5 个检查点 |

## 已知局限

1. **向量化依赖 LLVM 自动向量化。** 面向 NPU 这类没有通用自动向量化兜底的后端，需要在 Linalg 层显式降到 Vector 方言（或用 Transform 方言组织调度），再映射到硬件向量 / 矩阵单元。
2. **只支持单条算子链。** 分块的根节点取函数里最后一个非 Fill 的 `LinalgOp`；多条互不相连的链需要收集所有末端节点逐一处理。
3. **转置没有折进 matmul。** 消冗后保留的 `A @ B^T` 仍会多一次 O(N²) 搬运，没有直接改写 matmul 的 indexing_map。转置消除也可以改挂到 `TransposeOp` 的 canonicalizer 上。
4. **动态 shape 只验证到 Verifier 和降级。** 分块、bufferize 和端到端管线只在静态 shape 上测过。
