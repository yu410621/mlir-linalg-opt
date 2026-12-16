import os
import re
import statistics
import subprocess
import time
import numpy as np
import torch
from tabulate import tabulate

torch.set_num_threads(1)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLVM_BUILD = os.environ.get("LLVM_BUILD_DIR", os.path.expanduser("~/work/llvm-project/build"))
TGRAPH_OPT = os.path.join(REPO_ROOT, "build/bin/tgraph-opt")
MLIR_RUNNER = os.path.join(LLVM_BUILD, "bin/mlir-runner")
SHLIBS = ",".join([
    os.path.join(LLVM_BUILD, "lib/libmlir_c_runner_utils.so"),
    os.path.join(LLVM_BUILD, "lib/libmlir_runner_utils.so"),
])

CASES = [
    ("1. Naive (i,j,k) Unfused Untiled", "enable-tile-and-fuse=false fuse-elementwise=false interchange-ikj=false"),
    ("2. Loop Interchange Only (i,k,j) Unfused", "enable-tile-and-fuse=false fuse-elementwise=false interchange-ikj=true"),
    ("3. 2D Tile+Fuse (32x32, K=0, i,j,k)", "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=32 tile-n=32 tile-k=0 interchange-ikj=false"),
    ("4. 3D Tile Only (16^3, i,j,k, No Fusion)", "enable-tile-and-fuse=true fuse-producer=false fuse-elementwise=false tile-m=16 tile-n=16 tile-k=16 interchange-ikj=false"),
    ("5. 3D Tile+Fuse (16^3, i,j,k)", "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=16 tile-n=16 tile-k=16 interchange-ikj=false"),
    ("6. 3D Tile+Fuse (32^3, i,j,k)", "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=32 tile-n=32 tile-k=32 interchange-ikj=false"),
    ("7. 3D Tile+Fuse (64^3, i,j,k)", "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=64 tile-n=64 tile-k=64 interchange-ikj=false"),
    ("8. 3D Tile+Fuse + (i,k,j) (64^3)", "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=64 tile-n=64 tile-k=64 interchange-ikj=true"),
    ("9. 3D Tile Only + (i,k,j) (64^3, No Fusion)", "enable-tile-and-fuse=true fuse-producer=false fuse-elementwise=false tile-m=64 tile-n=64 tile-k=64 interchange-ikj=true"),
]


def compile_ir(mlir_src: str, pipeline_arg: str) -> str:
    p1 = subprocess.run(
        [TGRAPH_OPT, f"--tgraph-to-llvm={pipeline_arg}"],
        input=mlir_src,
        text=True,
        capture_output=True,
        check=True,
    )
    return p1.stdout


def verify_all_configs_against_numpy(M: int = 35, K: int = 50, N: int = 45):
    """Full-matrix elementwise check against NumPy on unaligned non-uniform inputs."""
    ii, kk = np.meshgrid(np.arange(M), np.arange(K), indexing="ij")
    kk2, jj = np.meshgrid(np.arange(K), np.arange(N), indexing="ij")
    a_np = ((ii * 3 + kk + 1) * 0.05).astype(np.float32)
    b_np = ((kk2 * 2 + jj + 1) * 0.02 - 0.5).astype(np.float32)
    bias_np = (np.arange(N, dtype=np.float32) * 0.1 - 1.5).astype(np.float32)
    ref_np = np.maximum(a_np @ b_np + bias_np, 0.0)

    verify_src = f"""
#map2d = affine_map<(d0, d1) -> (d0, d1)>
#map1d = affine_map<(d0) -> (d0)>
func.func private @printMemrefF32(tensor<*xf32>)
func.func @kernel(%A: tensor<{M}x{K}xf32>, %B: tensor<{K}x{N}xf32>, %bias: tensor<{N}xf32>) -> tensor<{M}x{N}xf32> attributes {{passthrough = ["noinline"]}} {{
  %mm = tgraph.matmul %A, %B : (tensor<{M}x{K}xf32>, tensor<{K}x{N}xf32>) -> tensor<{M}x{N}xf32>
  %add = tgraph.add %mm, %bias : (tensor<{M}x{N}xf32>, tensor<{N}xf32>) -> tensor<{M}x{N}xf32>
  %out = tgraph.relu %add : tensor<{M}x{N}xf32>
  return %out : tensor<{M}x{N}xf32>
}}
func.func @main() {{
  %eA = tensor.empty() : tensor<{M}x{K}xf32>
  %A = linalg.generic {{indexing_maps = [#map2d], iterator_types = ["parallel", "parallel"]}} outs(%eA : tensor<{M}x{K}xf32>) {{
  ^bb0(%out: f32):
    %i = linalg.index 0 : index
    %k = linalg.index 1 : index
    %c3 = arith.constant 3 : index
    %c1 = arith.constant 1 : index
    %s = arith.constant 0.05 : f32
    %i3 = arith.muli %i, %c3 : index
    %k1 = arith.addi %k, %c1 : index
    %idx = arith.addi %i3, %k1 : index
    %vi = arith.index_cast %idx : index to i32
    %vf = arith.sitofp %vi : i32 to f32
    %val = arith.mulf %vf, %s : f32
    linalg.yield %val : f32
  }} -> tensor<{M}x{K}xf32>

  %eB = tensor.empty() : tensor<{K}x{N}xf32>
  %B = linalg.generic {{indexing_maps = [#map2d], iterator_types = ["parallel", "parallel"]}} outs(%eB : tensor<{K}x{N}xf32>) {{
  ^bb0(%out: f32):
    %k = linalg.index 0 : index
    %j = linalg.index 1 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %s = arith.constant 0.02 : f32
    %off = arith.constant 0.5 : f32
    %k2 = arith.muli %k, %c2 : index
    %j1 = arith.addi %j, %c1 : index
    %idx = arith.addi %k2, %j1 : index
    %vi = arith.index_cast %idx : index to i32
    %vf = arith.sitofp %vi : i32 to f32
    %scaled = arith.mulf %vf, %s : f32
    %val = arith.subf %scaled, %off : f32
    linalg.yield %val : f32
  }} -> tensor<{K}x{N}xf32>

  %eBias = tensor.empty() : tensor<{N}xf32>
  %bias = linalg.generic {{indexing_maps = [#map1d], iterator_types = ["parallel"]}} outs(%eBias : tensor<{N}xf32>) {{
  ^bb0(%out: f32):
    %j = linalg.index 0 : index
    %s = arith.constant 0.1 : f32
    %off = arith.constant 1.5 : f32
    %vi = arith.index_cast %j : index to i32
    %vf = arith.sitofp %vi : i32 to f32
    %scaled = arith.mulf %vf, %s : f32
    %val = arith.subf %scaled, %off : f32
    linalg.yield %val : f32
  }} -> tensor<{N}xf32>

  %out = func.call @kernel(%A, %B, %bias) : (tensor<{M}x{K}xf32>, tensor<{K}x{N}xf32>, tensor<{N}xf32>) -> tensor<{M}x{N}xf32>
  %unranked = tensor.cast %out : tensor<{M}x{N}xf32> to tensor<*xf32>
  func.call @printMemrefF32(%unranked) : (tensor<*xf32>) -> ()
  return
}}
"""
    max_err = 0.0
    for label, arg in CASES:
        llvm_ir = compile_ir(verify_src, arg)
        p = subprocess.run(
            [MLIR_RUNNER, "--O3", "-e", "main", "-entry-point-result=void", f"--shared-libs={SHLIBS}"],
            input=llvm_ir,
            text=True,
            capture_output=True,
            check=True,
        )
        data_part = p.stdout.split("data =", 1)[1]
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", data_part)]
        got = np.array(nums, dtype=np.float32).reshape(M, N)
        err = float(np.max(np.abs(got - ref_np)))
        max_err = max(max_err, err)
        if not np.allclose(got, ref_np, rtol=1e-4, atol=1e-4):
            raise AssertionError(f"Numerical mismatch in [{label}]: max_abs_err={err}")
    print(f"[Check] All {len(CASES)} configurations match NumPy on {M}x{K} @ {K}x{N} non-uniform inputs (max_abs_err={max_err:.2e})")


# NOTE: `passthrough = ["noinline"]` does not take effect with LLVM 23 (see README "关键问题 7").
# Whether mlir-runner's JIT inlines @kernel has not been checked separately.
def make_bench_mlir(N: int, warmup: int, iters: int) -> str:
    return f"""
#map2d = affine_map<(d0, d1) -> (d0, d1)>
#map1d = affine_map<(d0) -> (d0)>
func.func private @rtclock() -> f64
func.func private @printF64(f64)
func.func private @printNewline()
func.func @kernel(%A: tensor<{N}x{N}xf32>, %B: tensor<{N}x{N}xf32>, %bias: tensor<{N}xf32>) -> tensor<{N}x{N}xf32> attributes {{passthrough = ["noinline"]}} {{
  %mm = tgraph.matmul %A, %B : (tensor<{N}x{N}xf32>, tensor<{N}x{N}xf32>) -> tensor<{N}x{N}xf32>
  %add = tgraph.add %mm, %bias : (tensor<{N}x{N}xf32>, tensor<{N}xf32>) -> tensor<{N}x{N}xf32>
  %out = tgraph.relu %add : tensor<{N}x{N}xf32>
  return %out : tensor<{N}x{N}xf32>
}}
func.func @main() {{
  %eA = tensor.empty() : tensor<{N}x{N}xf32>
  %A = linalg.generic {{indexing_maps = [#map2d], iterator_types = ["parallel", "parallel"]}} outs(%eA : tensor<{N}x{N}xf32>) {{
  ^bb0(%out: f32):
    %i = linalg.index 0 : index
    %k = linalg.index 1 : index
    %c17 = arith.constant 17 : index
    %s = arith.constant 0.05 : f32
    %sum = arith.addi %i, %k : index
    %rem = arith.remui %sum, %c17 : index
    %vi = arith.index_cast %rem : index to i32
    %vf = arith.sitofp %vi : i32 to f32
    %val = arith.mulf %vf, %s : f32
    linalg.yield %val : f32
  }} -> tensor<{N}x{N}xf32>

  %eB = tensor.empty() : tensor<{N}x{N}xf32>
  %B = linalg.generic {{indexing_maps = [#map2d], iterator_types = ["parallel", "parallel"]}} outs(%eB : tensor<{N}x{N}xf32>) {{
  ^bb0(%out: f32):
    %k = linalg.index 0 : index
    %j = linalg.index 1 : index
    %c13 = arith.constant 13 : index
    %c6 = arith.constant 6 : index
    %s = arith.constant 0.02 : f32
    %sum = arith.addi %k, %j : index
    %rem = arith.remui %sum, %c13 : index
    %diff = arith.subi %rem, %c6 : index
    %vi = arith.index_cast %diff : index to i32
    %vf = arith.sitofp %vi : i32 to f32
    %val = arith.mulf %vf, %s : f32
    linalg.yield %val : f32
  }} -> tensor<{N}x{N}xf32>

  %eBias = tensor.empty() : tensor<{N}xf32>
  %bias = linalg.generic {{indexing_maps = [#map1d], iterator_types = ["parallel"]}} outs(%eBias : tensor<{N}xf32>) {{
  ^bb0(%out: f32):
    %j = linalg.index 0 : index
    %c7 = arith.constant 7 : index
    %s = arith.constant 0.05 : f32
    %rem = arith.remui %j, %c7 : index
    %vi = arith.index_cast %rem : index to i32
    %vf = arith.sitofp %vi : i32 to f32
    %val = arith.mulf %vf, %s : f32
    linalg.yield %val : f32
  }} -> tensor<{N}xf32>

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cn = arith.constant {N - 1} : index
  %cw = arith.constant {warmup} : index
  %ci = arith.constant {iters} : index
  %z = arith.constant 0.0 : f32
  %sink0 = scf.for %w = %c0 to %cw step %c1 iter_args(%acc = %z) -> (f32) {{
    %y = func.call @kernel(%A, %B, %bias) : (tensor<{N}x{N}xf32>, tensor<{N}x{N}xf32>, tensor<{N}xf32>) -> tensor<{N}x{N}xf32>
    %e0 = tensor.extract %y[%c0, %c0] : tensor<{N}x{N}xf32>
    %e1 = tensor.extract %y[%cn, %cn] : tensor<{N}x{N}xf32>
    %es = arith.addf %e0, %e1 : f32
    %next = arith.addf %acc, %es : f32
    scf.yield %next : f32
  }}
  %t0 = func.call @rtclock() : () -> f64
  %sink1 = scf.for %i = %c0 to %ci step %c1 iter_args(%acc = %sink0) -> (f32) {{
    %y = func.call @kernel(%A, %B, %bias) : (tensor<{N}x{N}xf32>, tensor<{N}x{N}xf32>, tensor<{N}xf32>) -> tensor<{N}x{N}xf32>
    %e0 = tensor.extract %y[%c0, %c0] : tensor<{N}x{N}xf32>
    %e1 = tensor.extract %y[%cn, %cn] : tensor<{N}x{N}xf32>
    %es = arith.addf %e0, %e1 : f32
    %next = arith.addf %acc, %es : f32
    scf.yield %next : f32
  }}
  %t1 = func.call @rtclock() : () -> f64
  %eps = arith.constant 1.0e-15 : f64
  %sink_f64 = arith.extf %sink1 : f32 to f64
  %guard = arith.mulf %sink_f64, %eps : f64
  %dt = arith.subf %t1, %t0 : f64
  %res = arith.addf %dt, %guard : f64
  func.call @printF64(%res) : (f64) -> ()
  func.call @printNewline() : () -> ()
  return
}}
"""


def run_llvm_ir_trials(llvm_mlir: str, iters: int, trials: int = 5):
    samples = []
    for _ in range(trials):
        p2 = subprocess.run(
            ["taskset", "-c", "0", MLIR_RUNNER, "--O3", "-e", "main", "-entry-point-result=void", f"--shared-libs={SHLIBS}"],
            input=llvm_mlir,
            text=True,
            capture_output=True,
            check=True,
        )
        samples.append((float(p2.stdout.strip()) / iters) * 1e3)
    return statistics.mean(samples), (statistics.stdev(samples) if len(samples) > 1 else 0.0)


def bench_pytorch_single_core(N: int, with_epilogue: bool = True, trials: int = 7, iters: int = 20):
    torch.manual_seed(0)
    a = torch.randn((N, N), dtype=torch.float32)
    b = torch.randn((N, N), dtype=torch.float32)
    bias = torch.randn((N,), dtype=torch.float32)
    fn = (lambda: torch.relu(a @ b + bias)) if with_epilogue else (lambda: a @ b)
    for _ in range(5):
        _ = fn()
    samples = []
    for _ in range(trials):
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fn()
        t1 = time.perf_counter()
        samples.append(((t1 - t0) / iters) * 1e3)
    return statistics.mean(samples), statistics.stdev(samples)


def main():
    verify_all_configs_against_numpy()
    for N, warmup, iters in [(512, 2, 8), (1024, 1, 4)]:
        print(f"\n=== P-Core (taskset -c 0) Ablation: Y = ReLU(A @ B + Bias) [{N}x{N} FP32, non-uniform inputs] ===")
        src = make_bench_mlir(N, warmup, iters)
        flops = 2.0 * (N ** 3) + 2.0 * (N ** 2)
        pt_ms, pt_std = bench_pytorch_single_core(N, with_epilogue=True)
        pt_gf = (flops / (pt_ms * 1e-3)) / 1e9
        sg_ms, sg_std = bench_pytorch_single_core(N, with_epilogue=False)
        sg_gf = (2.0 * (N ** 3) / (sg_ms * 1e-3)) / 1e9
        rows = []
        naive_ms = None
        ikj_ms = None
        for label, arg in CASES:
            llvm_ir = compile_ir(src, arg)
            ms, std = run_llvm_ir_trials(llvm_ir, iters, trials=5)
            if naive_ms is None:
                naive_ms = ms
            if label.startswith("2."):
                ikj_ms = ms
            gf = (flops / (ms * 1e-3)) / 1e9
            vs_ikj = f"{ikj_ms / ms:.2f}x" if ikj_ms else "-"
            rows.append([
                label,
                f"{ms:.2f} ± {std:.2f} ms",
                f"{gf:.2f} GF/s",
                f"{naive_ms / ms:.2f}x",
                vs_ikj,
                f"{gf / pt_gf * 100:.1f}%",
            ])
        rows.append([
            "Ref: PyTorch MatMul+Bias+ReLU (1T MKL)",
            f"{pt_ms:.2f} ± {pt_std:.2f} ms",
            f"{pt_gf:.2f} GF/s",
            f"{naive_ms / pt_ms:.2f}x",
            f"{ikj_ms / pt_ms:.2f}x",
            "100.0%",
        ])
        rows.append([
            "Ref: PyTorch Pure MatMul (1T MKL sgemm)",
            f"{sg_ms:.2f} ± {sg_std:.2f} ms",
            f"{sg_gf:.2f} GF/s",
            f"{naive_ms / sg_ms:.2f}x",
            f"{ikj_ms / sg_ms:.2f}x",
            f"{sg_gf / pt_gf * 100:.1f}%",
        ])
        print(tabulate(
            rows,
            headers=["Configuration", "Latency (mean±std)", "Throughput", "vs Naive(ijk)", "vs Untiled(ikj)", "%MKL-Fused"],
            tablefmt="github",
        ))


if __name__ == "__main__":
    main()
