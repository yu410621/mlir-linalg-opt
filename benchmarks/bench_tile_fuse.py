import os
import statistics
import subprocess
import time
import torch
from tabulate import tabulate
torch.set_num_threads(1)
LLVM_BUILD = os.path.expanduser("~/work/llvm-project/build")
TGRAPH_OPT = os.path.abspath("build/bin/tgraph-opt")
MLIR_RUNNER = os.path.join(LLVM_BUILD, "bin/mlir-runner")
SHLIBS = ",".join([
    os.path.join(LLVM_BUILD, "lib/libmlir_c_runner_utils.so"),
    os.path.join(LLVM_BUILD, "lib/libmlir_runner_utils.so"),
])
def make_bench_mlir(N: int, warmup: int, iters: int) -> str:
    return f"""
func.func private @rtclock() -> f64
func.func private @printF64(f64)
func.func private @printNewline()
func.func @kernel(%A: tensor<{N}x{N}xf32>, %B: tensor<{N}x{N}xf32>, %bias: tensor<{N}xf32>) -> tensor<{N}x{N}xf32> {{
  %mm = tgraph.matmul %A, %B : (tensor<{N}x{N}xf32>, tensor<{N}x{N}xf32>) -> tensor<{N}x{N}xf32>
  %add = tgraph.add %mm, %bias : (tensor<{N}x{N}xf32>, tensor<{N}xf32>) -> tensor<{N}x{N}xf32>
  %out = tgraph.relu %add : tensor<{N}x{N}xf32>
  return %out : tensor<{N}x{N}xf32>
}}
func.func @main() {{
  %A = arith.constant dense<1.0> : tensor<{N}x{N}xf32>
  %B = arith.constant dense<0.01> : tensor<{N}x{N}xf32>
  %bias = arith.constant dense<-0.5> : tensor<{N}xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cw = arith.constant {warmup} : index
  %ci = arith.constant {iters} : index
  %z = arith.constant 0.0 : f32
  %sink0 = scf.for %w = %c0 to %cw step %c1 iter_args(%acc = %z) -> (f32) {{
    %y = func.call @kernel(%A, %B, %bias) : (tensor<{N}x{N}xf32>, tensor<{N}x{N}xf32>, tensor<{N}xf32>) -> tensor<{N}x{N}xf32>
    %e = tensor.extract %y[%c0, %c0] : tensor<{N}x{N}xf32>
    %next = arith.addf %acc, %e : f32
    scf.yield %next : f32
  }}
  %t0 = func.call @rtclock() : () -> f64
  %sink1 = scf.for %i = %c0 to %ci step %c1 iter_args(%acc = %sink0) -> (f32) {{
    %y = func.call @kernel(%A, %B, %bias) : (tensor<{N}x{N}xf32>, tensor<{N}x{N}xf32>, tensor<{N}xf32>) -> tensor<{N}x{N}xf32>
    %e = tensor.extract %y[%c0, %c0] : tensor<{N}x{N}xf32>
    %next = arith.addf %acc, %e : f32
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
def compile_ir(mlir_src: str, pipeline_arg: str) -> str:
    p1 = subprocess.run(
        [TGRAPH_OPT, f"--tgraph-to-llvm={pipeline_arg}"],
        input=mlir_src,
        text=True,
        capture_output=True,
        check=True,
    )
    return p1.stdout
def run_llvm_ir_trials(llvm_mlir: str, iters: int, trials: int = 3):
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
def bench_pytorch_single_core(N: int, trials: int = 5, iters: int = 20):
    a = torch.ones((N, N), dtype=torch.float32)
    b = torch.full((N, N), 0.01, dtype=torch.float32)
    bias = torch.full((N,), -0.5, dtype=torch.float32)
    for _ in range(5):
        _ = torch.relu(a @ b + bias)
    samples = []
    for _ in range(trials):
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = torch.relu(a @ b + bias)
        t1 = time.perf_counter()
        samples.append(((t1 - t0) / iters) * 1e3)
    return statistics.mean(samples), statistics.stdev(samples)
def main():
    cases = [
        ("1. Naive (i,j,k) Unfused Untiled", "enable-tile-and-fuse=false fuse-elementwise=false interchange-ikj=false"),
        ("2. Loop Interchange Only (i,k,j) Unfused", "enable-tile-and-fuse=false fuse-elementwise=false interchange-ikj=true"),
        ("3. 2D Tile+Fuse (32x32, K=0, i,j,k)", "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=32 tile-n=32 tile-k=0 interchange-ikj=false"),
        ("4. 3D Tile Only (16^3, i,j,k, No Fusion)", "enable-tile-and-fuse=true fuse-producer=false fuse-elementwise=false tile-m=16 tile-n=16 tile-k=16 interchange-ikj=false"),
        ("5. 3D Tile+Fuse (16^3, i,j,k)", "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=16 tile-n=16 tile-k=16 interchange-ikj=false"),
        ("6. 3D Tile+Fuse (32^3, i,j,k)", "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=32 tile-n=32 tile-k=32 interchange-ikj=false"),
        ("7. 3D Tile+Fuse (64^3, i,j,k)", "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=64 tile-n=64 tile-k=64 interchange-ikj=false"),
        ("8. 3D Tile+Fuse + (i,k,j) (64^3)", "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=64 tile-n=64 tile-k=64 interchange-ikj=true"),
    ]
    for N, warmup, iters in [(512, 2, 8), (1024, 1, 4)]:
        print(f"\n=== P-Core (taskset -c 0) Ablation: Y = ReLU(A @ B + Bias) [{N}x{N} FP32] ===")
        src = make_bench_mlir(N, warmup, iters)
        flops = 2.0 * (N ** 3) + 2.0 * (N ** 2)
        pt_ms, pt_std = bench_pytorch_single_core(N)
        pt_gf = (flops / (pt_ms * 1e-3)) / 1e9
        rows = []
        naive_ms = None
        ikj_ms = None
        for label, arg in cases:
            llvm_ir = compile_ir(src, arg)
            ms, std = run_llvm_ir_trials(llvm_ir, iters, trials=3)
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
            "Ref: PyTorch CPU (1-Thread Intel MKL)",
            f"{pt_ms:.2f} ± {pt_std:.2f} ms",
            f"{pt_gf:.2f} GF/s",
            f"{naive_ms / pt_ms:.2f}x",
            f"{ikj_ms / pt_ms:.2f}x",
            "100.0%",
        ])
        print(tabulate(
            rows,
            headers=["Configuration", "Latency (mean±std)", "Throughput", "vs Naive(ijk)", "vs Untiled(ikj)", "%MKL-1T"],
            tablefmt="github",
        ))
if __name__ == "__main__":
    main()
