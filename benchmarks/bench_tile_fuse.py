import os
import subprocess
from tabulate import tabulate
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
def run_case(mlir_src: str, pipeline_arg: str) -> float:
    p1 = subprocess.run(
        [TGRAPH_OPT, f"--tgraph-to-llvm={pipeline_arg}"],
        input=mlir_src,
        text=True,
        capture_output=True,
        check=True,
    )
    p2 = subprocess.run(
        [MLIR_RUNNER, "--O3", "-e", "main", "-entry-point-result=void", f"--shared-libs={SHLIBS}"],
        input=p1.stdout,
        text=True,
        capture_output=True,
        check=True,
    )
    return float(p2.stdout.strip())
def main():
    cases = [
        ("Unfused Untiled (Baseline)", "enable-tile-and-fuse=false fuse-elementwise=false"),
        ("Elementwise Fused Only", "enable-tile-and-fuse=false fuse-elementwise=true"),
        ("2D Tile+Fuse (32x32, K=0)", "enable-tile-and-fuse=true tile-m=32 tile-n=32 tile-k=0"),
        ("3D Tile+Fuse (16x16x16)", "enable-tile-and-fuse=true tile-m=16 tile-n=16 tile-k=16"),
        ("3D Tile+Fuse (32x32x32)", "enable-tile-and-fuse=true tile-m=32 tile-n=32 tile-k=32"),
        ("3D Tile+Fuse (64x64x64)", "enable-tile-and-fuse=true tile-m=64 tile-n=64 tile-k=64"),
    ]
    for N, warmup, iters in [(512, 2, 10), (1024, 1, 5)]:
        print(f"\n=== CPU Benchmark: Y = ReLU(A @ B + Bias) [{N}x{N} FP32, mlir-runner --O3] ===")
        src = make_bench_mlir(N, warmup, iters)
        rows = []
        base_ms = None
        flops = 2.0 * (N ** 3) + 2.0 * (N ** 2)
        for label, arg in cases:
            total_s = run_case(src, arg)
            ms = (total_s / iters) * 1e3
            if base_ms is None:
                base_ms = ms
            gflops = (flops / (ms * 1e-3)) / 1e9
            rows.append([label, f"{ms:.2f} ms", f"{gflops:.2f} GF/s", f"{base_ms / ms:.2f}x"])
        print(tabulate(rows, headers=["Configuration", "Avg Latency", "Throughput", "Speedup"], tablefmt="github"))
if __name__ == "__main__":
    main()
