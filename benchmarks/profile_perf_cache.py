import os
import subprocess
import tempfile
from tabulate import tabulate
LLVM_BUILD = os.path.expanduser("~/work/llvm-project/build")
TGRAPH_OPT = os.path.abspath("build/bin/tgraph-opt")
MLIR_TRANSLATE = os.path.join(LLVM_BUILD, "bin/mlir-translate")
CLANG = os.path.join(LLVM_BUILD, "bin/clang")
def make_aot_mlir(N: int, iters: int) -> str:
    return f"""
func.func @kernel(%A: tensor<{N}x{N}xf32>, %B: tensor<{N}x{N}xf32>, %bias: tensor<{N}xf32>) -> tensor<{N}x{N}xf32> {{
  %mm = tgraph.matmul %A, %B : (tensor<{N}x{N}xf32>, tensor<{N}x{N}xf32>) -> tensor<{N}x{N}xf32>
  %add = tgraph.add %mm, %bias : (tensor<{N}x{N}xf32>, tensor<{N}xf32>) -> tensor<{N}x{N}xf32>
  %out = tgraph.relu %add : tensor<{N}x{N}xf32>
  return %out : tensor<{N}x{N}xf32>
}}
func.func @main() -> i32 {{
  %A = arith.constant dense<1.0> : tensor<{N}x{N}xf32>
  %B = arith.constant dense<0.01> : tensor<{N}x{N}xf32>
  %bias = arith.constant dense<-0.5> : tensor<{N}xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %ci = arith.constant {iters} : index
  %z = arith.constant 0.0 : f32
  %sink = scf.for %i = %c0 to %ci step %c1 iter_args(%acc = %z) -> (f32) {{
    %y = func.call @kernel(%A, %B, %bias) : (tensor<{N}x{N}xf32>, tensor<{N}x{N}xf32>, tensor<{N}xf32>) -> tensor<{N}x{N}xf32>
    %e = tensor.extract %y[%c0, %c0] : tensor<{N}x{N}xf32>
    %next = arith.addf %acc, %e : f32
    scf.yield %next : f32
  }}
  %bad = arith.constant -999999.0 : f32
  %cmp = arith.cmpf olt, %sink, %bad : f32
  %rc = arith.extui %cmp : i1 to i32
  return %rc : i32
}}
"""
def profile_case(N: int, iters: int, pipeline_arg: str, bin_path: str):
    src = make_aot_mlir(N, iters)
    p1 = subprocess.run([TGRAPH_OPT, f"--tgraph-to-llvm={pipeline_arg}"], input=src, text=True, capture_output=True, check=True)
    p2 = subprocess.run([MLIR_TRANSLATE, "--mlir-to-llvmir"], input=p1.stdout, text=True, capture_output=True, check=True)
    subprocess.run([CLANG, "-O3", "-march=native", "-Wno-override-module", "-x", "ir", "-", "-o", bin_path, "-lm"], input=p2.stdout, text=True, capture_output=True, check=True)
    events = "cpu_core/cycles/,cpu_core/instructions/,cpu_core/L1-dcache-loads/,cpu_core/L1-dcache-load-misses/,cpu_core/dTLB-loads/,cpu_core/dTLB-load-misses/"
    p3 = subprocess.run(["taskset", "-c", "0", "perf", "stat", "-x", ",", "-e", events, bin_path], text=True, capture_output=True, check=True)
    stats = {}
    for line in p3.stderr.strip().splitlines():
        parts = line.split(",")
        if len(parts) >= 3 and parts[0].strip().isdigit():
            stats[parts[2].strip()] = int(parts[0].strip()) / iters
    return stats
def main():
    N = 1024
    cases = [
        ("1. Naive (i,j,k) Unfused", 2, "enable-tile-and-fuse=false fuse-elementwise=false interchange-ikj=false"),
        ("2. Untiled (i,k,j) Unfused", 10, "enable-tile-and-fuse=false fuse-elementwise=false interchange-ikj=true"),
        ("3. 3D Tile+Fuse (16^3, i,j,k)", 10, "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=16 tile-n=16 tile-k=16 interchange-ikj=false"),
        ("4. 3D Tile+Fuse (32^3, i,j,k)", 10, "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=32 tile-n=32 tile-k=32 interchange-ikj=false"),
        ("5. 3D Tile+Fuse (64^3, i,j,k)", 4, "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=64 tile-n=64 tile-k=64 interchange-ikj=false"),
        ("6. 3D Tile Only (64^3, i,k,j)", 10, "enable-tile-and-fuse=true fuse-producer=false fuse-elementwise=false tile-m=64 tile-n=64 tile-k=64 interchange-ikj=true"),
        ("7. 3D Tile+Fuse (64^3, i,k,j)", 10, "enable-tile-and-fuse=true fuse-producer=true fuse-elementwise=true tile-m=64 tile-n=64 tile-k=64 interchange-ikj=true"),
    ]
    rows = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, (label, iters, arg) in enumerate(cases):
            s = profile_case(N, iters, arg, os.path.join(tmpdir, f"aot_{idx}"))
            cyc, ins = s["cpu_core/cycles/"], s["cpu_core/instructions/"]
            l1_ld, l1_ms = s["cpu_core/L1-dcache-loads/"], s["cpu_core/L1-dcache-load-misses/"]
            tlb_ms = s["cpu_core/dTLB-load-misses/"]
            rows.append([label, f"{ins / 1e6:.1f} M", f"{ins / cyc:.2f}", f"{l1_ld / 1e6:.1f} M", f"{l1_ms / 1e6:.2f} M ({l1_ms / l1_ld * 100:.2f}%)", f"{tlb_ms / 1e6:.3f} M"])
    print("\n=== Hardware PMU Profile (perf stat on P-Core cpu0, AOT -O3 -march=native, Per 1024x1024 Run) ===")
    print(tabulate(rows, headers=["Configuration", "Instructions", "IPC", "L1d Loads", "L1d Misses (Rate)", "dTLB Misses"], tablefmt="github"))
if __name__ == "__main__":
    main()
