import argparse
import os
import subprocess
import tempfile
from tabulate import tabulate

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLVM_BUILD = os.environ.get("LLVM_BUILD_DIR", os.path.expanduser("~/work/llvm-project/build"))
TGRAPH_OPT = os.path.join(REPO_ROOT, "build/bin/tgraph-opt")
MLIR_TRANSLATE = os.path.join(LLVM_BUILD, "bin/mlir-translate")
CLANG = os.path.join(LLVM_BUILD, "bin/clang")


# NOTE: with LLVM 23 the `passthrough = ["noinline"]` attribute below does not reach the
# generated LLVM IR, so clang inlines @kernel into main. Kept as-is so the README tables stay
# reproducible; see README "关键问题 7" for the non-inlined comparison.
def make_aot_mlir(N: int, iters: int) -> str:
    return f"""
#map2d = affine_map<(d0, d1) -> (d0, d1)>
#map1d = affine_map<(d0) -> (d0)>
func.func @kernel(%A: tensor<{N}x{N}xf32>, %B: tensor<{N}x{N}xf32>, %bias: tensor<{N}xf32>) -> tensor<{N}x{N}xf32> attributes {{passthrough = ["noinline"]}} {{
  %mm = tgraph.matmul %A, %B : (tensor<{N}x{N}xf32>, tensor<{N}x{N}xf32>) -> tensor<{N}x{N}xf32>
  %add = tgraph.add %mm, %bias : (tensor<{N}x{N}xf32>, tensor<{N}xf32>) -> tensor<{N}x{N}xf32>
  %out = tgraph.relu %add : tensor<{N}x{N}xf32>
  return %out : tensor<{N}x{N}xf32>
}}
func.func @main() -> i32 {{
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
  %ci = arith.constant {iters} : index
  %z = arith.constant 0.0 : f32
  %sink = scf.for %i = %c0 to %ci step %c1 iter_args(%acc = %z) -> (f32) {{
    %y = func.call @kernel(%A, %B, %bias) : (tensor<{N}x{N}xf32>, tensor<{N}x{N}xf32>, tensor<{N}xf32>) -> tensor<{N}x{N}xf32>
    %e0 = tensor.extract %y[%c0, %c0] : tensor<{N}x{N}xf32>
    %e1 = tensor.extract %y[%cn, %cn] : tensor<{N}x{N}xf32>
    %es = arith.addf %e0, %e1 : f32
    %next = arith.addf %acc, %es : f32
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
    parser = argparse.ArgumentParser(description="AOT-compile each pipeline config and sample PMU counters with perf stat.")
    parser.add_argument("--n", type=int, default=1024,
                        help="square matrix size (default 1024; use 1088 as the L1d set-conflict control, row stride 4352 B)")
    args = parser.parse_args()
    N = args.n
    if N % 64 != 0:
        parser.error("--n must be a multiple of 64 so that 16/32/64 tiles divide it evenly")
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
    print(f"\n=== Hardware PMU Profile (perf stat on P-Core cpu0, AOT -O3 -march=native, Per {N}x{N} Run) ===")
    print(tabulate(rows, headers=["Configuration", "Instructions", "IPC", "L1d Loads", "L1d Misses (Rate)", "dTLB Misses"], tablefmt="github"))


if __name__ == "__main__":
    main()
