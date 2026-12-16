#!/bin/bash
#SBATCH -J hth
#SBATCH -p gh
#SBATCH -A JPL-PUB
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 72
#SBATCH -t 10:00:00
#SBATCH -o hth_%j.out
# Head-to-head benchmark on one TACC Vista GH200 node (an idev session or a `gh` batch job; never
# a login node). Run from this directory's copy:
#
#     bash run_vista.sh [phase ...]   # phases: envs inputs smoke gate gpu cpu (default: all, in order)
#
# envs   builds the environments once into $HTH_ROOT (default $WORK/hth); a finished build is
#        skipped on later runs, a failed one is logged (envs/<name>.log) and retried next time.
#          venv-jax      jaxht[native,cuda12]==$JHT_VERSION, s2fft 1.5.0 (rebuilt with CUDA), ducc0,
#                        healpy; the jht-<version> step installs that version into an existing env
#          venv-torch    torch (CUDA wheel); then torch-harmonics at a pinned commit (HEALPix support)
#          venv-cuhpx    torch, cuHPX at a pinned commit (built with nvcc)
#          venv-cunusht  cupy, cufinufft, SHTns (GPU), lenspyx, cunuSHT at a pinned commit
#          toolchain     conda-forge CUDA toolkit (the torch wheel's CUDA version), gcc, cmake, fftw
# inputs writes the shared ground truth to $HTH_INPUTS (default $SCRATCH/hth/inputs), once.
# smoke  every library at nside 32 / 64 against the ground truth -> $OUT/smoke.jsonl
# gate   per library and kind: smoke failures, or errors >= 0.1 (a convention check; accuracy
#        is recorded, not gated), exclude it -> $OUT/passed.txt, $OUT/skip.txt; gpu / cpu run
#        the rest (everything if the gate has not run). cuHPX gets one retry with the opposite
#        (-1)^m convention before it is excluded.
# gpu    the GPU matrix -> $OUT/results.jsonl;  cpu  the Grace CPU matrix -> same file
# Build steps are time-limited (HTH_STEP_TIMEOUT, default 2700 s).
# Results and the log go to $OUT (default $SCRATCH/hth/<date>_<time>).
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${HTH_ROOT:-$WORK/hth}
INP=${HTH_INPUTS:-$SCRATCH/hth/inputs}
OUT=${HTH_OUT:-$SCRATCH/hth/$(date +%m%d_%H%M)}
PIXI=${PIXI:-$HOME/.pixi/bin/pixi}
PHASES=${*:-envs inputs smoke gate gpu cpu}

TORCH_INDEX=https://download.pytorch.org/whl/cu128
JHT_VERSION=0.8.2        # the jaxht release benchmarked (PyPI)
S2FFT_VERSION=1.5.0
TH_COMMIT=4a1c0165b      # torch-harmonics main, 2026-12-14 (HEALPix grids, unreleased v1.0.0)
CUHPX_COMMIT=d354672     # cuHPX main, 2026-11-16
CUNUSHT_COMMIT=7079a5e   # cunuSHT main, 2024-09-04
SHTNS_COMMIT=b00890b     # SHTns master, 2026-12-02 (3.8.1; its CUDA Python wrapper is complete)
PY=3.13

mkdir -p "$ROOT/envs" "$OUT" "$INP"
exec > >(tee -a "$OUT/run.log") 2>&1
stamp() { echo "=== $(date +%T) $*"; }
uv() { "$PIXI" exec --spec uv -- uv "$@"; }
stamp "node $(hostname), phases: $PHASES, root $ROOT, inputs $INP, out $OUT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "cores $(nproc), memory $(free -g | awk '/Mem/{print $2}') GB"

# run a build step once, under a time limit: its output goes to envs/<name>.log; success leaves
# envs/<name>.ok. The step runs in a fresh bash (set -e) holding this script's functions.
STEP_TIMEOUT=${HTH_STEP_TIMEOUT:-2700}
export ROOT PIXI PY TORCH_INDEX JHT_VERSION S2FFT_VERSION TH_COMMIT CUHPX_COMMIT CUNUSHT_COMMIT SHTNS_COMMIT
step() {
  local name=$1; shift
  if [ -f "$ROOT/envs/$name.ok" ]; then echo "$name: built"; return 0; fi
  stamp "build $name"
  if timeout --kill-after=60 "$STEP_TIMEOUT" bash -ec "$(declare -f); $*" > "$ROOT/envs/$name.log" 2>&1; then
    touch "$ROOT/envs/$name.ok"; echo "$name: ok"
  else
    echo "$name: FAILED (last lines of $ROOT/envs/$name.log):"; tail -15 "$ROOT/envs/$name.log"
  fi
}

venv() { [ -x "$ROOT/$1/bin/python" ] || uv venv -q --python "${2:-$PY}" "$ROOT/$1"; }
pipi() { local env=$1; shift; uv pip install -q --python "$ROOT/$env/bin/python" "$@"; }

build_jax() {
  venv venv-jax
  pipi venv-jax "jaxht[native,cuda12]==$JHT_VERSION" "jax[cuda12]" "s2fft==$S2FFT_VERSION" ducc0 healpy numpy
  "$ROOT/venv-jax/bin/python" -c "import jax, jht, s2fft; print(jax.devices(), jht.__version__)"
}

# jht's native CPU kernels (the cuda12 extra installs only the CUDA ones); require them to load
build_jht_native() {
  pipi venv-jax "jaxht-native==$("$ROOT/venv-jax/bin/python" -c "from importlib.metadata import version; print(version('jaxht'))")"
  JAX_PLATFORMS=cpu "$ROOT/venv-jax/bin/python" -c "
from jht import _native
assert _native.available(), _native.why_unavailable
print('jht native CPU kernels load')"
}

# jaxht at $JHT_VERSION (the step's name carries the version, so a new pin reinstalls it in an
# env built for an older one), its CPU and CUDA kernels at the same version, JAX unchanged;
# require the version, the CPU kernels and jht's CUDA kernels to load
build_jht() {
  local jv; jv=$("$ROOT/venv-jax/bin/python" -c "import jax; print(jax.__version__)")
  pipi venv-jax "jaxht[native,cuda12]==$JHT_VERSION" "jaxht-native==$JHT_VERSION" \
    "jaxht-native-cuda12==$JHT_VERSION" "jax[cuda12]==$jv"
  "$ROOT/venv-jax/bin/python" -c "
from importlib.metadata import version
import jax, jht
from jht import _native, _native_cuda
v = {p: version(p) for p in ('jaxht', 'jaxht-native', 'jaxht-native-cuda12')}
print(v, 'jax', jax.__version__, jax.devices())
assert set(v.values()) == {'$JHT_VERSION'} and jht.__version__ == '$JHT_VERSION', v
assert _native.available(), _native.why_unavailable
assert jax.devices()[0].platform == 'gpu', jax.devices()
assert _native_cuda.covers('legendre_synth', 0), 'jht CUDA kernels not loaded'
print('jht', jht.__version__, 'CPU and CUDA kernels load')"
}

# jaxht's cuda12 extra installs jht's CUDA kernels, not a CUDA build of JAX
# (docs/getting_started.md): add jax[cuda12] at the installed JAX version, and require the GPU
build_jax_cuda() {
  local v; v=$("$ROOT/venv-jax/bin/python" -c "import jax; print(jax.__version__)")
  pipi venv-jax "jax[cuda12]==$v"
  "$ROOT/venv-jax/bin/python" -c "import jax; d = jax.devices(); print(d); assert d[0].platform == 'gpu', d"
}

build_torch() {
  venv venv-torch
  pipi venv-torch --index-url "$TORCH_INDEX" torch
  pipi venv-torch numpy setuptools setuptools-scm wheel
  "$ROOT/venv-torch/bin/python" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
}

# s2fft's released wheels have no CUDA extension (its cuda12 extra and plugin package exist only
# on its main branch), so method="jax_cuda" raises MissingCUDASupport; s2fft's documented route
# is a source build with nvcc and CUDA_HOME
build_s2fft_cuda() {
  # it links cuFFT, cudart and culibos statically: conda-forge ships those archives apart from
  # the toolkit (CUDA 12: libculibos.a is in cuda-cudart-static), into targets/<arch>/lib, which
  # the cudaroot layout exposes as lib64
  local lib=$ROOT/cudaroot/lib64
  if [ ! -f "$lib/libcufft_static.a" ] || [ ! -f "$lib/libculibos.a" ]; then
    sed -i '/cuda-culibos-static/d' "$ROOT/toolchain/pixi.toml"
    (cd "$ROOT/toolchain" && "$PIXI" add libcufft-static cuda-cudart-static)
  fi
  ls -lL "$lib/libcufft_static.a" "$lib/libculibos.a" "$lib/libcudart_static.a"
  # its CMake keeps a cached CMAKE_CUDA_ARCHITECTURES (the compiler's default, sm_52) over its own
  # list: name the GH200's explicitly. The build runs in the toolchain's environment, the check
  # outside it (that environment's CUDA libraries keep JAX off the GPU)
  ( cuda_env
    pipi venv-jax --no-binary s2fft --reinstall-package s2fft \
      -C cmake.define.CMAKE_CUDA_ARCHITECTURES=90 "s2fft==$S2FFT_VERSION" )
  "$ROOT/venv-jax/bin/python" -c "
import jax; jax.config.update('jax_enable_x64', True)
import numpy as np, s2fft
assert jax.devices()[0].platform == 'gpu', jax.devices()
f = s2fft.inverse(np.zeros((16, 31), complex), 16, nside=8, sampling='healpix', method='jax_cuda', reality=True)
print('s2fft jax_cuda ok', f.shape, f.devices())"
}

# torch-harmonics always compiles small helper extensions, and CUDA ones when torch sees a GPU
# and a CUDA toolkit. The HEALPix SHT is plain torch and uses neither, so build with the GPU
# hidden (CPU helpers only) and the toolchain's g++ (Vista's default CXX is nvc++, which
# torch's extension builder rejects).
build_th() {
  cuda_env
  CUDA_VISIBLE_DEVICES="" TORCH_HARMONICS_BUILD_CUDA_EXTENSION=0 \
    "$PIXI" exec --spec uv -- uv pip install -q --python "$ROOT/venv-torch/bin/python" \
    --no-build-isolation "torch-harmonics @ git+https://github.com/NVIDIA/torch-harmonics@$TH_COMMIT"
  "$ROOT/venv-torch/bin/python" -c "import torch, torch_harmonics as th; print(torch.__version__, torch.cuda.is_available(), th.as_grid('healpix', nside=4))"
}

# conda-forge toolkit matching the torch wheel's CUDA, laid out as CMake's FindCUDAToolkit expects
build_toolchain() {
  local tv
  tv=$("$ROOT/venv-torch/bin/python" -c "import torch; print(torch.version.cuda)")
  mkdir -p "$ROOT/toolchain"
  cat > "$ROOT/toolchain/pixi.toml" <<EOF
[workspace]
name = "hth-toolchain"
channels = ["conda-forge"]
platforms = ["linux-aarch64"]
[dependencies]
cuda-toolkit = "$tv.*"
gxx = "13.*"
cmake = "*"
ninja = "*"
fftw = "*"
libcufft-static = "*"
cuda-cudart-static = "*"
EOF
  (cd "$ROOT/toolchain" && "$PIXI" install)
  local tc=$ROOT/toolchain/.pixi/envs/default
  local tgt; tgt=$(ls -d "$tc"/targets/*-linux | head -1)
  rm -rf "$ROOT/cudaroot"; mkdir -p "$ROOT/cudaroot"
  ln -s "$tc/bin" "$ROOT/cudaroot/bin"
  ln -s "$tgt/include" "$ROOT/cudaroot/include"
  ln -s "$tgt/lib" "$ROOT/cudaroot/lib64"
  ln -s "$tc/targets" "$ROOT/cudaroot/targets"
  "$ROOT/cudaroot/bin/nvcc" --version | tail -1
}

cuda_env() {  # compilers and CUDA for the source builds
  local tc=$ROOT/toolchain/.pixi/envs/default
  export PATH=$ROOT/cudaroot/bin:$tc/bin:$PATH
  export CUDA_HOME=$ROOT/cudaroot CUDA_PATH=$ROOT/cudaroot CUDAToolkit_ROOT=$ROOT/cudaroot
  export CUDA_TOOLKIT_ROOT_DIR=$ROOT/cudaroot CUDAToolkit_INCLUDE_DIR=$ROOT/cudaroot/include
  export CC=$tc/bin/gcc CXX=$tc/bin/g++ CUDAHOSTCXX=$tc/bin/g++
  export CPATH=$tc/include LIBRARY_PATH=$tc/lib:$ROOT/cudaroot/lib64 LD_LIBRARY_PATH=$tc/lib:${LD_LIBRARY_PATH:-}
  export CMAKE_CUDA_ARCHITECTURES=90 TORCH_CUDA_ARCH_LIST=9.0 CMAKE_PREFIX_PATH=$tc
}

build_cuhpx() {
  cuda_env
  venv venv-cuhpx
  pipi venv-cuhpx --index-url "$TORCH_INDEX" torch
  pipi venv-cuhpx numpy astropy torch_harmonics "scikit-build-core>=0.8" "pybind11>=2.12" healpy
  local src=$ROOT/src/cuHPX
  [ -d "$src" ] || git clone -q https://github.com/NVlabs/cuHPX "$src"
  git -C "$src" checkout -q "$CUHPX_COMMIT"
  pipi venv-cuhpx --no-build-isolation -C cmake.define.CMAKE_CUDA_ARCHITECTURES=90 "$src"
  "$ROOT/venv-cuhpx/bin/python" -c "import cuhpx, torch; s = cuhpx.iSHTCUDA(8, lmax=16, mmax=16); print('cuhpx ok')"
}

build_cunusht() {
  cuda_env
  rm -rf "$ROOT/venv-cunusht"   # a retry starts clean
  venv venv-cunusht 3.11
  # cunuSHT (2024) uses names NumPy 2 removed (np.longfloat, np.longcomplex): hold every install
  # in this venv to NumPy 1
  echo "numpy<2" > "$ROOT/cunusht-constraints.txt"
  pipi() { local env=$1; shift; uv pip install -q --python "$ROOT/$env/bin/python" -c "$ROOT/cunusht-constraints.txt" "$@"; }
  local maj; maj=$("$ROOT/cudaroot/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
  pipi venv-cunusht numpy scipy numexpr "cupy-cuda${maj}x" ducc0 healpy lenspyx jax nanobind \
    "scikit-build-core>=0.5" line_profiler logdecorator setuptools wheel
  # cufinufft: the binary wheel where one exists, else built from source with the toolkit above
  pipi venv-cunusht cufinufft || pipi venv-cunusht --no-binary cufinufft cufinufft
  # SHTns with GPU support, built with CUDA when CUDA_PATH points at a toolkit; its build backend
  # is py-build-cmake, which --no-build-isolation needs installed. From the repository: the PyPI
  # 3.8 sdist ships a CUDA wrapper (shtns_cuda_wrap.c) generated without SHTNS_GPU, whose GPU
  # calls only raise "shtns module not compiled for gpu"
  pipi venv-cunusht "py-build-cmake~=0.5.0"
  local shtns_src=$ROOT/src/shtns
  [ -d "$shtns_src" ] || git clone -q https://bitbucket.org/nschaeff/shtns.git "$shtns_src"
  git -C "$shtns_src" checkout -q "$SHTNS_COMMIT"
  pipi venv-cunusht --no-build-isolation "$shtns_src"
  pipi venv-cunusht pycuda || echo "pycuda failed (cunuSHT may still import without it)"
  local src=$ROOT/src/cunuSHT
  [ -d "$src" ] || git clone -q https://github.com/Sebastian-Belkner/cunuSHT "$src"
  git -C "$src" checkout -q "$CUNUSHT_COMMIT"
  # its CUDA module calls find_package(CUDA), a module CMake removed in 3.27 (the toolchain has
  # CMake 4): build it with an older CMake from the venv
  pipi venv-cunusht "cmake>=3.18,<3.27"
  PATH=$ROOT/venv-cunusht/bin:$PATH pipi venv-cunusht --no-build-isolation "$src/cunusht/c"
  # the Python package: its setup.py needs numpy.distutils (gone in NumPy 2) only to list the
  # pure-Python packages, so put the source tree on the venv's path instead
  local sp; sp=$("$ROOT/venv-cunusht/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  echo "$src" > "$sp/cunusht_src.pth"
  "$ROOT/venv-cunusht/bin/python" -c "import shtns, cupy; print('shtns', shtns.sht(31).nlm)"
  "$ROOT/venv-cunusht/bin/python" -c "import cunusht; print('cunusht ok')"
}

# HTH_ONLY="lib ..." restricts every phase to those libraries (e.g. a rerun of a few)
ONLY=${HTH_ONLY:-}
onlyargs() { [ -n "$ONLY" ] && echo "--libs $ONLY"; }

libargs() {  # the libraries that passed the smoke gate and the kinds it excluded
  [ -f "$OUT/passed.txt" ] && echo "--libs $(cat "$OUT/passed.txt") --skip $(cat "$OUT/skip.txt")" && return
  onlyargs
}

# cufinufft and SHTns's CUDA module were built with the toolchain's gcc 13 and need its newer
# libstdc++; in a Python process an earlier import loads the system's older one first, and
# both then fail to load (cufinufft: "not in system path"; SHTns falls back to its CPU module).
# This launcher puts the toolchain's lib/ first for the cunuSHT environment, and its nvcc and
# compilers for the kernels compiled at run time (Vista's default nvcc is the HPC SDK's).
build_cunusht_launcher() {
  local tc=$ROOT/toolchain/.pixi/envs/default
  cat > "$ROOT/py-cunusht" <<EOF
#!/bin/bash
export LD_LIBRARY_PATH=$tc/lib:\${LD_LIBRARY_PATH:-}
export PATH=$ROOT/cudaroot/bin:$tc/bin:\$PATH
export CUDA_PATH=$ROOT/cudaroot CUDA_HOME=$ROOT/cudaroot
exec $ROOT/venv-cunusht/bin/python "\$@"
EOF
  chmod +x "$ROOT/py-cunusht"
  "$ROOT/py-cunusht" -c "
import shtns, cufinufft, cunusht
assert shtns._shtns.__name__ == '_shtns_cuda', shtns._shtns.__name__
print('shtns cuda module, cufinufft and cunusht import')"
}

pyargs() {  # --py flavor=python for every environment that built
  local a=""
  [ -f "$ROOT/envs/jaxcuda.ok" ] && a+=" --py jax=$ROOT/venv-jax/bin/python"
  [ -f "$ROOT/envs/th.ok" ] && a+=" --py torch=$ROOT/venv-torch/bin/python"
  [ -f "$ROOT/envs/cuhpx.ok" ] && a+=" --py cuhpx=$ROOT/venv-cuhpx/bin/python"
  [ -f "$ROOT/envs/cunushtrun.ok" ] && a+=" --py cunusht=$ROOT/py-cunusht"
  echo "$a"
}

HTH="$ROOT/venv-jax/bin/python $HERE/hth.py"
# healpy's (OpenMP) and ducc0's thread pools size themselves from these; GNU nproc honours an
# inherited OMP_NUM_THREADS (TACC sets 1), so count the cores this process may use instead
NCORES=$("$ROOT/venv-jax/bin/python" -c "import os; print(len(os.sched_getaffinity(0)))")
export OMP_NUM_THREADS=$NCORES DUCC0_NUM_THREADS=$NCORES
export XLA_PYTHON_CLIENT_PREALLOCATE=false

for phase in $PHASES; do
  case $phase in
    envs)
      # HTH_REBUILD="step ...": build these again even if they finished before
      for s in ${HTH_REBUILD:-}; do rm -f "$ROOT/envs/$s.ok"; done
      step jax build_jax
      step jaxcuda build_jax_cuda
      step jhtnative build_jht_native
      step "jht-$JHT_VERSION" build_jht
      step torch build_torch
      step toolchain build_toolchain
      step th build_th
      step s2fftcuda build_s2fft_cuda
      step cuhpx build_cuhpx
      step cunusht build_cunusht
      step cunushtrun build_cunusht_launcher ;;
    inputs)
      stamp "inputs"
      $HTH inputs --out "$INP" --nside 32 64 256 512 1024 2048 4096 \
        --offgrid 128:20000 1000:1000000 1000:10000000 2000:1000000 2000:10000000 \
        4000:1000000 4000:10000000 ;;
    smoke)
      stamp "smoke"
      # shellcheck disable=SC2046
      $HTH run --matrix smoke --inputs "$INP" --out "$OUT/smoke.jsonl" --timeout 900 --budget 1 \
        $(pyargs) $(onlyargs)
      "$ROOT/venv-jax/bin/python" - "$OUT/smoke.jsonl" <<'EOF'
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    err = {k: f"{v:.1e}" for k, v in r.items() if k.startswith("err") and v is not None}
    tail = (r.get("stderr_tail") or [""])[-1][:100]
    print(f"{r['lib']:20s} {r['kind']:9s} {r['size']:5d} {r['status']:8s} {err if r['status'] == 'ok' else tail}")
EOF
      ;;
    gate)
      # libraries whose smoke cases all passed; cuHPX gets one retry with the opposite (-1)^m
      stamp "gate"
      files=("$OUT/smoke.jsonl")
      if [ -f "$ROOT/envs/cuhpx.ok" ] && ! $HTH gate "$OUT/smoke.jsonl" 2>/dev/null | grep -qw cuhpx; then
        echo "cuhpx failed the smoke test; retrying with HTH_CUHPX_M_SIGN=0"
        # shellcheck disable=SC2046
        HTH_CUHPX_M_SIGN=0 $HTH run --matrix smoke --libs cuhpx --inputs "$INP" \
          --out "$OUT/smoke_cuhpx_sign0.jsonl" --timeout 900 --budget 1 $(pyargs)
        if $HTH gate "$OUT/smoke_cuhpx_sign0.jsonl" 2>/dev/null | grep -qw cuhpx; then
          export HTH_CUHPX_M_SIGN=0; echo "cuhpx passes with HTH_CUHPX_M_SIGN=0"
          echo 0 > "$OUT/cuhpx_m_sign"
          files=("$OUT/smoke.jsonl" "$OUT/smoke_cuhpx_sign0.jsonl")
        fi
      fi
      if [ -f "$OUT/cuhpx_m_sign" ]; then
        # the first (failed) cuhpx run is superseded by the sign-0 run
        grep -v '"lib": "cuhpx' "$OUT/smoke.jsonl" > "$OUT/smoke_gate.jsonl"
        files=("$OUT/smoke_gate.jsonl" "$OUT/smoke_cuhpx_sign0.jsonl")
      fi
      $HTH gate "${files[@]}" --skip-out "$OUT/skip.txt" > "$OUT/passed.txt"
      echo "passed the smoke gate: $(cat "$OUT/passed.txt")"
      echo "excluded by the gate: $(cat "$OUT/skip.txt")" ;;
    gpu)
      stamp "gpu matrix"
      [ -f "$OUT/cuhpx_m_sign" ] && export HTH_CUHPX_M_SIGN=0
      # shellcheck disable=SC2046
      $HTH run --matrix gpu --inputs "$INP" --out "$OUT/results.jsonl" $(pyargs) $(libargs) ;;
    preflight)
      # stop at once if the node's cores are not all this job's, or jht's CPU kernels do not load
      stamp "preflight"
      aff=$("$ROOT/venv-jax/bin/python" -c "import os; print(len(os.sched_getaffinity(0)))")
      echo "cores available to this process: $aff of $(grep -c ^processor /proc/cpuinfo)"
      if [ "${aff:-0}" -lt 64 ]; then echo "PREFLIGHT FAILED: only ${aff:-?} cores"; exit 1; fi
      echo "OMP_NUM_THREADS=$OMP_NUM_THREADS DUCC0_NUM_THREADS=$DUCC0_NUM_THREADS"
      if [ "${OMP_NUM_THREADS:-0}" -lt 64 ]; then echo "PREFLIGHT FAILED: OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}"; exit 1; fi
      if ! "$ROOT/venv-jax/bin/python" -c "
import ducc0; n = ducc0.misc.thread_pool_size(); print('ducc0 thread pool', n); assert n >= 64"; then
        echo "PREFLIGHT FAILED: ducc0 thread pool"; exit 1
      fi
      if ! JAX_PLATFORMS=cpu "$ROOT/venv-jax/bin/python" -c "
import jht
from jht import _native
print('jht', jht.__version__, 'native CPU kernels', _native.available())
assert jht.__version__ == '$JHT_VERSION' and _native.available()"; then
        echo "PREFLIGHT FAILED: jht $JHT_VERSION with its native CPU kernels"; exit 1
      fi
      echo "preflight ok" ;;
    redo)
      stamp "redo matrix"
      # shellcheck disable=SC2046
      $HTH run --matrix redo --inputs "$INP" --out "$OUT/results.jsonl" $(pyargs) ;;
    cpu)
      stamp "cpu matrix"
      # shellcheck disable=SC2046
      $HTH run --matrix cpu --inputs "$INP" --out "$OUT/results.jsonl" $(pyargs) $(libargs) ;;
    *) echo "unknown phase $phase" ;;
  esac
done
stamp "done: $OUT"
