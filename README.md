# Logistic regression with gradient descent

## Requirements

- C++17 compiler
- CMake 3.16 or newer
- OpenMP support in the compiler
- JsonCpp development package

On Debian/Ubuntu, install JsonCpp with `sudo apt install libjsoncpp-dev`.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Run

```sh
build/logreg_train --help
build/logreg_train --backend openmp --threads 4 --n-samples 10000 \
  --n-features 16 --batch-size 64 --epochs 20
```

Save a full configuration for later runs with `--save-config FILE [options]`, then run it with `--config FILE`. A config-file run does not accept CLI overrides.

Use `--data-csv FILE` (JSON field `data_csv`) to train on CSV data. The header is
`x1,x2,...,xN,label`. Feature values must be finite decimal numbers written with
a decimal point, and labels must be `0` or `1`. Each class needs at least three
records for the stratified train/validation/test split. CSV dimensions come from
the file. The generator is used by default.

Enable the optional MPI backend with `-DLOGREG_ENABLE_MPI=ON` at CMake configure
time. Install an MPI runtime and C/C++ development headers (for example
`libopenmpi-dev` and `openmpi-bin` on Debian/Ubuntu, or Microsoft MPI and its
SDK on Windows). Run `mpiexec -n 4 build/logreg_train --backend mpi`. Rank zero
loads the data and writes the artifacts. The measurement CSV uses `mpi-local`
when all ranks report the same host name.

Enable the optional CUDA backend with `-DLOGREG_ENABLE_CUDA=ON` and a CUDA
toolkit compatible with your host compiler and NVIDIA driver (CMake 3.18+).
For example, set `-DCMAKE_CUDA_ARCHITECTURES=89` for RTX 4070 and run
`build/logreg_train --backend cuda --cuda-block-size 128`. The block size must
be a power of two between 32 and 1024. CTest labels the CUDA test `requires_gpu`.

## Batch-size experiments

```sh
build/logreg_train --backend openmp --threads 4 --n-samples 16384 --n-features 32 \
  --batch-sizes 32,128,512 --seed 17 --warmups 1 --repeats 5 --experiment-dir build/batch-study
```

Batch sizes must be unique positive integers. The experiment keeps the prepared
splits and other training settings fixed, starts each run from the same
initial weights, and records at least five repetitions per size after warm-up.
Use `--save-config FILE` with the experiment options and `--config FILE` to
replay them. The destination must be new or empty. It receives the full
configuration, raw per-run and per-epoch CSVs, a median/IQR summary, and one
test-set evaluation of the checkpoint selected on validation.

The [experiment report](docs/report/req2_4.md) links the raw measurements,
figures, and commands for reproducing the batch, CPU scaling, and GPU studies.
