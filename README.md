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
