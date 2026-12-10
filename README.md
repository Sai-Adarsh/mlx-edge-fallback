# MLX edge fallback

## What it is

A C++ chat client that runs a local 3B model with MLX on Apple Silicon when the cloud returns HTTP 503.

## How to run

The demo injects HTTP 503 and prints a fixture response. Requires CMake 3.27+, C++20, and libcurl.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/edge_fallback --demo
```

## Reference

- [Set up MLX and a local model](docs/reference.md#run-a-local-3b-model)
- [Cloud outage behavior](docs/reference.md#back-off-during-a-cloud-outage)
- [Prompt-prefix reuse and its benchmark](docs/reference.md#reuse-the-start-of-a-prompt)
- [First-token and decode benchmarks](docs/reference.md#measure-first-token-and-decode-timing)
- [Tests and coverage](docs/reference.md#tests)
