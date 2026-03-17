# Contributing

Thank you for considering a contribution to **lob-bayes-sim**. This document covers the workflow, coding standards, and how to run the test suite before opening a pull request.

---

## Getting started

```bash
# Fork on GitHub, then:
git clone https://github.com/YOUR_USERNAME/lob-bayes-sim.git
cd lob-bayes-sim
git checkout -b feature/your-feature-name
```

---

## Building

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTS=ON -DBUILD_BENCHMARKS=ON
cmake --build build -j$(nproc)
```

---

## Running the test suite

All PRs **must** pass the full test suite before review:

```bash
cd build
ctest --output-on-failure
```

If you add a new module, add a matching `tests/test_<module>.cpp` and register it in `CMakeLists.txt`.

---

## Coding standards

- **C++17**, no external dependencies beyond the standard library and `<threads>`.
- Use `clang-format` (`.clang-format` at repo root) — style is based on LLVM with 4-space indent.
- Every public function in `include/` must have a Doxygen-style comment describing parameters and return value.
- Prefer `const` and `[[nodiscard]]` where appropriate.
- Avoid raw owning pointers; use `std::unique_ptr` / `std::shared_ptr`.
- Keep headers dependency-free — do **not** include heavy STL headers in public headers unless absolutely required.

---

## Areas open for contribution

| Area | Description |
|---|---|
| **Jump-diffusion** | Add Merton / Kou jump-diffusion models to `simulator.hpp` |
| **HMC sampler** | Replace M-H with Hamiltonian Monte Carlo for better mixing |
| **Multi-asset** | Extend LOB to support correlated asset pairs for spread strategies |
| **Python bindings** | `pybind11` wrapper exposing `LimitOrderBook` and `MCMCSampler` to Python |
| **JSON output** | `--json` flag in `main.cpp` for piping results to `python/lob_analysis.py` |
| **Tick data loader** | CSV tick-data replayer feeding real orders into the LOB |
| **Calibration** | MLE / MAP calibration of GBM parameters from historical data |

---

## Pull request checklist

- [ ] All existing tests pass
- [ ] New functionality has matching unit tests
- [ ] Public API changes are documented in the header
- [ ] `CHANGELOG.md` entry added under `[Unreleased]`
- [ ] No new compiler warnings at `-Wall -Wextra`

---

## Reporting bugs

Open an issue with:
1. OS and compiler version
2. Minimal reproducing code snippet
3. Expected vs actual behaviour
