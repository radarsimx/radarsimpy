# Changelog

All notable changes to this project will be documented in this file.

---

## [Unreleased]

### Added

- `radarsimpy.isaac_kit` for simulating radar in NVIDIA Isaac Sim and OpenUSD scenes:
  - `IsaacScene` turns prims into mesh targets, mounts the radar on a prim, and converts the stage to RadarSimPy's Z-up, meter coordinates
  - `IsaacRadarSensor` runs `sim_radar` once per radar frame inside the simulation loop, using velocities from the physics engine
  - `TrajectoryRecorder` records a run and simulates it in one call
  - `pxr` is only needed when the kit is used. Outside Isaac Sim, install `usd-core` to read USD files
- Isaac Sim setup guide, with links to the [radarsimis](https://github.com/radarsimx/radarsimis) example project

---

## [15.6.0] - 2026-11-23

### Removed

- Python 3.10 support. Python 3.11 or later is now required
- Packages for Intel (x86-64) Macs. macOS packages are built for Apple Silicon only

### Changed

- Windows and Linux now ship one module that runs on the GPU when available and falls back to the CPU otherwise. The packages are renamed from `*_GPU` to `*_CPU_GPU` (for example `Windows_x86_64_CPU_GPU.zip`). macOS stays CPU-only
- The CUDA module no longer needs the CUDA Toolkit installed to import
- `gpu_available()` returns `False` for GPUs too old for the build (such as Pascal or Volta with CUDA 13), so the simulation falls back to the CPU instead of failing
- Faster CPU runs of the CUDA module (up to 1.4x), now on par with a CPU-only build
- Dependencies are managed with [uv](https://docs.astral.sh/uv/) in `pyproject.toml` and `uv.lock`, replacing the `requirements*.txt` files. Run `uv sync` to set up a development environment. New optional extras: `mesh` and `gltf`
- Linux ARM64 is now listed as supported in the docs
- Build tools: CUDA 13.4.3, Xcode 26.6, and a new Ubuntu 26.04 GPU test entry
- Faster CI: the CUDA toolkit is cached, and the C++ tests run once per platform instead of in every job
- Rewritten User Guide
- Updated `radarsimcpp` to v15.6.0

---

## [15.5.0] - 2026-10-13

### Added

- Linux ARM64 packages for Ubuntu 22.04, 24.04 and 26.04 (CPU and CUDA 13)
- User Guide pages on the system model, transmitter, receiver and mutual interference, plus sections on pulsed waveforms and simultaneous transmit channels
- `RADARSIMX_DEVICE_PARITY` build option for GPU results that match the CPU bit for bit (about 1.7x slower, off by default)
- `sim_radar` raises `[ERROR_PO_LUT_OVERFLOW]` when a scene has too many scattering points, instead of returning an incomplete result
- `radarsimpy.lib.np_float`, the NumPy float type the package was built with
- `benchmarks/precision_ab.py` to compare the accuracy and speed of two builds
- New tests for back propagation, pulsed radar and modulation

### Fixed

- `back_propagating=True` placed multi-bounce returns at too short a range
- Pulsed radar: targets beyond the unambiguous range could produce ghost returns with random amplitude
- Waveform modulation started one sample too early
- With `level=None`, the first sample of a pulse could be wrong for some sample counts (41, 47, 55, ...)
- GPU mesh simulation with phase noise failed with a CUDA error (regression in 15.4.0)
- Documentation errors about simultaneous transmit channels, `theta` and `pitch`, and `mod_t` spacing

### Changed

- Faster simulation using mixed precision: range, delay and phase stay in double precision, the rest uses single. Mesh baseband is about 4x faster on the GPU; point targets and interference are 1.1x-2.6x faster on the GPU and up to 4.4x on the CPU. Results change by less than -113 dBc
- Interference simulation on the CPU now uses all cores
- Redesigned back propagation. Direct and back-propagated returns are computed in one pass, blocked returns are dropped, and `ray_filter` counts every reflection on the path. Results are unchanged when the flag is off
- `float_t` in `type_def.pxd` sets the precision of the whole package: `float` (default) or `double`
- Tests compare against the signal peak instead of element by element
- Rewritten coordinate systems page and redrawn figures
- Updated `radarsimcpp` to v15.5.0

---

## [15.4.0] - 2026-09-09

### Added

- `radarsimpy.animation_kit` turns a keyframe-animated glTF/GLB model into targets, so rotors, wheels and flight paths move as authored in the file. Requires `pygltflib`
- `mesh_kit.load_mesh` accepts an in-memory `{"points": ..., "cells": ...}` dictionary instead of a file path
- `gate_delay` in `Receiver` for range-gated (stretch) processing, so long-range FMCW radars no longer alias. Defaults to `0` (previous behavior)
- New properties: `Receiver.gate_delay`, `Receiver.gate_range`, `Radar.chirp_slope`, `Radar.unambiguous_range_span` and `Radar.unambiguous_range_window`
- Automatic CPU fallback when a GPU build runs on a machine without a usable GPU
- `simulator.gpu_available()` reports whether simulations can run on the GPU
- `RADARSIMX_CUDA_ARCHITECTURES` limits a GPU build to chosen CUDA architectures for faster local builds
- `--deps` build option to use the bundled third-party libraries (`repo`) or download them (`release`)
- Benchmark and reference-capture scripts under `benchmarks/`

### Fixed

- `import_mesh_module` docstring listed the wrong backend search order

### Changed

- Much faster mesh simulation with unchanged results: 1.1x-8.2x on the GPU and 2.9x-6.3x on the CPU
- GPU builds now use OpenMP on the CPU path, so `device="cpu"` is no longer single-threaded
- Faster `sim_rcs` on large scenes (up to 10x on GPUs with limited memory)
- Slight changes in simulation output from five geometry and material fixes in `radarsimcpp`. Targets at high elevation are the most affected (up to 2.8 dB lower at 45 degrees)
- `Radar.timestamp` starts at `gate_delay` instead of 0
- Phase noise correlation now uses the delay relative to the range gate
- `sim_radar`, `sim_rcs` and `sim_lidar` all accept `device="auto"` (default), `"gpu"` or `"cpu"`. Only an explicit `"gpu"` warns when it falls back to the CPU
- Updated `radarsimcpp` for range gate support

---

## [15.3.0] - 2026-07-25

### Added

- `get_scene_state` function (`radarsimpy.scene`) to compute target meshes plus transmitter/receiver channel locations and radar boresight direction at one or more query timestamps, using C++-accelerated rotation
- Ubuntu 26.04 (GCC-15) support across CI, release workflows, and build documentation
- CUDA 13.3.1 toolkit support in CI/release workflows

### Changed

- Split the monolithic `cp_radarsimc.pyx` Cython module into `cp_radarsimc_helpers.pyx`, `cp_radarsimc_mesh.pyx`, `cp_radarsimc_points.pyx`, and `cp_radarsimc_radar.pyx` for maintainability
- Improved handling of time-varying location/speed/rotation/rotation_rate parameters: per-axis scalars are now broadcast and combined with time-varying axes instead of requiring all axes to share the same shape
- Centralized CI build/test matrices into a shared setup job and refactored artifact packaging (dynamic zip/tar packing, generated READMEs, build-summary output) across release and unit-test workflows
- macOS CI now builds with Clang on macOS 26 (Xcode 26.4.1) instead of GCC
- Updated documentation: CUDA 13 GPU compute-capability requirement (7.5+/Turing), supported Python range (3.10-3.14), lowered minimum CMake version to 3.18, `--tier` renamed to `--license` in build docs, added `--jobs`, refreshed macOS/Ubuntu platform support notes
- Updated `radarsimcpp` submodule to v15.3.0 (conditional license-flag initialization, MSVC `/NODEFAULTLIB` linker fix, mbedTLS 4.2.0)

---

## [15.2.0] - 2026-04-19

### Added

- Normals, range, and intensity fields to LiDAR simulation output; intensity is computed using a Lambertian model ($\cos(\theta_i) / r^2$)
- SSB (single-sideband) phase-noise parameters (`pn_f`, `pn_power`, `pn_fs`, `pn_seed`, `pn_validation`) in `Transmitter` for C++-side per-frame phase noise generation
- Receiver noise simulator with deterministic noise generation
- Phase noise generator with spectral noise shaping support
- License data now includes organization and license type fields
- Noise simulation test suite (`test_noise_simulation.py`)
- Receiver noise and transmitter phase noise documentation pages
- Warning when GPU execution is selected but CUDA is unavailable at runtime
- CUDA error detection after kernel launches and device initialization
- GPU memory reservation during device initialization

### Changed

- Replaced Python/NumPy receiver noise generation in `sim_radar` with C++ `NoiseSimulator` for performance and accuracy
- Refactored `sim_radar`: centralized parameter validation, preallocated contiguous baseband/noise buffers, simplified CPU/GPU execution paths
- Refactored Cython radar bindings with dedicated helpers for mesh loading, material parsing, and deprecated parameter handling
- Reorganized Cython interface headers for readability; no API changes
- Optimized antenna pattern precomputation and modulation handling to reduce per-sample overhead
- Optimized BVH traversal, waveform phase calculation, and ray initialization for improved performance
- Optimized phase noise LUT indexing and table sizes
- Refactored interference simulator for improved clarity and performance
- mbedTLS now built from source with static linking; removed vcpkg CI build steps

### Removed

- Batch build scripts (`batch_build.bat`, `batch_build.sh`)

### Fixed

- Error code propagation from C++ simulators (`RadarSim::Run`, `NoiseSimulator::Run`, `LidarSimulator::Run`, `InterferenceSimulator::Run`, `RcsSimulator::Run`) to Python
- RCS simulator now raises `RuntimeError` on non-zero error codes
- GPU availability check is now compile-guarded for non-CUDA builds
- Fixed Cython exception handling in mesh loading helper

---

## [15.1.0] - 2026-03-04

### Added

- `density` parameter to target APIs for per-target ray density control (0.0 uses global density)
- `environment` flag to target APIs to mark large surrounding surfaces, using reduced ray density to improve simulation efficiency
- `dry_run` in `sim_radar` to run setup and validation without ray tracing
- Runtime validation of target dictionary keys with `UserWarning` for unrecognized keys to catch typos and silently ignored properties
- Ray-tracing simulation documentation page covering `density`, `level`, `ray_filter`, `back_propagating`, `skip_diffusion`, and `environment` parameters

### Changed

- Updated trial/license messaging across the codebase to prompt users to "purchase a license"
- Simplified trial mesh size error message formatting
- Updated CI GitHub Actions versions

### Removed

- Deprecated `frame_time` and `interf_frame_time` parameters from `sim_radar`

### Fixed

- Interference simulation now uses separate baseband buffers (`bb_real_interf`/`bb_imag_interf`) to prevent overwriting primary signal buffers

---

## [15.0.1] - 2026-02-11

### Changed

- Refactored `__init__.py` to improve module initialization structure

### Removed

- `initialize_license` alias and optional gating from license module

---

## [15.0.0] - 2026-02-09

### Added

- License management system with mbedTLS integration
- `set_license()` API for license configuration
- Support for multiple license files
- Automatic license initialization on module import
- Packaging scripts for Windows and Linux/macOS platforms

### Changed

- Consolidated simulator imports from unified module
- Simplified CI packaging by removing build tiers
- Updated license API usage and free-tier checks
- Enhanced build scripts for better library handling
- Updated radarsimcpp submodule with licensing support

### Removed

- Ubuntu CUDA 12 GPU workflow from CI
- Vehicle STL model files from repository
- Build tier system

---

## [14.2.0] - 2026-01-09

### Added

- Python 3.14 support across all build and test matrices
- Doppler sign convention documentation page
- Sample size consistency check between Python and C++ implementations
- Comprehensive documentation expansion for build, dependencies, features, and coordinate systems

### Changed

- Updated minimum Python requirement to 3.10+ (dropped Python 3.9 support)
- Updated CUDA version to 13.1.0 in existing GPU workflows
- Updated macOS x64 CI to use Xcode 16.4 and macos-15-intel
- Expanded and clarified installation guide with platform-specific details
- Improved coordinate system and Doppler sign convention documentation
- Allow `prp` and `f_offset` parameters in Transmitter to accept List types
- Updated HDF5 libs to v2.0.0

### Removed

- Python 3.9 from all CI build and test matrices

### Fixed

- Validation error when Python `samples_per_pulse` mismatches C++ `sample_size_`

---

## [14.1.0] - 2025-11-12

### Added

- Device selection support for `sim_radar` with `device` parameter ("cpu" or "gpu")
- Execution policy support in Cython bindings for CPU/GPU execution
- CPU device tests for mesh-based radar simulation

### Changed

- Reorganized README usage examples for better clarity
- Improved docstrings for `sim_radar` and `sim_rcs` parameters
- Consolidated artifact packing and build summary jobs

### Removed

- Deprecated `frame_time` and `interf_frame_time` parameters from `sim_radar`
- Redundant build summary steps from release workflows
- Unused `vector` import from `simulator_radar.pyx`

### Fixed

- Motion plan in `Radar` not being properly loaded
- Error handling for `PointSimulator::Run` in `sim_radar` (CPU/GPU)
- Error code enum import path to use `core/enums.hpp`
- `_FREETIER_` macro type in setup.py

---

## [14.0.0] - 2025-09-29

### Added

- Smart pointer-based memory management across all radar components
- Automatic resource handling with RAII patterns
- Modern C++ architecture for safer GPU memory usage

### Changed

- Upgraded to `std::shared_ptr` for transmitter, receiver, and radar objects
- Improved API design for radar configuration and channel setup
- Enhanced performance and modularity in simulation components
- Optimized simulation loops for better efficiency
- Improved internal testing structure and CI configurations

### Deprecated

- `frame_time` parameter in `sim_radar()` (use new timestamp logic via `Radar` constructor)

### Removed

- Manual memory cleanup routines (replaced by automatic RAII)
- Redundant code in simulation engine

### Fixed

- Error code handling in Python bindings
- Memory management issues in GPU operations
- Resource leaks in radar component lifecycle
