# distutils: language = c++

"""
The Python Module for Radar Simulation

This module provides advanced radar simulation capabilities,
enabling users to simulate radar baseband responses for complex scenes.
It supports point targets, 3D mesh objects, and offers features such as
ray-tracing, interference modeling, and noise simulation.

---

- Copyright (C) 2018 - PRESENT  radarsimx.com
- E-mail: info@radarsimx.com
- Website: https://radarsimx.com

::

    ██████╗  █████╗ ██████╗  █████╗ ██████╗ ███████╗██╗███╗   ███╗██╗  ██╗
    ██╔══██╗██╔══██╗██╔══██╗██╔══██╗██╔══██╗██╔════╝██║████╗ ████║╚██╗██╔╝
    ██████╔╝███████║██║  ██║███████║██████╔╝███████╗██║██╔████╔██║ ╚███╔╝ 
    ██╔══██╗██╔══██║██║  ██║██╔══██║██╔══██╗╚════██║██║██║╚██╔╝██║ ██╔██╗ 
    ██║  ██║██║  ██║██████╔╝██║  ██║██║  ██║███████║██║██║ ╚═╝ ██║██╔╝ ██╗
    ╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚═╝╚═╝     ╚═╝╚═╝  ╚═╝

"""

import warnings

# NumPy imports
import numpy as np
cimport numpy as np
np.import_array()

# Cython decorators
cimport cython

# C++ type definitions
from libcpp.string cimport string
from libcpp cimport bool
from libcpp.memory cimport shared_ptr, make_shared
from radarsimpy.includes.type_def cimport (
    float_t,
    int_t
)

# RadarSimX core components
from radarsimpy.includes.rsvector cimport Vec2
from radarsimpy.includes.radarsimc cimport (
    Radar,
    TargetsManager,
    PointsManager,
    MeshSimulator,
    PointSimulator,
    InterferenceSimulator,
    NoiseSimulator,
    RadarSimErrorCode,
    cpu_policy,
    gpu_policy
)

# License management
from radarsimpy.license import is_licensed

# RadarSimX library components
from radarsimpy.lib.cp_radarsimc cimport (
    cp_Radar,
    cp_AddTarget,
    cp_AddPoint
)

from radarsimpy.mesh_kit import import_mesh_module

# GemmBaseband::kModelErrorWarnCycles: above this estimated phase error (cycles)
# the GEMM baseband's error may reach -60 dBc of the peak.
_GEMM_MODEL_ERROR_WARN = 5e-3

# Constants for better maintainability
cdef:
    int_t MAX_RAY_REFLECTIONS = 10
    int_t DEFAULT_MIN_REFLECTIONS = 0

cdef inline void validate_free_tier_limits(radar, list targets):
    """
    Validates limitations for the free tier version.
    
    :param radar: The radar configuration object
    :param targets: List of targets to simulate
    :raises RuntimeError: If free tier limitations are exceeded
    """
    if is_licensed():
        return
        
    if len(targets) > 2:
        raise RuntimeError(
            "\nTrial Version Limitation - Target Count\n"
            "----------------------------------------\n"
            "Current limitation: Maximum 2 targets\n"
            "Your scene: {} targets\n\n"
            "To simulate more targets, please purchase a license:\n"
            "→ https://radarsimx.com/product/radarsimpy/\n"
            .format(len(targets))
        )

    if radar.radar_prop["transmitter"].txchannel_prop["size"] > 1:
        raise RuntimeError(
            "\nTrial Version Limitation - Transmitter Channels\n"
            "----------------------------------------------\n"
            "Current limitation: 1 transmitter channel\n"
            "Your configuration: {} channels\n\n"
            "To use multiple transmitter channels, please purchase a license:\n"
            "→ https://radarsimx.com/product/radarsimpy/\n"
            .format(radar.radar_prop["transmitter"].txchannel_prop["size"])
        )

    if radar.radar_prop["receiver"].rxchannel_prop["size"] > 1:
        raise RuntimeError(
            "\nTrial Version Limitation - Receiver Channels\n"
            "-------------------------------------------\n"
            "Current limitation: 1 receiver channel\n"
            "Your configuration: {} channels\n\n"
            "To use multiple receiver channels, please purchase a license:\n"
            "→ https://radarsimx.com/product/radarsimpy/\n"
            .format(radar.radar_prop["receiver"].rxchannel_prop["size"])
        )

cdef inline raise_err(RadarSimErrorCode err):
    """
    Raises appropriate runtime errors based on simulation error types.

    This function handles error reporting for various simulation scenarios,
    providing detailed error messages and potential solutions.

    :param RadarSimErrorCode err: The error type encountered during simulation
    :raises RuntimeError: When a simulation error is encountered, with detailed message
    """
    if err == RadarSimErrorCode.RADARSIMCPP_ERROR_TOO_MANY_RAYS_PER_GRID:
        raise RuntimeError(
            "[ERROR_TOO_MANY_RAYS_PER_GRID] The simulation is attempting to launch an "
            "excessive number of rays in a grid, which exceeds system's memory limitations. "
            "To resolve this issue, please try one or both of the following solutions:\n"
            "1. Reduce the `grid` dimensions for the Transmitter (Tx) Channel.\n"
            "2. Decrease the `density` parameter value in your `sim_radar()` function call."
        )
    if err == RadarSimErrorCode.RADARSIMCPP_ERROR_PO_LUT_OVERFLOW:
        raise RuntimeError(
            "[ERROR_PO_LUT_OVERFLOW] The scene produced more scattering points than the "
            "physical-optics lookup table can hold, so some would have been discarded. "
            "Rather than return a quietly incomplete result, the simulation stops.\n"
            "1. Decrease the `density` parameter value in your `sim_radar()` function call.\n"
            "2. Narrow `ray_filter`, which also caps how deep rays are traced.\n"
            "3. Mark large surrounding surfaces with `skip_diffusion=True`."
        )
    else:
        raise RuntimeError(f"Simulation error occurred with code: {err}")


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(False)
cpdef sim_radar(radar, targets, density=1, level=None, interf=None,
                ray_filter=None, back_propagating=False, device="auto", log_path=None, dry_run=False,
                gemm_baseband=False):
    """
    sim_radar(radar, targets, density=1, level=None, interf=None, ray_filter=None,
              back_propagating=False, device="auto", log_path=None, dry_run=False,
              gemm_baseband=False)

    Simulates the radar's baseband response for a given scene.

    This function generates the radar's baseband response using the provided radar configuration and target data.
    It supports both ideal point targets and 3D mesh objects, and allows for varying levels of fidelity in the simulation.
    Additional options include interference modeling, ray density specification, and logging of simulation data.

    :param Radar radar:
        The radar object to be used for the simulation.
    :param list targets:
        The list of targets in the scene. Targets can be either ideal point targets or 3D mesh objects.

        - **3D Mesh Target**:
          A target represented as a 3D model. Each target is defined as a dictionary with the following keys:

            - **model** (*str*): Path to the target model file.
            - **origin** (*numpy.ndarray*): Origin position (rotation and translation center) of the target model [x, y, z] in meters. Default: ``[0, 0, 0]``.
            - **location** (*numpy.ndarray*): Location of the target in meters [x, y, z]. Default: ``[0, 0, 0]``.
            - **speed** (*numpy.ndarray*): Target velocity in meters per second [vx, vy, vz]. Default: ``[0, 0, 0]``.
            - **rotation** (*numpy.ndarray*): Target orientation in degrees [yaw, pitch, roll]. Default: ``[0, 0, 0]``.
            - **rotation_rate** (*numpy.ndarray*): Target's angular velocity in degrees per second [yaw rate, pitch rate, roll rate]. Default: ``[0, 0, 0]``.
            - **permittivity** (*complex*): Target's permittivity. Defaults to a perfect electric conductor (PEC).
            - **unit** (*str*): Unit of the target model. Supported values: ``mm``, ``cm``, ``m``. Default: ``m``.
            - **skip_diffusion** (*boolean*): Flag to skip the calculation of diffusion reflections of this object. Enable this for large reflectors, such as the ground plane, to reduce processing load. Default: ``False``.
            - **environment** (*boolean*): Flag to mark this object as an environment target. Environment targets use reduced ray density to improve simulation efficiency, which is useful for large surrounding surfaces such as ground planes, walls, or terrain. Default: ``False``.

        - **Ideal Point Target**:
          A simplified target defined as a point in space. Each target is represented as a dictionary with the following keys:

            - **location** (*numpy.ndarray*): Target location in meters [x, y, z].
            - **rcs** (*float*): Target's radar cross-section (RCS) in dBsm.
            - **speed** (*numpy.ndarray*): Target velocity in meters per second [vx, vy, vz]. Default: ``[0, 0, 0]``.
            - **phase** (*float*): Target phase in degrees. Default: ``0``.

        *Note*: Target parameters can be time-varying by using ``Radar.timestamp``. For example:
        ``location = (1e-3 * np.sin(2 * np.pi * 1 * radar.timestamp), 0, 0)``

    :param float density:
        Ray density, defined as the number of rays per wavelength. Default: ``1.0``.
    :param str or None level:
        Fidelity level of the simulation. Default: ``None``.

        - ``None`` or ``"frame"``: Perform one ray-tracing simulation for the entire frame.
        - ``"pulse"``: Perform ray-tracing for each pulse.
        - ``"sample"``: Perform ray-tracing for each sample.
    :param Radar or None interf:
        Interference radar object. Default: ``None``.
    :param list or None ray_filter:
        Filters paths by their number of reflections, counted end to end.
        Only paths whose count falls between ``ray_filter[0]`` and
        ``ray_filter[1]`` are included. With ``back_propagating`` enabled the
        reflections a return takes on its way out are counted too.
        ``ray_filter[1]`` also caps how deep rays are traced.
        Default: ``None`` (no filtering).
    :param bool back_propagating:
        Whether a scattering point may send energy back to the receiver by
        reflecting off the surfaces its ray arrived over, rather than only in a
        straight line. Captures returns that leave a target, bounce off
        something and only then arrive -- the paths that matter inside a tunnel.
        Adds nothing to a scene where rays do not bounce. Default: ``False``.
    :param str device:
        Execution device for the simulation. Default: ``"auto"``.

        - ``"auto"``: Use the GPU when this build has CUDA support and the machine has a
          usable CUDA device, otherwise use the CPU. No warning is raised, because no
          specific device was requested.
        - ``"gpu"``: Execute simulation on GPU using CUDA. When the module was not built with
          CUDA support, or when the machine has no usable CUDA device, the simulation
          falls back to CPU execution and reports it as a ``RuntimeWarning`` -- an explicit
          request that could not be honoured is worth knowing about, particularly when
          timing a run.
        - ``"cpu"``: Execute simulation on CPU only.
    :param str or None log_path:
        Path to save ray-tracing data. Default: ``None`` (does not save data).
    :param bool dry_run:
        Whether to enable dry run mode. When enabled, the simulation will skip actual ray tracing
        while still performing setup and validation. Default: ``False``.
    :param bool gemm_baseband:
        Experimental. Compute the mesh targets' baseband as matrix multiplies
        (cuBLAS) instead of one term per ray path, pulse and sample. Much faster
        on scenes with many paths, pulses and samples, and close to the default
        result (errors of -75 dBc or lower against it). Needs a GPU run, a
        library built with ``GPU_GEMM_BASEBAND`` (GPU builds are), and cuBLAS of
        the build's CUDA version at run time: NVIDIA's pip package
        (``pip install nvidia-cublas`` for CUDA 13, ``nvidia-cublas-cu12`` for
        CUDA 12) or the CUDA toolkit on ``PATH`` or ``CUDA_PATH``. Applies only
        at the ``"frame"`` fidelity level, and with phase noise only when pulses
        start a whole number of samples apart. Otherwise the default baseband
        runs. Point targets are not affected. Its accuracy drops for very fast
        targets passing close to the radar (the Doppler changes across the
        frame): a ``RuntimeWarning`` is issued when the estimated error may
        reach -60 dBc of the peak; the default baseband is exact there. When
        set, the result includes ``gemm_baseband_used`` and
        ``gemm_baseband_model_error``. Default: ``False``.

    :return:
        A dictionary containing the simulated baseband response and related data:

        - **baseband** (*numpy.ndarray*): Time-domain baseband data with shape ``[channels/frames, pulses, samples]``. 
          The channel/frame order is as follows (with ``K`` frames, ``M`` Tx channels and ``N`` Rx channels):

            - [0, :, :] ``Frame[0] → Tx[0] → Rx[0]``
            - [1, :, :] ``Frame[0] → Tx[0] → Rx[1]``
            - ...
            - [N-1, :, :] ``Frame[0] → Tx[0] → Rx[N-1]``
            - [N, :, :] ``Frame[0] → Tx[1] → Rx[0]``
            - ...
            - [M·N-1, :, :] ``Frame[0] → Tx[M-1] → Rx[N-1]``
            - [M·N, :, :] ``Frame[1] → Tx[0] → Rx[0]``
            - ...
            - [K·M·N-1, :, :] ``Frame[K-1] → Tx[M-1] → Rx[N-1]``

        - **noise** (*numpy.ndarray*): Time-domain noise data with the same shape and order as `baseband`.
        - **interference** (*numpy.ndarray*): Time-domain interference data (if applicable), with the same shape and order as `baseband`.
        - **timestamp** (*numpy.ndarray*): Timestamp array, directly derived from ``Radar.timestamp``.
        - **gemm_baseband_used** (*bool*): Only when ``gemm_baseband`` is set: whether the
          matrix-multiply baseband ran.
        - **gemm_baseband_model_error** (*float*): Only when ``gemm_baseband`` is set: a
          bound on its uncorrected phase error, in cycles (0 when it did not run). Above
          5e-3 the error may reach -60 dBc of the peak.

    :rtype: dict

    :raises RuntimeError: When simulation limitations are exceeded or errors occur
    :raises ValueError: When invalid simulation parameters are provided
    """

    #----------------------
    # Parameter Validation
    #----------------------
    device_lower = resolve_device(device)

    level_map = {None: 0, "frame": 0, "pulse": 1, "sample": 2}
    if level not in level_map:
        raise ValueError(
            "\nInvalid Simulation Fidelity Level\n"
            "------------------------------\n"
            "The specified simulation fidelity level is not recognized.\n\n"
            "Available levels:\n"
            "- None or 'frame': One ray tracing simulation per frame\n"
            "    • Assumes linear motion during the frame\n"
            "    • Best performance, suitable for most scenarios\n"
            "- 'pulse': Ray tracing for each pulse\n"
            "    • Assumes linear motion during the pulse\n"
            "    • Increased computation time\n"
            "- 'sample': Ray tracing for each sample\n"
            "    • Highest accuracy for complex motion\n"
            "    • Significantly longer computation time\n\n"
            "Your input: '{}'\n\n"
            "Choose the appropriate level based on:\n"
            "1. Target motion complexity\n"
            "2. Required accuracy\n"
            "3. Available computation time\n"
            .format(level)
        )

    validate_free_tier_limits(radar, targets)

    #----------------------
    # Variable Declarations
    #----------------------
    cdef:
        shared_ptr[Radar[double, float_t]] radar_c = make_shared[Radar[double, float_t]]()
        shared_ptr[Radar[double, float_t]] interf_radar_c = make_shared[Radar[double, float_t]]()
        shared_ptr[TargetsManager[float_t]] targets_manager = make_shared[TargetsManager[float_t]]()
        shared_ptr[PointsManager[float_t]] points_manager = make_shared[PointsManager[float_t]]()
        Vec2[int_t] ray_filter_c
        string log_path_c
        int_t level_id = level_map[level]
        int_t frames_c = np.size(radar.time_prop["frame_start_time"])
        str bb_type = radar.radar_prop["receiver"].bb_prop["bb_type"]
        bint is_complex = (bb_type == "complex")
        float_t noise_level = radar.sample_prop["noise"]
        int_t out_channels
        int_t cpp_samples_per_pulse
        int_t py_samples_per_pulse

    cdef:
        PointSimulator[double, float_t, cpu_policy] point_sim_cpu
        PointSimulator[double, float_t, gpu_policy] point_sim_gpu
        MeshSimulator[double, float_t, cpu_policy] mesh_sim_cpu
        MeshSimulator[double, float_t, gpu_policy] mesh_sim_gpu
        InterferenceSimulator[double, float_t, cpu_policy] interf_sim_cpu
        InterferenceSimulator[double, float_t, gpu_policy] interf_sim_gpu
        NoiseSimulator[double, float_t, cpu_policy] noise_sim_cpu
        NoiseSimulator[double, float_t, gpu_policy] noise_sim_gpu

    #----------------------
    # Setup
    #----------------------
    frame_start_time = radar.time_prop["frame_start_time"]
    log_path_c = str.encode(log_path) if log_path is not None else str.encode("")

    radar_ts = radar.time_prop["origin_timestamp"]
    radar_ts_shape = radar.time_prop["origin_timestamp_shape"]
    timestamp = radar.time_prop["timestamp"]
    ts_shape = radar.time_prop["timestamp_shape"]

    if ray_filter is None:
        ray_filter_c = Vec2[int_t](DEFAULT_MIN_REFLECTIONS, MAX_RAY_REFLECTIONS)
    else:
        ray_filter_c = Vec2[int_t](<int_t>ray_filter[0], <int_t>ray_filter[1])

    #----------------------
    # Build C++ Objects
    #----------------------
    mesh_module = None
    for tgt in targets:
        if "model" in tgt:
            if mesh_module is None:
                mesh_module = import_mesh_module()
            cp_AddTarget(radar, tgt, timestamp, mesh_module, targets_manager.get())
        else:
            cp_AddPoint(
                tgt["location"], tgt.get("speed", (0, 0, 0)),
                tgt["rcs"], tgt.get("phase", 0),
                ts_shape, points_manager.get())

    radar_c = cp_Radar(radar, frame_start_time)

    cpp_samples_per_pulse = radar_c.get()[0].sample_size_
    py_samples_per_pulse = radar.sample_prop["samples_per_pulse"]
    if cpp_samples_per_pulse != py_samples_per_pulse:
        raise ValueError(
            f"\nSamples Per Pulse Mismatch\n"
            f"-------------------------\n"
            f"Inconsistency detected between Python and C++ radar configurations.\n\n"
            f"Python samples_per_pulse: {py_samples_per_pulse}\n"
            f"C++ sample_size_:         {cpp_samples_per_pulse}\n\n"
            f"This typically occurs when:\n"
            f"1. The pulse_length * sampling_frequency calculation differs between implementations\n"
            f"2. Rounding methods (ceil vs int) are inconsistent\n\n"
            f"Please ensure both implementations use the same calculation method."
        )

    #----------------------
    # Allocate Output Buffers
    #----------------------
    cdef double[:,:,::1] bb_real = np.empty(ts_shape, order='C', dtype=np.float64)
    cdef double[:,:,::1] bb_imag = np.empty(ts_shape, order='C', dtype=np.float64)
    cdef double[:,:,::1] bb_real_interf = np.empty(ts_shape, order='C', dtype=np.float64)
    cdef double[:,:,::1] bb_imag_interf = np.empty(ts_shape, order='C', dtype=np.float64)

    out_channels = frames_c * radar_ts_shape[0]
    cdef double[:,:,::1] radar_ts_c = np.ascontiguousarray(radar_ts, dtype=np.float64)
    cdef double[:,:,::1] noise_real_out = np.zeros(
        (out_channels, radar_ts_shape[1], radar_ts_shape[2]), dtype=np.float64, order='C')
    cdef double[:,:,::1] noise_imag_out = np.zeros(
        (out_channels, radar_ts_shape[1], radar_ts_shape[2]), dtype=np.float64, order='C')

    radar_c.get()[0].InitBaseband(&bb_real[0][0][0], &bb_imag[0][0][0])

    #----------------------
    # Run Simulations
    #----------------------
    if device_lower == "cpu":
        err = point_sim_cpu.Run(radar_c, points_manager)
        if err: raise_err(err)

        err = mesh_sim_cpu.Run(radar_c, targets_manager, level_id, <float_t>density,
                               ray_filter_c, back_propagating, log_path_c, dry_run)
        if err: raise_err(err)

        err = noise_sim_cpu.Run(
            radar_c, <double>noise_level, is_complex,
            &radar_ts_c[0][0][0], radar_ts_shape[0], radar_ts_shape[1], radar_ts_shape[2],
            &noise_real_out[0][0][0], &noise_imag_out[0][0][0], 0)
        if err: raise_err(err)
    else:
        err = point_sim_gpu.Run(radar_c, points_manager)
        if err: raise_err(err)

        # Experimental: the matrix-multiply (GEMM) mesh baseband, when the
        # library was built with GPU_GEMM_BASEBAND and cuBLAS loads; otherwise
        # the kernel runs. A cuBLAS installed with pip is made findable first.
        if gemm_baseband:
            from radarsimpy._cublas import prepare_cublas
            prepare_cublas()
        mesh_sim_gpu.SetGemmBaseband(<bool>gemm_baseband)
        err = mesh_sim_gpu.Run(radar_c, targets_manager, level_id, <float_t>density,
                               ray_filter_c, back_propagating, log_path_c, dry_run)
        if err: raise_err(err)
        gemm_used = mesh_sim_gpu.GemmBasebandUsed()
        gemm_model_error = mesh_sim_gpu.GemmBasebandModelError()
        if gemm_used and gemm_model_error > _GEMM_MODEL_ERROR_WARN:
            warnings.warn(
                "gemm_baseband: a fast target passing close to the radar "
                f"(estimated phase error {gemm_model_error:.3g} cycles) may put "
                "the baseband error near or above -60 dBc of the peak. Use "
                "gemm_baseband=False for the exact result.",
                RuntimeWarning,
                stacklevel=2,
            )

        radar_c.get()[0].SyncBaseband()

        err = noise_sim_gpu.Run(
            radar_c, <double>noise_level, is_complex,
            &radar_ts_c[0][0][0], radar_ts_shape[0], radar_ts_shape[1], radar_ts_shape[2],
            &noise_real_out[0][0][0], &noise_imag_out[0][0][0], 0)
        if err: raise_err(err)

    #----------------------
    # Interference (optional)
    #----------------------
    cdef object interference = None
    if interf is not None:
        interf_radar_c = cp_Radar(interf, np.array(interf.time_prop["frame_start_time"], dtype=np.float64))
        radar_c.get()[0].InitBaseband(&bb_real_interf[0][0][0], &bb_imag_interf[0][0][0])

        if device_lower == "cpu":
            err = interf_sim_cpu.Run(radar_c, interf_radar_c)
            if err: raise_err(err)
        else:
            err = interf_sim_gpu.Run(radar_c, interf_radar_c)
            if err: raise_err(err)
            radar_c.get()[0].SyncBaseband()

        interference = (np.asarray(bb_real_interf) if bb_type == "real"
                        else np.asarray(bb_real_interf) + 1j * np.asarray(bb_imag_interf))

    #----------------------
    # Extract and Return Results
    #----------------------
    baseband = (np.asarray(bb_real) if bb_type == "real"
                else np.asarray(bb_real) + 1j * np.asarray(bb_imag))
    noise_mat = (np.asarray(noise_real_out) if not is_complex
                 else np.asarray(noise_real_out) + 1j * np.asarray(noise_imag_out))

    result = {
        "baseband": baseband,
        "noise": noise_mat,
        "timestamp": timestamp,
        "interference": interference
    }
    if gemm_baseband:
        result["gemm_baseband_used"] = device_lower != "cpu" and gemm_used
        result["gemm_baseband_model_error"] = (
            gemm_model_error if device_lower != "cpu" else 0.0
        )
    return result
