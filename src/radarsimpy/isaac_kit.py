"""
Script for simulating radar inside NVIDIA Isaac Sim / OpenUSD scenes

This script turns prims of a USD stage into RadarSimPy targets and a radar
pose, so RadarSimPy can produce raw baseband for scenes that are driven by
Isaac Sim's physics. Two ways of running are provided:

- **Online** (:class:`IsaacRadarSensor`): a physics-step callback captures the
  scene whenever a radar frame is due and calls :func:`radarsimpy.sim_radar`
  for that frame. Motion inside a frame is extrapolated linearly from the
  velocities captured at the frame start.
- **Offline** (:class:`TrajectoryRecorder`): poses are recorded every physics
  step, then interpolated at ``radar.time_prop["timestamp"]`` and simulated in
  a single :func:`radarsimpy.sim_radar` call with time-varying motion.

Geometry is read once per prim, when it is registered, so only the poses are
updated while the scene runs. Rigid motion only: deforming meshes and scale
that changes over time are not modelled.

``pxr`` and ``isaacsim`` are imported only by the functions that need them, so
importing :mod:`radarsimpy` does not require either. Outside Isaac Sim, the
USD reading functions work with the ``usd-core`` package. Do not install
``usd-core`` into an Isaac Sim environment: Isaac Sim ships its own ``pxr``.

Conventions
-----------

- RadarSimPy's world frame is Z-up and in meters. Y-up stages and stages whose
  ``metersPerUnit`` is not 1 are converted automatically.
- The radar looks along the +X axis of its mount prim (after the optional
  mount offset), with +Z up, which is RadarSimPy's radar frame.
- ``rotation_rate`` is written as the world angular velocity in the order
  ``[w_z, w_y, w_x]`` (deg/s), the same reading :mod:`radarsimpy.animation_kit`
  uses. It is exact for rotation about one axis, such as a vehicle turning on
  flat ground.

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

# pylint: disable=too-many-lines, import-outside-toplevel

import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from .animation_kit import (
    _Q_IDENTITY,
    _Q_YUP_TO_ZUP,
    _merge_geometry,
    _quat_conjugate,
    _quat_from_matrix,
    _quat_multiply,
    _quat_normalize,
    _quat_rotate,
    _quat_to_rsx_euler,
    _rsx_euler_to_quat,
    _split_axes,
)

__all__ = [
    "import_usd_module",
    "prim_to_model",
    "UsdPoseSource",
    "IsaacPoseSource",
    "IsaacScene",
    "IsaacRadarSensor",
    "TrajectoryRecorder",
]

#: Body state: ``(location[3], quaternion[4] xyzw, velocity[3], omega[3])``.
BodyState = Tuple[NDArray, NDArray, NDArray, NDArray]


# =============================================================================
# Module discovery
# =============================================================================


def import_usd_module() -> Any:
    """
    Import the OpenUSD Python bindings (``pxr``)

    Inside Isaac Sim, ``pxr`` is available once a ``SimulationApp`` has been
    created. Outside it, install ``usd-core``.

    :return: The ``pxr`` package
    :raises ImportError: If ``pxr`` is not available
    """
    try:
        import pxr  # pylint: disable=import-error
        from pxr import Gf, Usd, UsdGeom  # noqa: F401  pylint: disable=import-error,unused-import
    except ImportError as err:
        raise ImportError(
            "\nOpenUSD Module Required\n"
            "-----------------------\n"
            "Reading USD stages requires the 'pxr' package.\n\n"
            "Inside Isaac Sim it is available after SimulationApp starts.\n"
            "Outside Isaac Sim, install it with:\n"
            "    • pip install usd-core\n"
        ) from err
    return pxr


# =============================================================================
# Pure math helpers
# =============================================================================


def _polar_decompose(linear: NDArray) -> Tuple[NDArray, NDArray]:
    """
    Split a 3x3 linear map into a rotation and the remaining stretch

    ``linear = rotation @ stretch``. Any scale, non-uniform scale or shear ends
    up in ``stretch``, which is baked into the mesh points. A reflection is kept
    in ``stretch`` so that ``rotation`` is always a proper rotation.

    :param numpy.ndarray linear: Linear part of a column-vector transform, ``[3, 3]``

    :return: ``(rotation[3, 3], stretch[3, 3])``
    :rtype: tuple
    """
    u_mat, _, vt_mat = np.linalg.svd(linear)
    rotation = u_mat @ vt_mat
    if np.linalg.det(rotation) < 0.0:
        u_mat = u_mat.copy()
        u_mat[:, -1] *= -1.0
        rotation = u_mat @ vt_mat
    stretch = rotation.T @ linear
    return rotation, stretch


def _matrix_to_quat(rotation: NDArray) -> NDArray:
    """
    Convert a rotation matrix to an ``(x, y, z, w)`` quaternion

    :param numpy.ndarray rotation: Proper rotation matrix, ``[3, 3]``

    :return: Unit quaternion, ``[4]``
    :rtype: numpy.ndarray
    """
    return _quat_from_matrix(np.asarray(rotation, dtype=np.float64))


def _quat_slerp(quat_a: NDArray, quat_b: NDArray, frac: NDArray) -> NDArray:
    """
    Spherical linear interpolation between quaternion pairs

    :param numpy.ndarray quat_a: Start quaternions, ``[k, 4]``
    :param numpy.ndarray quat_b: End quaternions, ``[k, 4]``
    :param numpy.ndarray frac: Interpolation fractions in ``[0, 1]``, ``[k]``

    :return: Interpolated unit quaternions, ``[k, 4]``
    :rtype: numpy.ndarray
    """
    quat_a = np.asarray(quat_a, dtype=np.float64)
    quat_b = np.asarray(quat_b, dtype=np.float64)
    frac = np.asarray(frac, dtype=np.float64)[:, None]

    dot = np.sum(quat_a * quat_b, axis=-1, keepdims=True)
    quat_b = np.where(dot < 0.0, -quat_b, quat_b)
    dot = np.abs(dot)

    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)
    near = sin_theta < 1e-8
    safe = np.where(near, 1.0, sin_theta)
    weight_a = np.where(near, 1.0 - frac, np.sin((1.0 - frac) * theta) / safe)
    weight_b = np.where(near, frac, np.sin(frac * theta) / safe)
    return _quat_normalize(weight_a * quat_a + weight_b * quat_b)


def _quat_to_rotvec(quat: NDArray) -> NDArray:
    """
    Rotation vector (axis times angle, radians) of unit quaternions

    :param numpy.ndarray quat: Unit quaternion(s), ``[..., 4]``

    :return: Rotation vector(s), ``[..., 3]``
    :rtype: numpy.ndarray
    """
    quat = np.asarray(quat, dtype=np.float64)
    quat = np.where(quat[..., 3:4] < 0.0, -quat, quat)
    vec = quat[..., :3]
    sin_half = np.linalg.norm(vec, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(sin_half, quat[..., 3:4])
    scale = np.where(sin_half > 1e-12, angle / np.where(sin_half > 1e-12, sin_half, 1.0), 2.0)
    return vec * scale


def _finite_difference(previous: BodyState, current_t: NDArray, current_q: NDArray, dt: float) -> Tuple[NDArray, NDArray]:
    """
    World linear and angular velocity from two poses

    :param tuple previous: Earlier body state
    :param numpy.ndarray current_t: Current location, ``[3]``
    :param numpy.ndarray current_q: Current quaternion, ``[4]``
    :param float dt: Time between the two poses (s)

    :return: ``(velocity[3], omega[3])`` in the world frame
    :rtype: tuple
    """
    prev_t, prev_q = previous[0], previous[1]
    velocity = (current_t - prev_t) / dt
    delta = _quat_multiply(current_q, _quat_conjugate(prev_q))
    omega = _quat_to_rotvec(delta) / dt
    return velocity, omega


def _state_to_rsx(state: BodyState) -> Dict[str, Tuple[float, float, float]]:
    """
    Convert a body state to RadarSimPy motion keys

    :param tuple state: ``(location, quaternion, velocity, omega)``

    :return: ``location`` (m), ``speed`` (m/s), ``rotation`` (deg, yaw/pitch/roll)
        and ``rotation_rate`` (deg/s, ``[w_z, w_y, w_x]``)
    :rtype: dict
    """
    location, quat, velocity, omega = state
    euler = np.degrees(_quat_to_rsx_euler(np.asarray(quat, dtype=np.float64)))
    rates = np.degrees(np.array([omega[2], omega[1], omega[0]], dtype=np.float64))
    return {
        "location": tuple(float(v) for v in location),
        "speed": tuple(float(v) for v in velocity),
        "rotation": tuple(float(v) for v in euler),
        "rotation_rate": tuple(float(v) for v in rates),
    }


def _compose_mount(
    body: BodyState, offset_location: NDArray, offset_quat: NDArray
) -> BodyState:
    """
    State of a frame rigidly attached to a body at a local offset

    :param tuple body: State of the mount body
    :param numpy.ndarray offset_location: Offset in the body frame (m), ``[3]``
    :param numpy.ndarray offset_quat: Offset rotation, ``[4]``

    :return: State of the attached frame
    :rtype: tuple
    """
    location, quat, velocity, omega = body
    arm = _quat_rotate(quat, offset_location)
    return (
        location + arm,
        _quat_multiply(quat, offset_quat),
        velocity + np.cross(omega, arm),
        np.asarray(omega, dtype=np.float64),
    )


def _box_mesh(size: float) -> Tuple[NDArray, NDArray]:
    """
    Triangulated axis-aligned cube centred on the origin

    :param float size: Edge length

    :return: ``(points[8, 3], cells[12, 3])`` with outward-facing triangles
    :rtype: tuple
    """
    half = size / 2.0
    points = np.array(
        [
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ]
    )
    cells = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [3, 7, 6], [3, 6, 2],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int32,
    )
    return points, cells


def _sphere_mesh(radius: float, n_lat: int = 16, n_lon: int = 32) -> Tuple[NDArray, NDArray]:
    """
    Triangulated UV sphere centred on the origin

    :param float radius: Sphere radius
    :param int n_lat: Latitude bands
    :param int n_lon: Longitude segments

    :return: ``(points, cells)`` with outward-facing triangles
    :rtype: tuple
    """
    points = [[0.0, 0.0, radius]]
    for i in range(1, n_lat):
        theta = np.pi * i / n_lat
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            points.append(
                [
                    radius * np.sin(theta) * np.cos(phi),
                    radius * np.sin(theta) * np.sin(phi),
                    radius * np.cos(theta),
                ]
            )
    points.append([0.0, 0.0, -radius])
    bottom = len(points) - 1

    def ring(i: int, j: int) -> int:
        return 1 + (i - 1) * n_lon + (j % n_lon)

    cells = []
    for j in range(n_lon):
        cells.append([0, ring(1, j), ring(1, j + 1)])
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            a, b = ring(i, j), ring(i, j + 1)
            c, d = ring(i + 1, j), ring(i + 1, j + 1)
            cells.append([a, c, d])
            cells.append([a, d, b])
    for j in range(n_lon):
        cells.append([bottom, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)])
    return np.asarray(points, dtype=np.float64), np.asarray(cells, dtype=np.int32)


def _triangulate(counts: NDArray, indices: NDArray) -> NDArray:
    """
    Fan-triangulate USD polygon faces

    :param numpy.ndarray counts: ``faceVertexCounts``
    :param numpy.ndarray indices: ``faceVertexIndices``

    :return: Triangle indices, ``[m, 3]``
    :rtype: numpy.ndarray
    """
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    if counts.size and np.all(counts == 3):
        return indices.reshape(-1, 3).astype(np.int32)

    cells = []
    start = 0
    for count in counts:
        if count >= 3:
            face = indices[start : start + count]
            for k in range(1, count - 1):
                cells.append((face[0], face[k], face[k + 1]))
        start += count
    if not cells:
        return np.zeros((0, 3), dtype=np.int32)
    return np.asarray(cells, dtype=np.int32)


# =============================================================================
# USD reading
# =============================================================================


def _get_stage(stage: Any = None) -> Any:
    """
    Return the given stage, or Isaac Sim's current stage

    :param stage: A ``Usd.Stage`` or ``None``

    :return: A ``Usd.Stage``
    :raises ValueError: If no stage is given and none is open in Isaac Sim
    """
    if stage is not None:
        return stage
    try:
        import omni.usd  # pylint: disable=import-error

        stage = omni.usd.get_context().get_stage()
    except ImportError:
        stage = None
    if stage is None:
        raise ValueError(
            "No USD stage given. Pass 'stage=' explicitly when running outside Isaac Sim."
        )
    return stage


def _get_prim(stage: Any, prim: Any) -> Any:
    """
    Resolve a prim path or prim to a valid ``Usd.Prim``

    :param stage: ``Usd.Stage``
    :param prim: Prim path string or ``Usd.Prim``

    :return: ``Usd.Prim``
    :raises ValueError: If the prim does not exist
    """
    if isinstance(prim, str):
        resolved = stage.GetPrimAtPath(prim)
    else:
        resolved = prim
    if not resolved or not resolved.IsValid():
        raise ValueError(f"Prim '{prim}' does not exist on the stage.")
    return resolved


def _stage_frame(stage: Any) -> Tuple[float, NDArray]:
    """
    Meters per stage unit and the quaternion carrying the stage frame to Z-up

    :param stage: ``Usd.Stage``

    :return: ``(meters_per_unit, quaternion[4])``
    :rtype: tuple
    """
    from pxr import UsdGeom  # pylint: disable=import-error

    meters = float(UsdGeom.GetStageMetersPerUnit(stage))
    up_axis = UsdGeom.GetStageUpAxis(stage)
    quat = _Q_YUP_TO_ZUP if up_axis == UsdGeom.Tokens.y else _Q_IDENTITY
    return meters, np.array(quat, dtype=np.float64)


def _usd_world_matrix(prim: Any, time_code: Any = None) -> NDArray:
    """
    Column-vector 4x4 local-to-world matrix of a prim

    USD stores row-vector matrices, so the result is transposed.

    :param prim: ``Usd.Prim``
    :param time_code: ``Usd.TimeCode``; default time when ``None``

    :return: ``[4, 4]`` matrix
    :rtype: numpy.ndarray
    """
    from pxr import Usd, UsdGeom  # pylint: disable=import-error

    if time_code is None:
        time_code = Usd.TimeCode.Default()
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time_code)
    return np.array(matrix, dtype=np.float64).reshape(4, 4).T


def _gprim_geometry(prim: Any, time_code: Any) -> Optional[Tuple[NDArray, NDArray]]:
    """
    Triangle geometry of one geometric prim in its own local frame

    Supports ``Mesh``, ``Cube`` and ``Sphere``. Other prim types return ``None``.

    :param prim: ``Usd.Prim``
    :param time_code: ``Usd.TimeCode``

    :return: ``(points, cells)`` or ``None``
    """
    from pxr import UsdGeom  # pylint: disable=import-error

    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get(time_code)
        counts = mesh.GetFaceVertexCountsAttr().Get(time_code)
        indices = mesh.GetFaceVertexIndicesAttr().Get(time_code)
        if points is None or counts is None or indices is None or len(points) == 0:
            return None
        cells = _triangulate(np.asarray(counts), np.asarray(indices))
        if UsdGeom.Mesh(prim).GetOrientationAttr().Get(time_code) == UsdGeom.Tokens.leftHanded:
            cells = cells[:, ::-1]
        return np.asarray(points, dtype=np.float64), cells
    if prim.IsA(UsdGeom.Cube):
        size = UsdGeom.Cube(prim).GetSizeAttr().Get(time_code)
        return _box_mesh(float(size if size is not None else 2.0))
    if prim.IsA(UsdGeom.Sphere):
        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get(time_code)
        return _sphere_mesh(float(radius if radius is not None else 1.0))
    if prim.IsA(UsdGeom.Gprim):
        warnings.warn(
            f"Prim '{prim.GetPath()}' of type '{prim.GetTypeName()}' is not "
            "supported and is skipped. Convert it to a Mesh to include it.",
            UserWarning,
            stacklevel=3,
        )
    return None


def _is_renderable(prim: Any, time_code: Any) -> bool:
    """
    Whether a prim is visible and has a default or render purpose

    :param prim: ``Usd.Prim``
    :param time_code: ``Usd.TimeCode``

    :rtype: bool
    """
    from pxr import UsdGeom  # pylint: disable=import-error

    imageable = UsdGeom.Imageable(prim)
    if not imageable:
        return True
    if imageable.ComputeVisibility(time_code) == UsdGeom.Tokens.invisible:
        return False
    purpose = imageable.ComputePurpose()
    return purpose not in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy)


def prim_to_model(
    prim: Any,
    stage: Any = None,
    include_children: bool = True,
    time_code: Any = None,
) -> Dict[str, Any]:
    """
    Read the triangle geometry of a prim and its descendants

    The returned points are in RadarSimPy's frame (Z-up, meters) but relative
    to the prim's own pose: the prim's world rotation and translation are left
    out, while its world scale, any shear, the stage's ``metersPerUnit`` and a
    Y-up to Z-up conversion are baked in. Pair it with the pose that
    :class:`UsdPoseSource` or :class:`IsaacPoseSource` reports for the same prim.

    :param prim: Prim path or ``Usd.Prim``
    :param stage: ``Usd.Stage``. Default: Isaac Sim's current stage.
    :param bool include_children: Merge the geometry of all renderable
        descendants. Default: ``True``.
    :param time_code: ``Usd.TimeCode`` to read at. Default: the default time.

    :return: ``{"points": [n, 3], "cells": [m, 3]}`` ready to use as a target
        ``model``
    :rtype: dict
    :raises ValueError: If the prim has no supported geometry
    """
    import_usd_module()
    from pxr import Usd  # pylint: disable=import-error

    stage = _get_stage(stage)
    root = _get_prim(stage, prim)
    if time_code is None:
        time_code = Usd.TimeCode.Default()

    meters, frame_q = _stage_frame(stage)
    root_world = _usd_world_matrix(root, time_code)
    _, root_stretch = _polar_decompose(root_world[:3, :3])
    root_inv = np.linalg.inv(root_world)

    if include_children:
        prims = [p for p in Usd.PrimRange(root) if _is_renderable(p, time_code)]
    else:
        prims = [root]

    chunks = []
    for child in prims:
        geometry = _gprim_geometry(child, time_code)
        if geometry is None:
            continue
        points, cells = geometry
        if len(cells) == 0:
            continue
        to_root = root_inv @ _usd_world_matrix(child, time_code)
        local = points @ to_root[:3, :3].T + to_root[:3, 3]
        # Geometry in the root frame, then the root's stretch, units and up axis.
        baked = _quat_rotate(frame_q, (local @ root_stretch.T) * meters)
        if np.linalg.det(to_root[:3, :3] @ root_stretch) < 0.0:
            cells = cells[:, ::-1]
        chunks.append((baked, np.asarray(cells, dtype=np.int32)))

    if not chunks:
        raise ValueError(
            f"Prim '{root.GetPath()}' has no supported geometry "
            "(Mesh, Cube or Sphere) below it."
        )

    points, cells = _merge_geometry(chunks)
    return {
        "points": np.ascontiguousarray(points, dtype=np.float64),
        "cells": np.ascontiguousarray(cells, dtype=np.int32),
    }


# =============================================================================
# Pose sources
# =============================================================================


class UsdPoseSource:
    """
    Read prim poses from the USD stage

    Works anywhere ``pxr`` is available, including outside Isaac Sim. While Isaac
    Sim's physics is running, the USD stage may not be updated with the physics
    results; use :class:`IsaacPoseSource` there.

    Velocities are not available from USD, so this source returns ``None`` and
    the scene finite-differences poses between captures instead.

    :param stage: ``Usd.Stage``. Default: Isaac Sim's current stage.
    :param time_code: Callable mapping simulation time (s) to a ``Usd.TimeCode``,
        for stages with authored animation. Default: always the default time.
    """

    def __init__(self, stage: Any = None, time_code: Optional[Callable[[float], Any]] = None):
        import_usd_module()
        self.stage = _get_stage(stage)
        self._time_code = time_code

    def get_states(
        self, paths: Sequence[str], sim_time: float
    ) -> Tuple[NDArray, NDArray, Optional[NDArray], Optional[NDArray]]:
        """
        Poses of the given prims in the stage frame

        :param paths: Prim paths
        :param float sim_time: Simulation time (s)

        :return: ``(locations[n, 3], quaternions[n, 4] xyzw, None, None)``
        :rtype: tuple
        """
        time_code = self._time_code(sim_time) if self._time_code else None
        locations = np.zeros((len(paths), 3))
        quats = np.zeros((len(paths), 4))
        for idx, path in enumerate(paths):
            world = _usd_world_matrix(_get_prim(self.stage, path), time_code)
            rotation, _ = _polar_decompose(world[:3, :3])
            locations[idx] = world[:3, 3]
            quats[idx] = _matrix_to_quat(rotation)
        return locations, quats, None, None


class IsaacPoseSource:
    """
    Read prim poses and velocities from Isaac Sim's simulation state

    Poses come from ``isaacsim.core.experimental.prims.XformPrim``. Prims with a
    rigid body get their velocities from ``RigidPrim``; others are
    finite-differenced by the scene. Only usable inside a running Isaac Sim.

    :param stage: ``Usd.Stage``. Default: Isaac Sim's current stage.
    """

    def __init__(self, stage: Any = None):
        import_usd_module()
        self.stage = _get_stage(stage)
        self._views: Dict[Tuple[str, ...], Tuple[Any, Any, List[int]]] = {}

    def prepare(self, paths: Sequence[str]) -> None:
        """
        Create the Isaac prim views for ``paths`` now

        Call this before the simulation starts playing: in Isaac Sim 6.2,
        creating a ``RigidPrim`` view while the simulation runs resets the
        bodies' velocities to zero.

        :param paths: Prim paths, in the order :meth:`get_states` will use
        """
        self._get_views(paths)

    def _get_views(self, paths: Sequence[str]) -> Tuple[Any, Any, List[int]]:
        """
        Create (once) the Isaac prim views for a list of paths

        :param paths: Prim paths

        :return: ``(xform_view, rigid_view or None, indices of rigid prims)``
        """
        key = tuple(paths)
        if key in self._views:
            return self._views[key]

        from pxr import UsdPhysics  # pylint: disable=import-error
        from isaacsim.core.experimental.prims import (  # pylint: disable=import-error
            RigidPrim,
            XformPrim,
        )

        xform_view = XformPrim(list(paths))
        rigid_index = [
            idx
            for idx, path in enumerate(paths)
            if _get_prim(self.stage, path).HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        rigid_view = RigidPrim([paths[idx] for idx in rigid_index]) if rigid_index else None
        self._views[key] = (xform_view, rigid_view, rigid_index)
        return self._views[key]

    def get_states(
        self, paths: Sequence[str], sim_time: float
    ) -> Tuple[NDArray, NDArray, Optional[NDArray], Optional[NDArray]]:
        """
        Poses and velocities of the given prims in the stage frame

        :param paths: Prim paths
        :param float sim_time: Simulation time (s), unused

        :return: ``(locations[n, 3], quaternions[n, 4] xyzw, velocities[n, 3] or
            None, omegas[n, 3] or None)``. Rows of prims without a rigid body
            are ``NaN`` in the velocity arrays.
        :rtype: tuple
        """
        del sim_time
        xform_view, rigid_view, rigid_index = self._get_views(paths)
        positions, orientations = xform_view.get_world_poses()
        locations = _to_numpy(positions).reshape(-1, 3)
        quat_wxyz = _to_numpy(orientations).reshape(-1, 4)
        quats = _quat_normalize(quat_wxyz[:, [1, 2, 3, 0]])

        if rigid_view is None:
            return locations, quats, None, None

        linear, angular = rigid_view.get_velocities()
        velocities = np.full((len(paths), 3), np.nan)
        omegas = np.full((len(paths), 3), np.nan)
        velocities[rigid_index] = _to_numpy(linear).reshape(-1, 3)
        omegas[rigid_index] = _to_numpy(angular).reshape(-1, 3)
        return locations, quats, velocities, omegas


def _to_numpy(array: Any) -> NDArray:
    """
    Convert a warp / torch / numpy array to a float64 numpy array

    :param array: Array-like

    :rtype: numpy.ndarray
    """
    if hasattr(array, "numpy"):
        array = array.numpy()
    elif hasattr(array, "cpu"):
        array = array.cpu().numpy()
    return np.asarray(array, dtype=np.float64)


# =============================================================================
# Scene
# =============================================================================


class IsaacScene:
    """
    A set of USD prims treated as RadarSimPy targets, plus a radar mount

    Geometry is read once, when a target is added. :meth:`capture` then reads
    only the poses and velocities, converted to RadarSimPy's Z-up, meters frame.

    >>> scene = IsaacScene()
    >>> scene.add_target("/World/car", permittivity="PEC")
    >>> scene.set_radar_mount("/World/ego/radar")
    >>> snapshot = scene.capture(sim_time)
    >>> targets = scene.targets_from_snapshot(snapshot)

    :param stage: ``Usd.Stage``. Default: Isaac Sim's current stage.
    :param pose_source: Object with a ``get_states(paths, sim_time)`` method.
        Default: :class:`IsaacPoseSource` when running inside Isaac Sim,
        otherwise :class:`UsdPoseSource`.
    """

    def __init__(self, stage: Any = None, pose_source: Any = None):
        import_usd_module()
        self.stage = _get_stage(stage)
        self._meters, self._frame_q = _stage_frame(self.stage)
        if pose_source is None:
            pose_source = _default_pose_source(self.stage)
        self.pose_source = pose_source

        self.targets: List[Dict[str, Any]] = []
        self.radar_mount: Optional[Dict[str, Any]] = None
        self._previous: Dict[str, BodyState] = {}
        self._previous_time: Optional[float] = None

    def add_target(
        self,
        prim: Any,
        include_children: bool = True,
        **target_kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Register a prim (and its descendants) as one rigid target

        :param prim: Prim path or ``Usd.Prim``
        :param bool include_children: Merge the geometry of descendants
        :param target_kwargs: Extra target keys, such as ``permittivity``,
            ``permeability``, ``skip_diffusion``, ``density`` and ``environment``

        :return: The registered entry, ``{"path", "model", "kwargs"}``
        :rtype: dict
        """
        path = str(_get_prim(self.stage, prim).GetPath())
        entry = {
            "path": path,
            "model": prim_to_model(path, self.stage, include_children=include_children),
            "kwargs": dict(target_kwargs),
        }
        self.targets.append(entry)
        return entry

    def set_radar_mount(
        self,
        prim: Any,
        offset_location: Sequence[float] = (0.0, 0.0, 0.0),
        offset_rotation: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        """
        Attach the radar to a prim

        The radar looks along the mount's +X axis. The offset is applied in the
        mount's frame after converting to RadarSimPy's Z-up, meters frame.

        :param prim: Prim path or ``Usd.Prim`` the radar is attached to
        :param offset_location: Position in the mount frame (m)
        :param offset_rotation: Rotation in the mount frame (deg, yaw/pitch/roll)
        """
        path = str(_get_prim(self.stage, prim).GetPath())
        self.radar_mount = {
            "path": path,
            "offset_location": np.asarray(offset_location, dtype=np.float64).reshape(3),
            "offset_quat": _rsx_euler_to_quat(np.radians(np.asarray(offset_rotation, dtype=np.float64))),
        }

    def _paths(self) -> List[str]:
        """Unique prim paths read on each capture: targets, then the radar mount"""
        paths = [entry["path"] for entry in self.targets]
        if self.radar_mount is not None:
            paths = paths + [self.radar_mount["path"]]
        return list(dict.fromkeys(paths))

    def prepare(self) -> None:
        """
        Set up the pose source for the registered prims

        Call this after adding all targets and the radar mount, and before the
        simulation starts playing. :meth:`IsaacRadarSensor.attach` and
        :meth:`TrajectoryRecorder.attach` call it for you. Inside Isaac Sim 6.2
        this matters: creating a ``RigidPrim`` view while the simulation runs
        resets the bodies' velocities to zero.
        """
        if hasattr(self.pose_source, "prepare") and self._paths():
            self.pose_source.prepare(self._paths())

    def _to_rsx_frame(
        self, location: NDArray, quat: NDArray, velocity: NDArray, omega: NDArray
    ) -> BodyState:
        """
        Convert a stage-frame state to RadarSimPy's Z-up, meters frame

        :return: The same state in RadarSimPy's frame
        :rtype: tuple
        """
        frame_q = self._frame_q
        return (
            _quat_rotate(frame_q, location * self._meters),
            _quat_multiply(_quat_multiply(frame_q, quat), _quat_conjugate(frame_q)),
            _quat_rotate(frame_q, velocity * self._meters),
            _quat_rotate(frame_q, omega),
        )

    def capture(self, sim_time: float) -> Dict[str, Any]:
        """
        Read the radar and target states at the current simulation time

        Velocities come from the pose source when it provides them, otherwise
        from the difference to the previous capture (zero on the first one).

        :param float sim_time: Simulation time (s)

        :return: ``{"time", "radar": state or None, "targets": [state, ...],
            "paths": [...]}``. Each state is ``(location, quaternion xyzw,
            velocity, omega)`` in RadarSimPy's frame.
        :rtype: dict
        """
        unique = self._paths()

        if unique:
            locations, quats, velocities, omegas = self.pose_source.get_states(unique, sim_time)
        else:
            locations = quats = np.zeros((0, 3))
            velocities = omegas = None

        dt = None
        if self._previous_time is not None and sim_time > self._previous_time:
            dt = sim_time - self._previous_time

        states: Dict[str, BodyState] = {}
        for idx, path in enumerate(unique):
            location = np.asarray(locations[idx], dtype=np.float64)
            quat = _quat_normalize(np.asarray(quats[idx], dtype=np.float64))
            velocity = None if velocities is None else np.asarray(velocities[idx], dtype=np.float64)
            omega = None if omegas is None else np.asarray(omegas[idx], dtype=np.float64)

            state = self._to_rsx_frame(
                location,
                quat,
                np.zeros(3) if velocity is None or np.any(np.isnan(velocity)) else velocity,
                np.zeros(3) if omega is None or np.any(np.isnan(omega)) else omega,
            )
            needs_fd = velocity is None or np.any(np.isnan(velocity))
            if needs_fd and dt is not None and path in self._previous:
                fd_velocity, fd_omega = _finite_difference(
                    self._previous[path], state[0], state[1], dt
                )
                state = (state[0], state[1], fd_velocity, fd_omega)
            states[path] = state

        self._previous = states
        self._previous_time = float(sim_time)

        radar_state = None
        if self.radar_mount is not None:
            radar_state = _compose_mount(
                states[self.radar_mount["path"]],
                self.radar_mount["offset_location"],
                self.radar_mount["offset_quat"],
            )

        return {
            "time": float(sim_time),
            "radar": radar_state,
            "targets": [states[entry["path"]] for entry in self.targets],
            "paths": [entry["path"] for entry in self.targets],
        }

    def targets_from_snapshot(self, snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        RadarSimPy target dictionaries for a captured snapshot

        Motion is constant over the radar frame: each target moves with the
        velocity and angular velocity captured at the frame start. The pose is
        the one at the snapshot time, so simulate it with ``frame_time=0``
        (RadarSimPy extrapolates constant motion from t = 0).

        :param dict snapshot: Result of :meth:`capture`

        :return: Target dictionaries for :func:`radarsimpy.sim_radar`
        :rtype: list
        """
        targets = []
        for entry, state in zip(self.targets, snapshot["targets"]):
            target = {"model": entry["model"], "unit": "m", "origin": (0.0, 0.0, 0.0)}
            target.update(_state_to_rsx(state))
            target.update(entry["kwargs"])
            targets.append(target)
        return targets

    def radar_motion(self, snapshot: Dict[str, Any]) -> Dict[str, Tuple[float, float, float]]:
        """
        Radar ``location``, ``speed``, ``rotation`` and ``rotation_rate`` for a snapshot

        :param dict snapshot: Result of :meth:`capture`

        :return: Keyword arguments for :class:`radarsimpy.Radar`
        :rtype: dict
        :raises ValueError: If no radar mount is set
        """
        if snapshot["radar"] is None:
            raise ValueError("Call set_radar_mount() before simulating the radar.")
        return _state_to_rsx(snapshot["radar"])


def _default_pose_source(stage: Any) -> Any:
    """
    :class:`IsaacPoseSource` inside a running Isaac Sim, :class:`UsdPoseSource` otherwise
    """
    try:
        import isaacsim.core.experimental.prims  # noqa: F401  pylint: disable=import-error,unused-import
    except ImportError:
        return UsdPoseSource(stage)
    return IsaacPoseSource(stage)


# =============================================================================
# Online simulation
# =============================================================================


class IsaacRadarSensor:
    """
    Run :func:`radarsimpy.sim_radar` once per radar frame while Isaac Sim runs

    Call :meth:`attach` to hook into Isaac Sim's physics steps, or call
    :meth:`update` yourself with the current simulation time. Each time a frame
    is due, the scene is captured and simulated, and the result is passed to
    ``on_frame`` and appended to :attr:`frames`.

    >>> sensor = IsaacRadarSensor(tx, rx, scene, frame_period=0.1)
    >>> sensor.attach()
    >>> for _ in range(200):
    ...     simulation_app.update()
    >>> sensor.close()

    :param transmitter: :class:`radarsimpy.Transmitter`
    :param receiver: :class:`radarsimpy.Receiver`
    :param IsaacScene scene: The scene to simulate
    :param float frame_period: Time between radar frames (s)
    :param float start_time: Simulation time of the first frame (s). Default: ``0``.
    :param str device: ``"auto"``, ``"gpu"`` or ``"cpu"``, passed to ``sim_radar``
    :param on_frame: Callable receiving each frame result
    :param bool keep_frames: Store results in :attr:`frames`. Default: ``True``.
    :param sim_kwargs: Extra keyword arguments for ``sim_radar``, such as
        ``density`` or ``level``
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        transmitter: Any,
        receiver: Any,
        scene: IsaacScene,
        frame_period: float,
        start_time: float = 0.0,
        device: str = "auto",
        on_frame: Optional[Callable[[Dict[str, Any]], None]] = None,
        keep_frames: bool = True,
        simulator: Optional[Callable[..., Dict[str, Any]]] = None,
        **sim_kwargs: Any,
    ):
        if frame_period <= 0.0:
            raise ValueError("frame_period must be positive.")
        self.transmitter = transmitter
        self.receiver = receiver
        self.scene = scene
        self.frame_period = float(frame_period)
        self.next_frame_time = float(start_time)
        self.device = device
        self.on_frame = on_frame
        self.keep_frames = keep_frames
        self.sim_kwargs = sim_kwargs
        self._simulator = simulator

        self.frames: List[Dict[str, Any]] = []
        self.stats: List[Dict[str, float]] = []
        self.sim_time = 0.0
        self._callback_id: Optional[int] = None

    def attach(self) -> None:
        """
        Register a physics post-step callback with Isaac Sim

        Call it before the simulation starts playing (see
        :meth:`IsaacScene.prepare`). Simulation time is accumulated from the
        physics step sizes.
        """
        from isaacsim.core.simulation_manager import (  # pylint: disable=import-error
            SimulationEvent,
            SimulationManager,
        )

        self.scene.prepare()

        def _on_step(dt: float, *_: Any) -> None:
            self.sim_time += float(dt)
            self.update(self.sim_time)

        self._callback_id = SimulationManager.register_callback(
            _on_step, event=SimulationEvent.PHYSICS_POST_STEP
        )

    def close(self) -> None:
        """Remove the physics callback registered by :meth:`attach`"""
        if self._callback_id is None:
            return
        from isaacsim.core.simulation_manager import (  # pylint: disable=import-error
            SimulationManager,
        )

        SimulationManager.deregister_callback(self._callback_id)
        self._callback_id = None

    def update(self, sim_time: float) -> Optional[Dict[str, Any]]:
        """
        Simulate a frame if one is due at ``sim_time``

        At most one frame is simulated per call. If the physics step is longer
        than the frame period, frames are skipped and a warning is issued.

        :param float sim_time: Current simulation time (s)

        :return: The frame result, or ``None`` when no frame was due
        :rtype: dict or None
        """
        if sim_time + 1e-12 < self.next_frame_time:
            return None

        skipped = int(np.floor((sim_time - self.next_frame_time) / self.frame_period + 1e-9))
        if skipped > 0:
            warnings.warn(
                f"Physics step is longer than the radar frame period; skipped {skipped} frame(s).",
                RuntimeWarning,
                stacklevel=2,
            )
        self.next_frame_time += (skipped + 1) * self.frame_period
        return self.simulate_frame(sim_time)

    def simulate_frame(self, sim_time: float) -> Dict[str, Any]:
        """
        Capture the scene and simulate one radar frame starting at ``sim_time``

        :param float sim_time: Frame start time (s)

        The radar and targets passed to ``sim_radar`` use a local clock that
        starts at 0 at the frame start; ``timestamp`` in the result is absolute.

        :return: ``{"time", "baseband", "noise", "timestamp", "snapshot",
            "targets", "radar"}``
        :rtype: dict
        """
        from .radar import Radar

        start = time.perf_counter()
        snapshot = self.scene.capture(sim_time)
        targets = self.scene.targets_from_snapshot(snapshot)
        # RadarSimPy extrapolates constant motion as ``location + speed * t``
        # from t = 0, so each frame runs on its own clock starting at the
        # captured state. This also keeps float32 positions precise late in a
        # long run. The absolute time is restored in the result.
        radar = Radar(
            self.transmitter,
            self.receiver,
            frame_time=0.0,
            **self.scene.radar_motion(snapshot),
        )
        captured = time.perf_counter()

        simulator = self._simulator
        if simulator is None:
            from .simulator import sim_radar  # pylint: disable=no-name-in-module

            simulator = sim_radar
        data = simulator(radar, targets, device=self.device, **self.sim_kwargs)
        done = time.perf_counter()

        result = {
            "time": float(sim_time),
            "baseband": data.get("baseband"),
            "noise": data.get("noise"),
            "timestamp": None if data.get("timestamp") is None else data["timestamp"] + sim_time,
            "snapshot": snapshot,
            "targets": targets,
            "radar": radar,
        }
        self.stats.append(
            {"time": float(sim_time), "capture_s": captured - start, "simulate_s": done - captured}
        )
        if self.keep_frames:
            self.frames.append(result)
        if self.on_frame is not None:
            self.on_frame(result)
        return result


# =============================================================================
# Offline simulation
# =============================================================================


class TrajectoryRecorder:
    """
    Record scene states during a run, then simulate them in one call

    Call :meth:`attach` (or :meth:`record` yourself every step) while the scene
    runs. Afterwards :meth:`to_simulation` interpolates the recorded states at
    the radar's sample timestamps and returns a radar and targets with
    time-varying motion, ready for one :func:`radarsimpy.sim_radar` call.

    :param IsaacScene scene: The scene to record
    """

    def __init__(self, scene: IsaacScene):
        self.scene = scene
        self.times: List[float] = []
        self.snapshots: List[Dict[str, Any]] = []
        self.sim_time = 0.0
        self._callback_id: Optional[int] = None

    def record(self, sim_time: float) -> None:
        """
        Capture and store the scene state

        :param float sim_time: Simulation time (s); must increase between calls
        """
        if self.times and sim_time <= self.times[-1]:
            return
        self.snapshots.append(self.scene.capture(sim_time))
        self.times.append(float(sim_time))

    def attach(self) -> None:
        """Record on every Isaac Sim physics step; call before the simulation starts playing"""
        from isaacsim.core.simulation_manager import (  # pylint: disable=import-error
            SimulationEvent,
            SimulationManager,
        )

        self.scene.prepare()

        def _on_step(dt: float, *_: Any) -> None:
            self.sim_time += float(dt)
            self.record(self.sim_time)

        self._callback_id = SimulationManager.register_callback(
            _on_step, event=SimulationEvent.PHYSICS_POST_STEP
        )

    def close(self) -> None:
        """Remove the physics callback registered by :meth:`attach`"""
        if self._callback_id is None:
            return
        from isaacsim.core.simulation_manager import (  # pylint: disable=import-error
            SimulationManager,
        )

        SimulationManager.deregister_callback(self._callback_id)
        self._callback_id = None

    def _track(self, getter: Callable[[Dict[str, Any]], BodyState]) -> Tuple[NDArray, ...]:
        """
        Stack one body's recorded states

        :return: ``(locations[k, 3], quats[k, 4], velocities[k, 3], omegas[k, 3])``
        """
        states = [getter(snapshot) for snapshot in self.snapshots]
        quats = np.stack([state[1] for state in states])
        # Keep consecutive quaternions in the same hemisphere for slerp.
        for idx in range(1, len(quats)):
            if np.dot(quats[idx], quats[idx - 1]) < 0.0:
                quats[idx] = -quats[idx]
        return (
            np.stack([state[0] for state in states]),
            quats,
            np.stack([state[2] for state in states]),
            np.stack([state[3] for state in states]),
        )

    def _sample(self, track: Tuple[NDArray, ...], times: NDArray) -> BodyState:
        """
        Interpolate a recorded track at the given times

        Locations and velocities are linear, rotations use slerp. Times outside
        the recording are clamped to its ends.

        :return: ``(locations, quats, velocities, omegas)`` at ``times``
        """
        rec_times = np.asarray(self.times, dtype=np.float64)
        locations, quats, velocities, omegas = track
        clamped = np.clip(times, rec_times[0], rec_times[-1])

        upper = np.clip(np.searchsorted(rec_times, clamped, side="right"), 1, len(rec_times) - 1)
        lower = upper - 1
        span = rec_times[upper] - rec_times[lower]
        frac = np.where(span > 0.0, (clamped - rec_times[lower]) / np.where(span > 0.0, span, 1.0), 0.0)

        def lerp(values: NDArray) -> NDArray:
            return values[lower] + (values[upper] - values[lower]) * frac[:, None]

        return (
            lerp(locations),
            _quat_slerp(quats[lower], quats[upper], frac),
            lerp(velocities),
            lerp(omegas),
        )

    def to_simulation(
        self,
        transmitter: Any,
        receiver: Any,
        frame_time: Any = 0.0,
    ) -> Tuple[Any, List[Dict[str, Any]]]:
        """
        Build a radar and targets with time-varying motion from the recording

        :param transmitter: :class:`radarsimpy.Transmitter`
        :param receiver: :class:`radarsimpy.Receiver`
        :param frame_time: Frame start time(s) (s), as for :class:`radarsimpy.Radar`

        :return: ``(radar, targets)`` for :func:`radarsimpy.sim_radar`
        :rtype: tuple
        :raises ValueError: If fewer than two states were recorded or no radar
            mount is set
        """
        from .radar import Radar

        if len(self.snapshots) < 2:
            raise ValueError("Record at least two scene states before simulating.")
        if self.snapshots[0]["radar"] is None:
            raise ValueError("Call set_radar_mount() on the scene before recording.")

        radar = Radar(transmitter, receiver, frame_time=frame_time)
        timestamp = np.asarray(radar.time_prop["timestamp"], dtype=np.float64)
        ts_shape = timestamp.shape
        flat_time = timestamp.reshape(-1)

        if flat_time.min() < self.times[0] - 1e-9 or flat_time.max() > self.times[-1] + 1e-9:
            warnings.warn(
                f"Radar timestamps span [{flat_time.min():.6g}, {flat_time.max():.6g}] s but "
                f"the recording spans [{self.times[0]:.6g}, {self.times[-1]:.6g}] s; "
                "states outside it are held at the ends.",
                UserWarning,
                stacklevel=2,
            )

        radar_t, radar_q, _, _ = self._sample(self._track(lambda s: s["radar"]), flat_time)
        radar_euler = np.degrees(_quat_to_rsx_euler(radar_q))
        radar.set_motion(
            location=[radar_t[:, axis].reshape(ts_shape) for axis in range(3)],
            speed=(0.0, 0.0, 0.0),
            rotation=[radar_euler[:, axis].reshape(ts_shape) for axis in range(3)],
            rotation_rate=(0.0, 0.0, 0.0),
        )

        targets = []
        for index, entry in enumerate(self.scene.targets):
            body_t, body_q, body_v, body_w = self._sample(
                self._track(lambda s, i=index: s["targets"][i]), flat_time
            )
            euler = np.degrees(_quat_to_rsx_euler(body_q))
            rates = np.degrees(np.stack((body_w[:, 2], body_w[:, 1], body_w[:, 0]), axis=-1))
            target = {
                "model": entry["model"],
                "unit": "m",
                "origin": (0.0, 0.0, 0.0),
                "location": _split_axes(body_t, ts_shape),
                "speed": _split_axes(body_v, ts_shape),
                "rotation": _split_axes(euler, ts_shape),
                "rotation_rate": _split_axes(rates, ts_shape),
            }
            target.update(entry["kwargs"])
            targets.append(target)

        return radar, targets
