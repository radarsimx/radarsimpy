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

# pylint: disable=import-outside-toplevel

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from .animation_kit import (  # noqa: F401  pylint: disable=unused-import
    _Q_IDENTITY,
    _Q_YUP_TO_ZUP,
    _merge_geometry,
    _quat_normalize,
    _quat_rotate,
    _quat_to_rsx_euler,
)
from ._sim_bridge import (  # noqa: F401  pylint: disable=unused-import
    BodyState,
    BridgeRadarSensor,
    BridgeRecorder,
    BridgeScene,
    _box_mesh,
    _compose_mount,
    _finite_difference,
    _matrix_to_quat,
    _polar_decompose,
    _quat_slerp,
    _quat_to_rotvec,
    _sphere_mesh,
    _state_to_rsx,
    _to_numpy,
    _triangulate,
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



# =============================================================================
# Scene
# =============================================================================


class IsaacScene(BridgeScene):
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
        meters, frame_q = _stage_frame(self.stage)
        if pose_source is None:
            pose_source = _default_pose_source(self.stage)
        super().__init__(pose_source, meters=meters, frame_q=frame_q)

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
        model = prim_to_model(path, self.stage, include_children=include_children)
        return self._register_target(path, model, target_kwargs)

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
        self._register_mount(path, offset_location, offset_rotation)

    def prepare(self) -> None:  # pylint: disable=useless-parent-delegation
        """
        Set up the pose source for the registered prims

        Call this after adding all targets and the radar mount, and before the
        simulation starts playing. :meth:`IsaacRadarSensor.attach` and
        :meth:`TrajectoryRecorder.attach` call it for you. Inside Isaac Sim 6.2
        this matters: creating a ``RigidPrim`` view while the simulation runs
        resets the bodies' velocities to zero.
        """
        super().prepare()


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




# =============================================================================
# Online simulation
# =============================================================================


class IsaacRadarSensor(BridgeRadarSensor):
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



# =============================================================================
# Offline simulation
# =============================================================================


class TrajectoryRecorder(BridgeRecorder):
    """
    Record scene states during a run, then simulate them in one call

    Call :meth:`attach` (or :meth:`record` yourself every step) while the scene
    runs. Afterwards :meth:`to_simulation` interpolates the recorded states at
    the radar's sample timestamps and returns a radar and targets with
    time-varying motion, ready for one :func:`radarsimpy.sim_radar` call.

    :param IsaacScene scene: The scene to record
    """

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
