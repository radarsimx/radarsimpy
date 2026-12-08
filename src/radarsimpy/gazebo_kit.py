"""
Script for simulating radar inside Gazebo Sim scenes

This script turns models and links of a Gazebo Sim (SDFormat) world into
RadarSimPy targets and a radar pose, so RadarSimPy can produce raw baseband for
scenes that are driven by Gazebo's physics. Two ways of connecting are
provided:

- **In-process** (:class:`GzSimPoseSource`, the default): the Gazebo server
  runs inside Python through the ``gz.sim`` bindings (for example
  ``gz.sim.TestFixture``). An update callback reads link poses and exact link
  velocities; the server waits while a radar frame is simulated, so no frame is
  lost.
- **Transport** (:class:`GzTransportPoseSource`): subscribe to the pose topic
  of a ``gz sim`` that is already running in another process. Velocities are
  finite-differenced between captures, and the simulation does not wait for
  the radar.

Both feed the same online sensor (:class:`GazeboRadarSensor`) and offline
recorder (:class:`GazeboTrajectoryRecorder`) as :mod:`radarsimpy.isaac_kit`.

Geometry is read once from the SDF file, when a target is registered, so only
the poses are updated while the scene runs. Rigid motion only.

``gz`` is imported only by the functions that need it, so importing
:mod:`radarsimpy` does not require Gazebo. Reading SDF geometry needs only
``trimesh``.

Conventions
-----------

- Gazebo's world frame is Z-up and in meters, like RadarSimPy's, so no frame
  conversion is applied.
- A target is either a whole model, ``"car"`` (all of its links merged into
  one rigid body, posed by the model frame), or one link, ``"car::wheel"``,
  for parts that move on their own. Only top-level models are supported.
- The radar looks along the +X axis of its mount (after the optional mount
  offset), with +Z up, which is RadarSimPy's radar frame.
- ``rotation_rate`` is written as the world angular velocity in the order
  ``[w_z, w_y, w_x]`` (deg/s), as in :mod:`radarsimpy.isaac_kit`.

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

import importlib
import os
import threading
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import unquote, urlparse

import numpy as np
from numpy.typing import NDArray

from .animation_kit import _merge_geometry, _quat_normalize
from ._sim_bridge import (
    BridgeRadarSensor,
    BridgeRecorder,
    BridgeScene,
    _compose_mount,
    _matrix_to_quat,
    _polar_decompose,
)

__all__ = [
    "import_gz_module",
    "SdfWorld",
    "sdf_to_model",
    "GzSimPoseSource",
    "GzTransportPoseSource",
    "GazeboScene",
    "GazeboRadarSensor",
    "GazeboTrajectoryRecorder",
]

#: Module names tried for each Gazebo package, newest naming first. Gazebo
#: Jetty uses unversioned names; earlier releases add the library version.
_GZ_MODULES = {
    "sim": ("gz.sim", "gz.sim10", "gz.sim9", "gz.sim8"),
    "transport": ("gz.transport", "gz.transport15", "gz.transport14", "gz.transport13"),
    "msgs": ("gz.msgs", "gz.msgs12", "gz.msgs11", "gz.msgs10"),
    "math": ("gz.math", "gz.math9", "gz.math8", "gz.math7"),
}

PathLike = Union[str, os.PathLike]


# =============================================================================
# Module discovery
# =============================================================================


def import_gz_module(name: str = "sim") -> Any:
    """
    Import a Gazebo Python package, whatever its versioned name

    :param str name: ``"sim"``, ``"transport"``, ``"msgs"`` or ``"math"``

    :return: The module, for example ``gz.sim``
    :raises ImportError: If no matching module is installed
    """
    if name not in _GZ_MODULES:
        raise ValueError(f"Unknown Gazebo package '{name}'; use one of {sorted(_GZ_MODULES)}.")
    for module_name in _GZ_MODULES[name]:
        try:
            return importlib.import_module(module_name)
        except ImportError:
            continue
    raise ImportError(
        "\nGazebo Python Bindings Required\n"
        "-------------------------------\n"
        f"None of {', '.join(_GZ_MODULES[name])} could be imported.\n\n"
        "Install Gazebo Jetty (or Harmonic) from packages.osrfoundation.org,\n"
        "and use the system Python 3, or a virtual environment created with\n"
        "--system-site-packages, so the bindings are visible.\n"
    )


def _gz_msg_class(message: str) -> Any:
    """
    The protobuf class of a Gazebo message, such as ``"Pose_V"``

    :param str message: Message name

    :return: Message class
    """
    module = None
    for package in _GZ_MODULES["msgs"]:
        try:
            module = importlib.import_module(f"{package}.{message.lower()}_pb2")
            break
        except ImportError:
            continue
    if module is None:
        import_gz_module("msgs")  # raises the descriptive error
        raise ImportError(f"Gazebo message '{message}' is not available.")
    return getattr(module, message)


# =============================================================================
# Pose math
# =============================================================================


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> NDArray:
    """
    SDF rotation: fixed-axis roll (X), then pitch (Y), then yaw (Z)

    :return: ``[3, 3]`` rotation matrix
    :rtype: numpy.ndarray
    """
    c_r, s_r = np.cos(roll), np.sin(roll)
    c_p, s_p = np.cos(pitch), np.sin(pitch)
    c_y, s_y = np.cos(yaw), np.sin(yaw)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, c_r, -s_r], [0.0, s_r, c_r]])
    rot_y = np.array([[c_p, 0.0, s_p], [0.0, 1.0, 0.0], [-s_p, 0.0, c_p]])
    rot_z = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])
    return rot_z @ rot_y @ rot_x


def _pose_matrix(values: Sequence[float], degrees: bool = False) -> NDArray:
    """
    4x4 transform from an SDF pose ``x y z roll pitch yaw`` or ``x y z qw qx qy qz``

    :param values: 6 or 7 numbers
    :param bool degrees: Euler angles are in degrees

    :return: ``[4, 4]`` matrix
    :rtype: numpy.ndarray
    """
    values = [float(v) for v in values]
    matrix = np.eye(4)
    matrix[:3, 3] = values[:3]
    if len(values) == 6:
        angles = np.radians(values[3:]) if degrees else np.asarray(values[3:])
        matrix[:3, :3] = _rpy_matrix(*angles)
    elif len(values) == 7:
        w, x, y, z = values[3:]
        matrix[:3, :3] = _quat_xyzw_matrix(np.array([x, y, z, w]))
    else:
        raise ValueError(f"An SDF pose needs 6 or 7 numbers, got {len(values)}.")
    return matrix


def _quat_xyzw_matrix(quat: NDArray) -> NDArray:
    """
    Rotation matrix of an ``(x, y, z, w)`` quaternion

    :return: ``[3, 3]`` matrix
    :rtype: numpy.ndarray
    """
    x, y, z, w = _quat_normalize(np.asarray(quat, dtype=np.float64))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _invert(matrix: NDArray) -> NDArray:
    """Inverse of a rigid 4x4 transform"""
    inverse = np.eye(4)
    inverse[:3, :3] = matrix[:3, :3].T
    inverse[:3, 3] = -matrix[:3, :3].T @ matrix[:3, 3]
    return inverse


def _matrix_to_offset(matrix: NDArray) -> Tuple[NDArray, NDArray]:
    """``(location[3], quaternion[4] xyzw)`` of a rigid 4x4 transform"""
    rotation, _ = _polar_decompose(matrix[:3, :3])
    return matrix[:3, 3].copy(), _matrix_to_quat(rotation)


# =============================================================================
# SDF reading
# =============================================================================


def _resource_paths(extra: Sequence[PathLike] = ()) -> List[Path]:
    """Directories searched for ``model://`` URIs"""
    paths = [Path(p) for p in extra]
    for variable in ("GZ_SIM_RESOURCE_PATH", "SDF_PATH", "GZ_FILE_PATH"):
        paths += [Path(p) for p in os.environ.get(variable, "").split(os.pathsep) if p]
    return paths


def _fuel_cache_path(url: str) -> Optional[Path]:
    """
    Local Fuel cache folder of a Fuel model URL, newest version first

    ``https://fuel.gazebosim.org/1.0/<owner>/models/<name>[/<version>]`` is
    cached in ``~/.gz/fuel/fuel.gazebosim.org/<owner>/models/<name>/<version>``.
    """
    parsed = urlparse(url)
    parts = [unquote(p) for p in parsed.path.split("/") if p]
    if "models" not in parts:
        return None
    index = parts.index("models")
    if index < 1 or index + 1 >= len(parts):
        return None
    owner, name = parts[index - 1].lower(), parts[index + 1].lower()
    rest = parts[index + 2 :]
    cache = Path(os.environ.get("GZ_FUEL_CACHE_PATH", Path.home() / ".gz" / "fuel"))
    base = cache / parsed.netloc / owner / "models" / name
    if rest and rest[0].isdigit():
        candidate = base / rest[0]
        sub = rest[1:]
    else:
        versions = sorted(
            (p for p in base.glob("*") if p.is_dir() and p.name.isdigit()),
            key=lambda p: int(p.name),
        )
        if not versions:
            return None
        candidate = versions[-1]
        sub = rest[1:] if rest and rest[0] == "tip" else rest
    if sub and sub[0] == "files":
        sub = sub[1:]
    return candidate.joinpath(*sub)


def _resolve_uri(uri: str, base_dir: Path, search: Sequence[PathLike] = ()) -> Path:
    """
    Resolve an SDF URI to a local path

    Supports ``model://``, ``package://`` (searched like ``model://``),
    ``file://``, Fuel URLs present in the local cache, and absolute or relative
    paths.

    :raises FileNotFoundError: If the URI cannot be resolved
    """
    uri = uri.strip()
    if uri.startswith(("model://", "package://")):
        relative = uri.split("://", 1)[1]
        for root in _resource_paths(search) + [base_dir, base_dir.parent]:
            candidate = root / relative
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"Cannot resolve '{uri}'. Add the folder that contains the model to "
            "GZ_SIM_RESOURCE_PATH or pass it in resource_paths=."
        )
    if uri.startswith("file://"):
        return Path(unquote(urlparse(uri).path))
    if uri.startswith(("http://", "https://")):
        candidate = _fuel_cache_path(uri)
        if candidate is not None and candidate.exists():
            return candidate
        raise FileNotFoundError(
            f"'{uri}' is not in the local Fuel cache. Run the world once with "
            "'gz sim' (or 'gz fuel download -u <url>') to download it."
        )
    path = Path(uri)
    return path if path.is_absolute() else base_dir / path


def _model_sdf_file(model_dir: Path) -> Path:
    """The SDF file of a model folder, from ``model.config`` or ``model.sdf``"""
    config = model_dir / "model.config"
    if config.exists():
        root = ET.parse(config).getroot()
        entries = root.findall("sdf")
        if entries:
            def version(entry: ET.Element) -> Tuple[int, ...]:
                text = entry.get("version", "0")
                return tuple(int(p) for p in text.split(".") if p.isdigit())

            best = max(entries, key=version)
            return model_dir / (best.text or "model.sdf").strip()
    candidate = model_dir / "model.sdf"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"No model.config or model.sdf in '{model_dir}'.")


def _text(element: Optional[ET.Element], default: Optional[str] = None) -> Optional[str]:
    """Stripped text of an element, or ``default``"""
    if element is None or element.text is None:
        return default
    return element.text.strip()


def _floats(element: Optional[ET.Element], default: Sequence[float]) -> NDArray:
    """Whitespace-separated numbers of an element, or ``default``"""
    text = _text(element)
    if not text:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(v) for v in text.split()], dtype=np.float64)


def _pose_of(element: ET.Element) -> Tuple[NDArray, str]:
    """
    ``(matrix, relative_to)`` of an element's ``<pose>``; identity when absent
    """
    pose = element.find("pose")
    if pose is None or not _text(pose):
        return np.eye(4), pose.get("relative_to", "") if pose is not None else ""
    degrees = pose.get("degrees", "false").lower() in ("true", "1")
    return _pose_matrix(_text(pose).split(), degrees), pose.get("relative_to", "")


class _SdfModel:  # pylint: disable=too-few-public-methods
    """A parsed top-level model: its element, folder and link poses"""

    def __init__(self, element: ET.Element, base_dir: Path, name: str, pose: NDArray):
        self.element = element
        self.base_dir = base_dir
        self.name = name
        self.pose = pose  # model frame in the world
        self.links: Dict[str, ET.Element] = {
            link.get("name"): link for link in element.findall("link")
        }
        if not self.links:
            raise ValueError(f"Model '{name}' has no links.")
        canonical = element.get("canonical_link")
        self.canonical_link = canonical if canonical else next(iter(self.links))
        self._link_poses: Dict[str, NDArray] = {}

    def link_pose(self, link: str, _stack: Tuple[str, ...] = ()) -> NDArray:
        """
        Pose of a link in the model frame

        ``relative_to`` may name the model or another link of the model.

        :raises ValueError: For unknown links or unsupported frames
        """
        if link in self._link_poses:
            return self._link_poses[link]
        if link not in self.links:
            raise ValueError(
                f"Model '{self.name}' has no link '{link}'; it has {sorted(self.links)}."
            )
        if link in _stack:
            raise ValueError(f"Cyclic relative_to in model '{self.name}'.")
        matrix, relative_to = _pose_of(self.links[link])
        if relative_to in ("", "__model__", self.name):
            pose = matrix
        elif relative_to in self.links:
            pose = self.link_pose(relative_to, _stack + (link,)) @ matrix
        else:
            raise ValueError(
                f"Link '{link}' of model '{self.name}' is posed relative to "
                f"'{relative_to}'. Only the model or another link is supported."
            )
        self._link_poses[link] = pose
        return pose


class SdfWorld:
    """
    The models of an SDF world (or model) file, ready to read geometry from

    ``<include>`` elements are resolved through ``model://`` URIs,
    ``GZ_SIM_RESOURCE_PATH`` and the local Fuel cache.

    :param sdf: Path to a ``.sdf`` / ``.world`` file, or SDF XML text
    :param resource_paths: Extra folders searched for ``model://`` URIs
    """

    def __init__(self, sdf: Union[PathLike, str], resource_paths: Sequence[PathLike] = ()):
        self.resource_paths = [Path(p) for p in resource_paths]
        text = str(sdf)
        if text.lstrip().startswith("<"):
            root = ET.fromstring(text)
            self.path: Optional[Path] = None
            base_dir = Path.cwd()
        else:
            self.path = Path(sdf).expanduser().resolve()
            root = ET.parse(self.path).getroot()
            base_dir = self.path.parent

        world = root.find("world")
        self.world_name = world.get("name") if world is not None else None
        container = world if world is not None else root

        self.models: Dict[str, _SdfModel] = {}
        for child in container:
            if child.tag == "model":
                pose, _ = _pose_of(child)
                self._add_model(child, base_dir, child.get("name"), pose)
            elif child.tag == "include":
                self._add_include(child, base_dir)

    def _add_model(self, element: ET.Element, base_dir: Path, name: str, pose: NDArray) -> None:
        if name in self.models:
            raise ValueError(f"Duplicate model name '{name}'.")
        self.models[name] = _SdfModel(element, base_dir, name, pose)

    def _add_include(self, include: ET.Element, base_dir: Path) -> None:
        uri = _text(include.find("uri"))
        if not uri:
            raise ValueError("An <include> without <uri>.")
        target = _resolve_uri(uri, base_dir, self.resource_paths)
        sdf_file = _model_sdf_file(target) if target.is_dir() else target
        root = ET.parse(sdf_file).getroot()
        model = root.find("model")
        if model is None:
            warnings.warn(f"Included '{uri}' has no <model>; skipped.", UserWarning, stacklevel=3)
            return
        name = _text(include.find("name")) or model.get("name")
        if include.find("pose") is not None:
            pose, _ = _pose_of(include)
        else:
            pose, _ = _pose_of(model)
        self._add_model(model, sdf_file.parent, name, pose)

    def _split(self, body: str) -> Tuple[_SdfModel, Optional[str]]:
        """``"model"`` or ``"model::link"`` to ``(model, link or None)``"""
        parts = body.split("::")
        if len(parts) > 2:
            raise ValueError(f"'{body}': nested models are not supported; use 'model' or 'model::link'.")
        if parts[0] not in self.models:
            raise ValueError(f"No top-level model '{parts[0]}'; the world has {sorted(self.models)}.")
        model = self.models[parts[0]]
        link = parts[1] if len(parts) == 2 else None
        if link is not None:
            model.link_pose(link)  # validates the name
        return model, link

    def canonical_offset(self, body: str) -> Tuple[str, Optional[NDArray]]:
        """
        The link whose state gives a body's state, and the body frame in that link

        :param str body: ``"model"`` or ``"model::link"``

        :return: ``(scoped link name, body frame in the link frame or None)``.
            ``None`` means the body is the link itself.
        """
        model, link = self._split(body)
        if link is not None:
            return f"{model.name}::{link}", None
        canonical = model.canonical_link
        return f"{model.name}::{canonical}", _invert(model.link_pose(canonical))

    def body_pose(self, body: str) -> NDArray:
        """Initial world pose of a body from the SDF, ``[4, 4]``"""
        model, link = self._split(body)
        return model.pose if link is None else model.pose @ model.link_pose(link)

    def body_geometry(
        self, body: str, source: str = "visual"
    ) -> Tuple[NDArray, NDArray]:
        """
        Triangle geometry of a body in its own frame

        :param str body: ``"model"`` (all links, in the model frame) or
            ``"model::link"`` (one link, in the link frame)
        :param str source: ``"visual"`` or ``"collision"``

        :return: ``(points[n, 3], cells[m, 3])``
        :raises ValueError: If the body has no supported geometry
        """
        if source not in ("visual", "collision"):
            raise ValueError("source must be 'visual' or 'collision'.")
        model, link = self._split(body)
        links = [link] if link is not None else list(model.links)
        to_body = np.eye(4) if link is not None else None

        chunks = []
        for name in links:
            link_in_model = model.link_pose(name)
            link_frame = to_body if to_body is not None else link_in_model
            element = model.links[name]
            for shape in element.findall(source):
                geometry = shape.find("geometry")
                if geometry is None:
                    continue
                mesh = _geometry_mesh(geometry, model.base_dir, self.resource_paths, f"{model.name}::{name}")
                if mesh is None:
                    continue
                points, cells = mesh
                shape_pose, relative_to = _pose_of(shape)
                if relative_to not in ("", name):
                    if relative_to in ("__model__", model.name):
                        shape_pose = _invert(link_in_model) @ shape_pose
                    elif relative_to in model.links:
                        shape_pose = _invert(link_in_model) @ model.link_pose(relative_to) @ shape_pose
                    else:
                        raise ValueError(
                            f"A {source} of '{model.name}::{name}' is posed relative to "
                            f"'{relative_to}', which is not supported."
                        )
                transform = link_frame @ shape_pose
                points = points @ transform[:3, :3].T + transform[:3, 3]
                chunks.append((points, cells))

        if not chunks:
            raise ValueError(f"'{body}' has no supported {source} geometry.")
        return _merge_geometry(chunks)


def _geometry_mesh(
    geometry: ET.Element, base_dir: Path, search: Sequence[PathLike], owner: str
) -> Optional[Tuple[NDArray, NDArray]]:
    """
    Triangle mesh of an SDF ``<geometry>`` in its own frame

    :return: ``(points, cells)``, or ``None`` for unsupported shapes (warned)
    """
    import trimesh  # pylint: disable=import-error

    shape = next(iter(geometry), None)
    if shape is None:
        return None
    tag = shape.tag
    if tag == "box":
        mesh = trimesh.creation.box(extents=_floats(shape.find("size"), (1.0, 1.0, 1.0)))
    elif tag == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=float(_text(shape.find("radius"), "1")))
    elif tag == "cylinder":
        mesh = trimesh.creation.cylinder(
            radius=float(_text(shape.find("radius"), "1")),
            height=float(_text(shape.find("length"), "1")),
            sections=32,
        )
    elif tag == "capsule":
        mesh = trimesh.creation.capsule(
            radius=float(_text(shape.find("radius"), "0.5")),
            height=float(_text(shape.find("length"), "1")),
            count=[32, 32],
        )
    elif tag == "ellipsoid":
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        mesh.apply_scale(_floats(shape.find("radii"), (1.0, 1.0, 1.0)))
    elif tag == "mesh":
        uri = _text(shape.find("uri"))
        if not uri:
            raise ValueError(f"A mesh of '{owner}' has no <uri>.")
        path = _resolve_uri(uri, base_dir, search)
        if shape.find("submesh") is not None:
            warnings.warn(
                f"<submesh> of '{owner}' is not supported; the whole mesh '{uri}' is used.",
                UserWarning,
                stacklevel=4,
            )
        try:
            mesh = trimesh.load(str(path), force="mesh")
        except Exception as err:  # pylint: disable=broad-exception-caught
            raise ValueError(
                f"Cannot load mesh '{path}' of '{owner}': {err}. Collada (.dae) "
                "files need 'pycollada'; STL and OBJ work with trimesh alone."
            ) from err
        scale = _floats(shape.find("scale"), (1.0, 1.0, 1.0))
        points = np.asarray(mesh.vertices, dtype=np.float64) * scale
        cells = np.asarray(mesh.faces, dtype=np.int32)
        if np.prod(np.sign(scale)) < 0:
            cells = cells[:, ::-1]
        return points, cells
    else:
        warnings.warn(
            f"<{tag}> geometry of '{owner}' is not supported and is skipped.",
            UserWarning,
            stacklevel=4,
        )
        return None
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)


def sdf_to_model(
    sdf: Union[PathLike, str, SdfWorld],
    body: str,
    source: str = "visual",
    resource_paths: Sequence[PathLike] = (),
) -> Dict[str, Any]:
    """
    Read the triangle geometry of a model or link of an SDF world

    The points are in the body's own frame: the model frame for ``"model"``,
    the link frame for ``"model::link"``. Pair them with the pose that a pose
    source reports for the same body.

    :param sdf: SDF file, SDF text or :class:`SdfWorld`
    :param str body: ``"model"`` or ``"model::link"``
    :param str source: ``"visual"`` (default) or ``"collision"`` geometry
    :param resource_paths: Extra folders searched for ``model://`` URIs

    :return: ``{"points": [n, 3], "cells": [m, 3]}`` ready to use as a target ``model``
    :rtype: dict
    """
    world = sdf if isinstance(sdf, SdfWorld) else SdfWorld(sdf, resource_paths)
    points, cells = world.body_geometry(body, source)
    return {
        "points": np.ascontiguousarray(points, dtype=np.float64),
        "cells": np.ascontiguousarray(cells, dtype=np.int32),
    }


# =============================================================================
# Pose sources
# =============================================================================


def _vec3(value: Any) -> NDArray:
    """``gz.math`` Vector3d (or a sequence) to a numpy array"""
    if hasattr(value, "x") and callable(value.x):
        return np.array([value.x(), value.y(), value.z()], dtype=np.float64)
    if hasattr(value, "x"):
        return np.array([value.x, value.y, value.z], dtype=np.float64)
    return np.asarray(value, dtype=np.float64).reshape(3)


def _quat_xyzw(value: Any) -> NDArray:
    """``gz.math`` Quaterniond or a protobuf Quaternion to ``(x, y, z, w)``"""
    if hasattr(value, "w") and callable(value.w):
        return np.array([value.x(), value.y(), value.z(), value.w()], dtype=np.float64)
    return np.array([value.x, value.y, value.z, value.w], dtype=np.float64)


def _pose_parts(pose: Any) -> Tuple[NDArray, NDArray]:
    """``gz.math`` Pose3d to ``(location, quaternion xyzw)``"""
    return _vec3(pose.pos()), _quat_normalize(_quat_xyzw(pose.rot()))


def _seconds(value: Any) -> float:
    """Simulation time (``timedelta``, number or protobuf ``Time``) in seconds"""
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    if hasattr(value, "sec") and hasattr(value, "nsec"):
        return float(value.sec) + 1e-9 * float(value.nsec)
    return float(value)


def _apply_offsets(
    states: Tuple[NDArray, NDArray, NDArray, NDArray],
    offsets: Sequence[Optional[NDArray]],
) -> Tuple[NDArray, NDArray, NDArray, NDArray]:
    """Move link states to the body frames given as offsets in the link frame"""
    locations, quats, velocities, omegas = (np.array(a, dtype=np.float64) for a in states)
    for idx, offset in enumerate(offsets):
        if offset is None:
            continue
        loc, quat = _matrix_to_offset(offset)
        has_velocity = not np.any(np.isnan(velocities[idx]))
        state = _compose_mount(
            (
                locations[idx],
                quats[idx],
                velocities[idx] if has_velocity else np.zeros(3),
                omegas[idx] if has_velocity else np.zeros(3),
            ),
            loc,
            quat,
        )
        locations[idx], quats[idx] = state[0], state[1]
        if has_velocity:
            velocities[idx], omegas[idx] = state[2], state[3]
    return locations, quats, velocities, omegas


class GzSimPoseSource:
    """
    Read link poses and velocities from a Gazebo server running in this process

    Call :meth:`pre_update` and :meth:`post_update` from the server's update
    callbacks (:meth:`GazeboRadarSensor.attach` does this). Velocities come
    from Gazebo's ``WorldLinearVelocity`` and ``WorldAngularVelocity``
    components, which are enabled on the first pre-update. A model body is
    read from its canonical link and moved to the model frame.

    :param SdfWorld world: The world, for canonical links and their offsets
    """

    def __init__(self, world: SdfWorld):
        self.world = world
        self.ecm: Any = None
        self._bodies: List[str] = []
        self._links: Dict[str, Any] = {}
        self._enabled = False

    def prepare(self, paths: Sequence[str]) -> None:
        """
        Remember the bodies to read; velocity checks are enabled on the next pre-update

        :param paths: Body names
        """
        self._bodies = list(paths)
        self._enabled = False

    def _link(self, scoped: str) -> Any:
        """``gz.sim.Link`` of a ``"model::link"`` name, cached"""
        if scoped in self._links:
            return self._links[scoped]
        gz_sim = import_gz_module("sim")
        # gz.sim returns gz.math types; their Python classes exist only once
        # gz.math is imported.
        import_gz_module("math")
        model_name, link_name = scoped.split("::")
        world = gz_sim.World(gz_sim.world_entity(self.ecm))
        model_entity = world.model_by_name(self.ecm, model_name)
        if not model_entity:
            raise ValueError(f"Gazebo has no model '{model_name}'.")
        link_entity = gz_sim.Model(model_entity).link_by_name(self.ecm, link_name)
        if not link_entity:
            raise ValueError(f"Gazebo has no link '{scoped}'.")
        self._links[scoped] = gz_sim.Link(link_entity)
        return self._links[scoped]

    def pre_update(self, ecm: Any) -> None:
        """
        Call from a pre-update callback, where the ECM can be changed

        Enables the velocity components of the bodies' links once.
        """
        self.ecm = ecm
        if self._enabled:
            return
        for body in self._bodies:
            scoped, _ = self.world.canonical_offset(body)
            self._link(scoped).enable_velocity_checks(ecm, True)
        self._enabled = True

    def post_update(self, ecm: Any) -> None:
        """Call from a post-update callback, before capturing the scene"""
        self.ecm = ecm

    def get_states(
        self, paths: Sequence[str], sim_time: float
    ) -> Tuple[NDArray, NDArray, NDArray, NDArray]:
        """
        World poses and velocities of the given bodies

        :param paths: Body names, ``"model"`` or ``"model::link"``
        :param float sim_time: Simulation time (s), unused

        :return: ``(locations[n, 3], quaternions[n, 4] xyzw, velocities[n, 3],
            omegas[n, 3])``; velocity rows are ``NaN`` while Gazebo has none
            (static models, or the first step)
        :rtype: tuple
        """
        del sim_time
        if self.ecm is None:
            raise RuntimeError("No ECM yet: call post_update(ecm) from the server's update callback.")
        count = len(paths)
        locations, quats = np.zeros((count, 3)), np.zeros((count, 4))
        velocities, omegas = np.full((count, 3), np.nan), np.full((count, 3), np.nan)
        offsets = []
        for idx, body in enumerate(paths):
            scoped, offset = self.world.canonical_offset(body)
            offsets.append(offset)
            link = self._link(scoped)
            pose = link.world_pose(self.ecm)
            if pose is None:
                raise RuntimeError(f"Gazebo has no world pose for '{scoped}' yet.")
            locations[idx], quats[idx] = _pose_parts(pose)
            linear = link.world_linear_velocity(self.ecm)
            angular = link.world_angular_velocity(self.ecm)
            if linear is not None and angular is not None:
                velocities[idx], omegas[idx] = _vec3(linear), _vec3(angular)
        return _apply_offsets((locations, quats, velocities, omegas), offsets)


class GzTransportPoseSource:
    """
    Read model poses from a running ``gz sim`` through Gazebo Transport

    Subscribes to ``/world/<world>/pose/info`` (published by the
    SceneBroadcaster system, which ``gz sim`` loads by default) and keeps the
    latest message. Only whole models (``"model"``) are supported: the topic
    reports links relative to their model without the model's name.
    Velocities are not published, so the scene finite-differences them.

    :param str world_name: Name of the ``<world>``
    :param str topic: Pose topic. Default: ``/world/<world_name>/pose/info``.
    """

    def __init__(self, world_name: str, topic: Optional[str] = None):
        self.topic = topic or f"/world/{world_name}/pose/info"
        self._lock = threading.Lock()
        self._poses: Dict[str, Tuple[NDArray, NDArray]] = {}
        self._stamp: Optional[float] = None
        self._listeners: List[Callable[[float], None]] = []
        self._node: Any = None

    def start(self) -> None:
        """Subscribe to the pose topic (called by :meth:`prepare`)"""
        if self._node is not None:
            return
        transport = import_gz_module("transport")
        pose_v = _gz_msg_class("Pose_V")
        self._node = transport.Node()
        # Older bindings return False on failure; Jetty's return None.
        if self._node.subscribe(pose_v, self.topic, self.on_message) is False:
            raise RuntimeError(f"Could not subscribe to '{self.topic}'.")

    def prepare(self, paths: Sequence[str]) -> None:
        """
        Check the bodies and subscribe

        :param paths: Body names
        :raises ValueError: For link bodies, which this source cannot read
        """
        links = [p for p in paths if "::" in p]
        if links:
            raise ValueError(
                f"GzTransportPoseSource reads whole models only, not {links}. "
                "Run Gazebo in-process (GzSimPoseSource) to use link targets."
            )
        self.start()

    def add_listener(self, callback: Callable[[float], None]) -> None:
        """Call ``callback(sim_time)`` after each received message"""
        self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[float], None]) -> None:
        """Stop calling ``callback``"""
        if callback in self._listeners:
            self._listeners.remove(callback)

    def on_message(self, message: Any) -> None:
        """
        Store a ``Pose_V`` message (the subscription callback)

        Top-level model poses are relative to the world; when a link has the
        same name as a model, the first entry wins.
        """
        poses: Dict[str, Tuple[NDArray, NDArray]] = {}
        for pose in message.pose:
            if pose.name in poses:
                continue
            poses[pose.name] = (
                _vec3(pose.position),
                _quat_normalize(_quat_xyzw(pose.orientation)),
            )
        stamp = _seconds(message.header.stamp)
        with self._lock:
            self._poses = poses
            self._stamp = stamp
        for listener in self._listeners:
            listener(stamp)

    @property
    def stamp(self) -> Optional[float]:
        """Simulation time of the latest message (s), or ``None``"""
        with self._lock:
            return self._stamp

    def get_states(
        self, paths: Sequence[str], sim_time: float
    ) -> Tuple[NDArray, NDArray, None, None]:
        """
        Poses of the given models from the latest message

        :param paths: Model names
        :param float sim_time: Simulation time (s), unused

        :return: ``(locations[n, 3], quaternions[n, 4] xyzw, None, None)``
        :rtype: tuple
        :raises RuntimeError: If no message has arrived or a model is missing
        """
        del sim_time
        with self._lock:
            poses = self._poses
        if not poses:
            raise RuntimeError(f"No message on '{self.topic}' yet. Is 'gz sim' running?")
        locations, quats = np.zeros((len(paths), 3)), np.zeros((len(paths), 4))
        for idx, body in enumerate(paths):
            if body not in poses:
                raise RuntimeError(f"Model '{body}' is not in the poses on '{self.topic}'.")
            locations[idx], quats[idx] = poses[body]
        return locations, quats, None, None


# =============================================================================
# Scene
# =============================================================================


class GazeboScene(BridgeScene):
    """
    Models and links of a Gazebo world treated as RadarSimPy targets, plus a radar mount

    Geometry is read from the SDF file once, when a target is added.
    :meth:`capture` then reads only the poses and velocities.

    >>> scene = GazeboScene("worlds/highway.sdf")
    >>> scene.add_target("pickup", permittivity="PEC")
    >>> scene.set_radar_mount("ego", offset_location=(2.0, 0, 0.5))

    :param sdf: Path to the world's SDF file (or SDF text, or :class:`SdfWorld`)
    :param pose_source: Default: :class:`GzSimPoseSource` (in-process). Pass
        :class:`GzTransportPoseSource` to read a running ``gz sim``, or any
        object with ``get_states(paths, sim_time)``.
    :param resource_paths: Extra folders searched for ``model://`` URIs
    """

    def __init__(
        self,
        sdf: Union[PathLike, str, SdfWorld],
        pose_source: Any = None,
        resource_paths: Sequence[PathLike] = (),
    ):
        self.world = sdf if isinstance(sdf, SdfWorld) else SdfWorld(sdf, resource_paths)
        if pose_source is None:
            pose_source = GzSimPoseSource(self.world)
        super().__init__(pose_source)

    @property
    def world_name(self) -> Optional[str]:
        """Name of the SDF ``<world>``"""
        return self.world.world_name

    def add_target(
        self,
        body: str,
        source: str = "visual",
        **target_kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Register a model (all links merged) or one link as a rigid target

        :param str body: ``"model"`` or ``"model::link"``
        :param str source: Read ``"visual"`` (default) or ``"collision"`` geometry
        :param target_kwargs: Extra target keys, such as ``permittivity``,
            ``permeability``, ``skip_diffusion``, ``density`` and ``environment``

        :return: The registered entry, ``{"path", "model", "kwargs"}``
        :rtype: dict
        """
        model = sdf_to_model(self.world, body, source=source)
        return self._register_target(body, model, target_kwargs)

    def set_radar_mount(
        self,
        body: str,
        offset_location: Sequence[float] = (0.0, 0.0, 0.0),
        offset_rotation: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        """
        Attach the radar to a model or link

        The radar looks along the body's +X axis.

        :param str body: ``"model"`` or ``"model::link"``
        :param offset_location: Position in the body frame (m)
        :param offset_rotation: Rotation in the body frame (deg, yaw/pitch/roll)
        """
        self.world.canonical_offset(body)  # validates the name
        self._register_mount(body, offset_location, offset_rotation)


# =============================================================================
# Online and offline simulation
# =============================================================================


def _register_fixture(
    fixture: Any, scene: GazeboScene, owner: Any, on_step: Callable[[float], None]
) -> None:
    """
    Hook a scene's in-process pose source and ``on_step(sim_time)`` into a TestFixture

    Must run before ``fixture.finalize()``. An exception raised inside a
    Gazebo callback would abort the process, so it is stored in
    ``owner.error`` instead, later steps are ignored, and ``owner.check()``
    raises it from Python.
    """
    source = scene.pose_source
    if not isinstance(source, GzSimPoseSource):
        raise TypeError("attach(fixture) needs the scene's pose source to be a GzSimPoseSource.")
    scene.prepare()

    def _guard(callback: Callable[[Any, Any], None]) -> Callable[[Any, Any], None]:
        def _run(info: Any, ecm: Any) -> None:
            if owner.error is not None:
                return
            try:
                callback(info, ecm)
            except Exception as err:  # pylint: disable=broad-exception-caught
                owner.error = err

        return _run

    def _pre(info: Any, ecm: Any) -> None:
        del info
        source.pre_update(ecm)

    def _post(info: Any, ecm: Any) -> None:
        if getattr(info, "paused", False):
            return
        source.post_update(ecm)
        on_step(_seconds(info.sim_time))

    fixture.on_pre_update(_guard(_pre))
    fixture.on_post_update(_guard(_post))


class _FixtureErrors:  # pylint: disable=too-few-public-methods
    """``error`` / ``check()`` for objects driven by Gazebo callbacks"""

    error: Optional[BaseException] = None

    def check(self) -> None:
        """
        Raise the exception stored from a Gazebo callback, if any

        Call it after ``server().run(...)``: errors inside the callbacks cannot
        propagate through Gazebo, so they are kept until then.
        """
        if self.error is not None:
            raise RuntimeError(f"Error inside a Gazebo callback: {self.error!r}") from self.error


class GazeboRadarSensor(_FixtureErrors, BridgeRadarSensor):
    """
    Run :func:`radarsimpy.sim_radar` once per radar frame while Gazebo runs

    **In-process:** :meth:`attach` hooks the sensor into a ``gz.sim``
    ``TestFixture`` before it is finalized. The server waits while each frame
    is simulated.

    >>> fixture = gz_sim.TestFixture("worlds/highway.sdf")
    >>> sensor = GazeboRadarSensor(tx, rx, scene, frame_period=0.1)
    >>> sensor.attach(fixture)
    >>> fixture.finalize()
    >>> fixture.server().run(True, 1000, False)
    >>> sensor.check()  # raise any error from inside the callbacks

    **Transport:** with a :class:`GzTransportPoseSource`, call :meth:`attach`
    without a fixture, then :meth:`poll` from your own loop; it simulates a
    frame when the latest pose message is due. Gazebo keeps running meanwhile,
    so frames are skipped if ``sim_radar`` is slower than the frame period.

    :param transmitter: :class:`radarsimpy.Transmitter`
    :param receiver: :class:`radarsimpy.Receiver`
    :param GazeboScene scene: The scene to simulate
    :param float frame_period: Time between radar frames (s)
    :param float start_time: Simulation time of the first frame (s). Default: ``0``.
    :param str device: ``"auto"``, ``"gpu"`` or ``"cpu"``, passed to ``sim_radar``
    :param on_frame: Callable receiving each frame result
    :param bool keep_frames: Store results in :attr:`frames`. Default: ``True``.
    :param sim_kwargs: Extra keyword arguments for ``sim_radar``, such as
        ``density`` or ``level``
    """

    def attach(self, fixture: Any = None) -> None:
        """
        Hook into a ``TestFixture`` (in-process), or subscribe (transport)

        :param fixture: ``gz.sim.TestFixture``, not finalized yet. ``None`` for
            a :class:`GzTransportPoseSource` scene.
        """
        if fixture is None:
            self.scene.prepare()
            return

        def _on_step(sim_time: float) -> None:
            self.sim_time = sim_time
            self.update(sim_time)

        _register_fixture(fixture, self.scene, self, _on_step)

    def poll(self) -> Optional[Dict[str, Any]]:
        """
        Simulate a frame if the latest transport message is due

        :return: The frame result, or ``None``
        :rtype: dict or None
        """
        stamp = getattr(self.scene.pose_source, "stamp", None)
        if stamp is None:
            return None
        self.sim_time = stamp
        return self.update(stamp)

    def close(self) -> None:
        """Nothing to release: a TestFixture's callbacks end with the fixture"""


class GazeboTrajectoryRecorder(_FixtureErrors, BridgeRecorder):
    """
    Record scene states during a Gazebo run, then simulate them in one call

    :meth:`attach` records on every server step (in-process) or on every
    received pose message (transport). Afterwards :meth:`to_simulation`
    interpolates the states at the radar's sample timestamps.

    :param GazeboScene scene: The scene to record
    """

    def attach(self, fixture: Any = None) -> None:
        """
        Record from a ``TestFixture`` (in-process), or from pose messages (transport)

        :param fixture: ``gz.sim.TestFixture``, not finalized yet. ``None`` for
            a :class:`GzTransportPoseSource` scene.
        """

        def _on_step(sim_time: float) -> None:
            self.sim_time = sim_time
            self.record(sim_time)

        if fixture is not None:
            _register_fixture(fixture, self.scene, self, _on_step)
            return
        source = self.scene.pose_source
        if not hasattr(source, "add_listener"):
            raise TypeError("attach() without a fixture needs a GzTransportPoseSource scene.")
        self.scene.prepare()
        source.add_listener(_on_step)
        self._callback_id = _on_step

    def close(self) -> None:
        """Stop recording transport messages"""
        source = self.scene.pose_source
        if self._callback_id is not None and hasattr(source, "remove_listener"):
            source.remove_listener(self._callback_id)
        self._callback_id = None
