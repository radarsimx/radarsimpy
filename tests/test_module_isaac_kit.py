"""
Tests for radarsimpy.isaac_kit (Isaac Sim / OpenUSD scenes)

These tests build small USD stages in memory with ``usd-core`` and do not need
Isaac Sim. They are skipped when ``pxr`` is not installed.

---

- Copyright (C) 2018 - PRESENT  radarsimx.com
- E-mail: info@radarsimx.com
- Website: https://radarsimx.com
"""

# pylint: disable=redefined-outer-name, protected-access

import warnings

import numpy as np
import pytest

from radarsimpy import Radar, get_scene_state, isaac_kit
from radarsimpy.animation_kit import _quat_rotate, _rsx_euler_to_quat

pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom  # noqa: E402  pylint: disable=wrong-import-position

# Unit cube as six quads, to exercise triangulation.
CUBE_POINTS = [
    (-0.5, -0.5, -0.5),
    (0.5, -0.5, -0.5),
    (0.5, 0.5, -0.5),
    (-0.5, 0.5, -0.5),
    (-0.5, -0.5, 0.5),
    (0.5, -0.5, 0.5),
    (0.5, 0.5, 0.5),
    (-0.5, 0.5, 0.5),
]
CUBE_QUADS = [
    0, 3, 2, 1,
    4, 5, 6, 7,
    0, 1, 5, 4,
    3, 7, 6, 2,
    0, 4, 7, 3,
    1, 2, 6, 5,
]


def make_stage(up_axis="Z", meters_per_unit=1.0):
    """In-memory stage with the given up axis and units"""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z if up_axis == "Z" else UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    UsdGeom.Xform.Define(stage, "/World")
    return stage


def add_cube_mesh(stage, path, scale=1.0):
    """Quad-faced cube mesh prim"""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*(np.array(p) * scale)) for p in CUBE_POINTS])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(CUBE_QUADS)
    return mesh


def world_points(prim, points):
    """USD world positions of local points"""
    matrix = np.array(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    ).reshape(4, 4).T
    return points @ matrix[:3, :3].T + matrix[:3, 3]


@pytest.fixture
def tx_rx(make_transmitter, make_receiver):
    """Small FMCW radar with a few pulses"""
    return (
        make_transmitter(pulses=4, prp=200e-6),
        make_receiver(),
    )


# =============================================================================
# Geometry
# =============================================================================


def test_triangulate_mixed_polygons():
    cells = isaac_kit._triangulate(np.array([3, 4, 5, 2]), np.arange(14))
    assert cells.shape == (1 + 2 + 3, 3)
    np.testing.assert_array_equal(cells[1], [3, 4, 5])
    np.testing.assert_array_equal(cells[2], [3, 5, 6])
    np.testing.assert_array_equal(cells[3], [7, 8, 9])


def test_prim_to_model_cube_mesh():
    stage = make_stage()
    add_cube_mesh(stage, "/World/cube")
    model = isaac_kit.prim_to_model("/World/cube", stage)
    assert model["cells"].shape == (12, 3)
    assert model["cells"].dtype == np.int32
    np.testing.assert_allclose(model["points"], CUBE_POINTS)


def test_prim_to_model_bakes_scale_not_pose():
    stage = make_stage()
    xform = UsdGeom.Xform.Define(stage, "/World/body")
    api = UsdGeom.XformCommonAPI(xform)
    api.SetTranslate(Gf.Vec3d(5, 6, 7))
    api.SetRotate(Gf.Vec3f(0, 0, 90))
    api.SetScale(Gf.Vec3f(2, 3, 4))
    add_cube_mesh(stage, "/World/body/mesh")

    model = isaac_kit.prim_to_model("/World/body", stage)
    np.testing.assert_allclose(model["points"], np.array(CUBE_POINTS) * [2, 3, 4], atol=1e-9)

    locations, quats, _, _ = isaac_kit.UsdPoseSource(stage).get_states(["/World/body"], 0.0)
    np.testing.assert_allclose(locations[0], [5, 6, 7])
    euler = np.degrees(isaac_kit._quat_to_rsx_euler(quats[0]))
    np.testing.assert_allclose(euler, [90, 0, 0], atol=1e-9)


def test_y_up_centimeter_stage():
    stage = make_stage(up_axis="Y", meters_per_unit=0.01)
    xform = UsdGeom.Xform.Define(stage, "/World/body")
    UsdGeom.XformCommonAPI(xform).SetTranslate(Gf.Vec3d(0, 300, 0))
    add_cube_mesh(stage, "/World/body/mesh", scale=100.0)

    scene = isaac_kit.IsaacScene(stage, pose_source=isaac_kit.UsdPoseSource(stage))
    entry = scene.add_target("/World/body")
    # 100 cm cube becomes a 1 m cube; Y-up (0, 0.5, 0) becomes Z-up (0, 0, 0.5).
    assert np.isclose(entry["model"]["points"][:, 2].max(), 0.5)
    assert np.isclose(np.ptp(entry["model"]["points"], axis=0), 1.0).all()

    snapshot = scene.capture(0.0)
    np.testing.assert_allclose(snapshot["targets"][0][0], [0, 0, 3], atol=1e-9)


def test_children_merged_and_hidden_prims_skipped():
    stage = make_stage()
    UsdGeom.Xform.Define(stage, "/World/robot")
    left = add_cube_mesh(stage, "/World/robot/left")
    UsdGeom.XformCommonAPI(left).SetTranslate(Gf.Vec3d(0, 1, 0))
    right = add_cube_mesh(stage, "/World/robot/right")
    UsdGeom.XformCommonAPI(right).SetTranslate(Gf.Vec3d(0, -1, 0))
    hidden = add_cube_mesh(stage, "/World/robot/hidden")
    hidden.MakeInvisible()
    guide = add_cube_mesh(stage, "/World/robot/guide")
    guide.CreatePurposeAttr(UsdGeom.Tokens.guide)

    model = isaac_kit.prim_to_model("/World/robot", stage)
    assert model["cells"].shape == (24, 3)
    np.testing.assert_allclose(model["points"][:, 1].min(), -1.5)
    np.testing.assert_allclose(model["points"][:, 1].max(), 1.5)

    only_root = UsdGeom.Mesh.Define(stage, "/World/single")
    del only_root
    with pytest.raises(ValueError):
        isaac_kit.prim_to_model("/World/single", stage)


def test_cube_and_sphere_prims():
    stage = make_stage()
    cube = UsdGeom.Cube.Define(stage, "/World/cube")
    cube.CreateSizeAttr(2.0)
    sphere = UsdGeom.Sphere.Define(stage, "/World/sphere")
    sphere.CreateRadiusAttr(0.5)
    UsdGeom.Cylinder.Define(stage, "/World/cylinder")

    cube_model = isaac_kit.prim_to_model("/World/cube", stage)
    assert cube_model["cells"].shape == (12, 3)
    np.testing.assert_allclose(np.abs(cube_model["points"]), 1.0)

    sphere_model = isaac_kit.prim_to_model("/World/sphere", stage)
    np.testing.assert_allclose(np.linalg.norm(sphere_model["points"], axis=1), 0.5)

    with pytest.warns(UserWarning, match="not supported"):
        with pytest.raises(ValueError):
            isaac_kit.prim_to_model("/World/cylinder", stage)


def test_box_mesh_faces_point_outward():
    points, cells = isaac_kit._box_mesh(2.0)
    tri = points[cells]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centers = tri.mean(axis=1)
    assert np.all(np.sum(normals * centers, axis=1) > 0)


def test_scene_matches_usd_world_points(tx_rx):
    """RadarSimPy places the mesh exactly where USD does"""
    stage = make_stage()
    xform = UsdGeom.Xform.Define(stage, "/World/body")
    api = UsdGeom.XformCommonAPI(xform)
    api.SetTranslate(Gf.Vec3d(10, -2, 1.5))
    api.SetRotate(Gf.Vec3f(10, 20, 30), UsdGeom.XformCommonAPI.RotationOrderXYZ)
    api.SetScale(Gf.Vec3f(1.5, 1, 0.5))
    add_cube_mesh(stage, "/World/body/mesh")

    scene = isaac_kit.IsaacScene(stage, pose_source=isaac_kit.UsdPoseSource(stage))
    scene.add_target("/World/body")
    targets = scene.targets_from_snapshot(scene.capture(0.0))

    radar = Radar(tx_rx[0], tx_rx[1])
    state = get_scene_state(targets, radar, 0.0)
    expected = world_points(stage.GetPrimAtPath("/World/body/mesh"), np.array(CUBE_POINTS))
    np.testing.assert_allclose(state["targets"]["points"], expected, atol=1e-5)


# =============================================================================
# Motion
# =============================================================================


def animated_stage():
    """Cube moving at 5 m/s along x and yawing at 30 deg/s, keyed at 100 codes/s"""
    stage = make_stage()
    xform = UsdGeom.Xform.Define(stage, "/World/car")
    translate = xform.AddTranslateOp()
    rotate = xform.AddRotateZOp()
    translate.Set(Gf.Vec3d(10, 0, 0), Usd.TimeCode(0))
    translate.Set(Gf.Vec3d(15, 0, 0), Usd.TimeCode(100))
    rotate.Set(0.0, Usd.TimeCode(0))
    rotate.Set(30.0, Usd.TimeCode(100))
    add_cube_mesh(stage, "/World/car/body")
    UsdGeom.Xform.Define(stage, "/World/ego")
    return stage


def usd_source(stage):
    """Pose source reading the stage's animation at simulation time"""
    return isaac_kit.UsdPoseSource(stage, time_code=lambda t: Usd.TimeCode(t * 100.0))


def test_finite_difference_velocity():
    stage = animated_stage()
    scene = isaac_kit.IsaacScene(stage, pose_source=usd_source(stage))
    scene.add_target("/World/car")

    first = scene.capture(0.2)
    np.testing.assert_allclose(first["targets"][0][2], 0.0)

    second = scene.capture(0.3)
    location, _, velocity, omega = second["targets"][0]
    np.testing.assert_allclose(location, [11.5, 0, 0], atol=1e-9)
    np.testing.assert_allclose(velocity, [5, 0, 0], atol=1e-6)
    np.testing.assert_allclose(omega, [0, 0, np.radians(30)], atol=1e-6)

    target = scene.targets_from_snapshot(second)[0]
    np.testing.assert_allclose(target["rotation"], [9, 0, 0], atol=1e-6)
    np.testing.assert_allclose(target["rotation_rate"], [30, 0, 0], atol=1e-4)


def test_radar_mount_offset():
    body = (
        np.array([1.0, 2.0, 0.0]),
        _rsx_euler_to_quat(np.radians([90.0, 0.0, 0.0])),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 2.0]),
    )
    offset_q = _rsx_euler_to_quat(np.radians([-90.0, 0.0, 0.0]))
    location, quat, velocity, omega = isaac_kit._compose_mount(body, np.array([1.0, 0, 0]), offset_q)
    np.testing.assert_allclose(location, [1, 3, 0], atol=1e-12)
    # Mount yawed +90, offset yawed -90: the radar faces world +x.
    np.testing.assert_allclose(_quat_rotate(quat, np.array([1.0, 0, 0])), [1, 0, 0], atol=1e-12)
    # v + w x r = (1, 0, 0) + (0, 0, 2) x (0, 1, 0)
    np.testing.assert_allclose(velocity, [-1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(omega, [0, 0, 2])


def test_pose_source_velocities_take_priority():
    class FakeSource:  # pylint: disable=too-few-public-methods
        def get_states(self, paths, sim_time):
            del sim_time
            n = len(paths)
            return (
                np.zeros((n, 3)),
                np.tile([0.0, 0, 0, 1], (n, 1)),
                np.tile([1.0, 2, 3], (n, 1)),
                np.full((n, 3), np.nan),
            )

    stage = make_stage()
    add_cube_mesh(stage, "/World/cube")
    scene = isaac_kit.IsaacScene(stage, pose_source=FakeSource())
    scene.add_target("/World/cube")
    scene.capture(0.0)
    _, _, velocity, omega = scene.capture(0.1)["targets"][0]
    np.testing.assert_allclose(velocity, [1, 2, 3])
    # NaN rows fall back to finite differences (zero motion here).
    np.testing.assert_allclose(omega, 0.0)


def test_slerp_and_rotvec():
    quat_a = _rsx_euler_to_quat(np.radians([0.0, 0, 0]))
    quat_b = _rsx_euler_to_quat(np.radians([90.0, 0, 0]))
    mid = isaac_kit._quat_slerp(quat_a[None], quat_b[None], np.array([0.5]))[0]
    np.testing.assert_allclose(np.degrees(isaac_kit._quat_to_rsx_euler(mid)), [45, 0, 0], atol=1e-9)
    np.testing.assert_allclose(isaac_kit._quat_to_rotvec(quat_b), [0, 0, np.pi / 2], atol=1e-12)
    np.testing.assert_allclose(isaac_kit._quat_to_rotvec(np.array([0.0, 0, 0, 1])), 0.0)


# =============================================================================
# Online and offline simulation
# =============================================================================


def make_scene(stage):
    """Scene with the moving car as target and a static radar"""
    scene = isaac_kit.IsaacScene(stage, pose_source=usd_source(stage))
    scene.add_target("/World/car", permittivity="PEC")
    scene.set_radar_mount("/World/ego")
    return scene


def test_sensor_frame_schedule(tx_rx):
    calls = []

    def fake_sim(radar, targets, device, **kwargs):
        calls.append((radar.time_prop["frame_start_time"], len(targets), device, kwargs))
        return {"baseband": np.zeros(1), "noise": None, "timestamp": radar.time_prop["timestamp"]}

    stage = animated_stage()
    received = []
    sensor = isaac_kit.IsaacRadarSensor(
        tx_rx[0], tx_rx[1], make_scene(stage),
        frame_period=0.1, device="cpu", on_frame=received.append,
        simulator=fake_sim, density=2,
    )
    for step in range(1, 31):
        sensor.update(step / 60.0)

    # The first frame is due at t = 0 and taken at the first step.
    times = [frame["time"] for frame in sensor.frames]
    np.testing.assert_allclose(times, [1 / 60, 0.1, 0.2, 0.3, 0.4, 0.5])
    assert len(received) == 6
    assert calls[0][1:] == (1, "cpu", {"density": 2})
    # Each frame runs on a local clock; the result's timestamps are absolute.
    assert calls[1][0] == 0.0
    assert np.isclose(sensor.frames[1]["timestamp"].min(), 0.1)
    assert len(sensor.stats) == 6

    with pytest.warns(RuntimeWarning, match="skipped"):
        sensor.update(1.0)


def test_sensor_rejects_bad_period(tx_rx):
    stage = animated_stage()
    with pytest.raises(ValueError):
        isaac_kit.IsaacRadarSensor(tx_rx[0], tx_rx[1], make_scene(stage), frame_period=0.0)


def test_recorder_requires_states(tx_rx):
    recorder = isaac_kit.TrajectoryRecorder(make_scene(animated_stage()))
    recorder.record(0.0)
    with pytest.raises(ValueError):
        recorder.to_simulation(*tx_rx)


def test_offline_matches_online_for_linear_motion(tx_rx):
    """For constant velocity, per-sample interpolation equals linear extrapolation"""
    stage = make_stage()
    xform = UsdGeom.Xform.Define(stage, "/World/car")
    translate = xform.AddTranslateOp()
    translate.Set(Gf.Vec3d(10, 1, 0), Usd.TimeCode(0))
    translate.Set(Gf.Vec3d(15, 1, 0), Usd.TimeCode(100))
    add_cube_mesh(stage, "/World/car/body")
    UsdGeom.Xform.Define(stage, "/World/ego")

    frame_time = 0.5

    online_scene = make_scene(stage)
    online_scene.capture(frame_time - 0.01)
    sensor = isaac_kit.IsaacRadarSensor(tx_rx[0], tx_rx[1], online_scene, frame_period=1.0, device="cpu")
    online = sensor.simulate_frame(frame_time)

    recorder = isaac_kit.TrajectoryRecorder(make_scene(stage))
    for step in range(0, 101):
        recorder.record(step / 100.0)
    radar, targets = recorder.to_simulation(*tx_rx, frame_time=frame_time)

    from radarsimpy import sim_radar  # pylint: disable=import-outside-toplevel

    offline = sim_radar(radar, targets, device="cpu")

    assert np.max(np.abs(online["baseband"])) > 0
    peak = np.max(np.abs(online["baseband"]))
    np.testing.assert_allclose(offline["baseband"], online["baseband"], atol=1e-3 * peak)


def test_offline_warns_outside_recording(tx_rx):
    recorder = isaac_kit.TrajectoryRecorder(make_scene(animated_stage()))
    recorder.record(0.0)
    recorder.record(0.1)
    with pytest.warns(UserWarning, match="held at the ends"):
        radar, targets = recorder.to_simulation(*tx_rx, frame_time=0.5)
    assert targets[0]["location"][0].shape == radar.time_prop["timestamp_shape"]


def test_import_without_pxr_is_lazy():
    """The module's top level does not import pxr"""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with open(isaac_kit.__file__, encoding="utf-8") as file:
            source = file.read()
    top_level = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert not any("pxr" in line or "isaacsim" in line or "omni" in line for line in top_level)
