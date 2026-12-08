"""
Tests for radarsimpy.gazebo_kit (Gazebo Sim / SDFormat scenes)

SDF reading and the scene, sensor and recorder logic are tested with inline
SDF and fake Gazebo objects, so Gazebo is not needed. The tests at the end run
a real in-process Gazebo server and are skipped when ``gz.sim`` is missing.

---

- Copyright (C) 2018 - PRESENT  radarsimx.com
- E-mail: info@radarsimx.com
- Website: https://radarsimx.com
"""

# pylint: disable=redefined-outer-name, protected-access, missing-function-docstring

import datetime
import importlib.util
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from radarsimpy import Radar, gazebo_kit, get_scene_state

trimesh = pytest.importorskip("trimesh")


def sdf_world(models, name="test"):
    """SDF text of a world holding the given model XML"""
    return f'<?xml version="1.0"?><sdf version="1.10"><world name="{name}">{models}</world></sdf>'


BOX_CAR = """
<model name="car">
  <pose>10 -2 0.5 0 0 0.3</pose>
  <link name="body">
    <pose>0.5 0 0 0 0 0</pose>
    <visual name="v">
      <pose>0 0 0.25 0 0 0</pose>
      <geometry><box><size>4 2 1</size></box></geometry>
    </visual>
    <collision name="c">
      <geometry><box><size>1 1 1</size></box></geometry>
    </collision>
  </link>
  <link name="wheel">
    <pose relative_to="body">1 1 -0.5 1.5707963267948966 0 0</pose>
    <visual name="v">
      <geometry><cylinder><radius>0.3</radius><length>0.2</length></cylinder></geometry>
    </visual>
  </link>
</model>
"""


@pytest.fixture
def tx_rx(make_transmitter, make_receiver):
    """Small FMCW radar with a few pulses"""
    return make_transmitter(pulses=4, prp=200e-6), make_receiver()


class StaticSource:
    """Pose source returning fixed (or time-dependent) poses"""

    def __init__(self, poses, velocities=None):
        self.poses = poses
        self.velocities = velocities or {}
        self.prepared = None

    def prepare(self, paths):
        self.prepared = list(paths)

    def get_states(self, paths, sim_time):
        locations, quats = [], []
        velocities, omegas = [], []
        for path in paths:
            pose = self.poses[path](sim_time) if callable(self.poses[path]) else self.poses[path]
            location, quat = gazebo_kit._matrix_to_offset(pose)
            locations.append(location)
            quats.append(quat)
            velocity, omega = self.velocities.get(path, (np.full(3, np.nan), np.full(3, np.nan)))
            velocities.append(velocity)
            omegas.append(omega)
        return np.array(locations), np.array(quats), np.array(velocities), np.array(omegas)


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


# =============================================================================
# SDF poses and geometry
# =============================================================================


def test_rpy_and_degrees():
    yaw = gazebo_kit._pose_matrix([1, 2, 3, 0, 0, np.pi / 2])
    np.testing.assert_allclose(yaw[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(yaw[:3, 3], [1, 2, 3])
    in_degrees = gazebo_kit._pose_matrix([1, 2, 3, 0, 0, 90], degrees=True)
    np.testing.assert_allclose(in_degrees, yaw, atol=1e-12)
    # Fixed-axis roll, then pitch, then yaw.
    rpy = gazebo_kit._pose_matrix([0, 0, 0, 0.1, 0.2, 0.3])[:3, :3]
    expected = gazebo_kit._rpy_matrix(0, 0, 0.3) @ gazebo_kit._rpy_matrix(0, 0.2, 0) @ gazebo_kit._rpy_matrix(0.1, 0, 0)
    np.testing.assert_allclose(rpy, expected)
    with pytest.raises(ValueError):
        gazebo_kit._pose_matrix([1, 2, 3])


def test_quaternion_pose_matches_euler():
    half = np.pi / 4
    quat_pose = gazebo_kit._pose_matrix([0, 0, 0, np.cos(half), 0, 0, np.sin(half)])
    np.testing.assert_allclose(quat_pose, gazebo_kit._pose_matrix([0, 0, 0, 0, 0, np.pi / 2]), atol=1e-12)


def test_link_target_in_link_frame():
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR))
    model = gazebo_kit.sdf_to_model(world, "car::body")
    # 4 x 2 x 1 box raised by 0.25 in the link frame.
    np.testing.assert_allclose(model["points"].min(axis=0), [-2, -1, -0.25])
    np.testing.assert_allclose(model["points"].max(axis=0), [2, 1, 0.75])
    assert model["cells"].dtype == np.int32


def test_model_target_merges_links_in_model_frame():
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR))
    body = gazebo_kit.sdf_to_model(world, "car::body")["points"]
    wheel = gazebo_kit.sdf_to_model(world, "car::wheel")["points"]
    merged = gazebo_kit.sdf_to_model(world, "car")
    assert len(merged["points"]) == len(body) + len(wheel)

    body_in_model = world.models["car"].link_pose("body")
    np.testing.assert_allclose(merged["points"][: len(body)], transform(body, body_in_model))
    # The wheel is posed relative to the body link.
    wheel_in_model = world.models["car"].link_pose("wheel")
    np.testing.assert_allclose(wheel_in_model[:3, 3], [1.5, 1, -0.5])
    np.testing.assert_allclose(merged["points"][len(body):], transform(wheel, wheel_in_model))


def test_collision_source():
    model = gazebo_kit.sdf_to_model(sdf_world(BOX_CAR), "car::body", source="collision")
    np.testing.assert_allclose(np.ptp(model["points"], axis=0), [1, 1, 1])
    with pytest.raises(ValueError):
        gazebo_kit.sdf_to_model(sdf_world(BOX_CAR), "car::wheel", source="collision")
    with pytest.raises(ValueError):
        gazebo_kit.sdf_to_model(sdf_world(BOX_CAR), "car", source="mesh")


@pytest.mark.parametrize(
    "geometry, extent",
    [
        ("<sphere><radius>2</radius></sphere>", [4, 4, 4]),
        ("<cylinder><radius>1</radius><length>3</length></cylinder>", [2, 2, 3]),
        ("<capsule><radius>0.5</radius><length>2</length></capsule>", [1, 1, 3]),
        ("<ellipsoid><radii>1 2 3</radii></ellipsoid>", [2, 4, 6]),
    ],
)
def test_primitive_shapes(geometry, extent):
    sdf = sdf_world(f'<model name="m"><link name="l"><visual name="v"><geometry>{geometry}</geometry></visual></link></model>')
    points = gazebo_kit.sdf_to_model(sdf, "m")["points"]
    np.testing.assert_allclose(np.ptp(points, axis=0), extent, rtol=0.02)


def test_unsupported_shape_warns_and_empty_body_raises():
    sdf = sdf_world(
        '<model name="ground"><link name="l"><visual name="v"><geometry><plane><size>10 10</size></plane></geometry></visual></link></model>'
    )
    with pytest.warns(UserWarning, match="plane"):
        with pytest.raises(ValueError, match="no supported"):
            gazebo_kit.sdf_to_model(sdf, "ground")


def test_unknown_names():
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR))
    with pytest.raises(ValueError, match="No top-level model"):
        world.body_geometry("truck")
    with pytest.raises(ValueError, match="no link"):
        world.body_geometry("car::door")
    with pytest.raises(ValueError, match="nested"):
        world.body_geometry("car::sub::link")


@pytest.fixture
def model_folder(tmp_path):
    """models/van/ with model.config, model.sdf and an STL mesh"""
    van = tmp_path / "models" / "van"
    (van / "meshes").mkdir(parents=True)
    trimesh.creation.box(extents=(1, 1, 1)).export(van / "meshes" / "body.stl")
    (van / "model.config").write_text(
        '<?xml version="1.0"?><model><name>van</name><sdf version="1.6">old.sdf</sdf>'
        '<sdf version="1.10">van.sdf</sdf></model>'
    )
    (van / "van.sdf").write_text(
        textwrap.dedent(
            """\
            <?xml version="1.0"?>
            <sdf version="1.10"><model name="van">
              <pose>100 100 0 0 0 0</pose>
              <link name="chassis">
                <visual name="v"><geometry><mesh>
                  <uri>model://van/meshes/body.stl</uri><scale>4 2 2</scale>
                </mesh></geometry></visual>
              </link>
            </model></sdf>
            """
        )
    )
    return tmp_path


def test_include_with_model_uri(model_folder, monkeypatch):
    monkeypatch.setenv("GZ_SIM_RESOURCE_PATH", str(model_folder / "models"))
    world_file = model_folder / "world.sdf"
    world_file.write_text(
        sdf_world(
            "<include><uri>model://van</uri><name>van_1</name><pose>5 0 0 0 0 0</pose></include>"
            "<include><uri>model://van</uri><name>van_2</name></include>"
        )
    )
    world = gazebo_kit.SdfWorld(world_file)
    assert sorted(world.models) == ["van_1", "van_2"]
    # The include's pose overrides the model's own pose; without one it is kept.
    np.testing.assert_allclose(world.body_pose("van_1")[:3, 3], [5, 0, 0])
    np.testing.assert_allclose(world.body_pose("van_2")[:3, 3], [100, 100, 0])
    points = gazebo_kit.sdf_to_model(world, "van_1")["points"]
    np.testing.assert_allclose(np.ptp(points, axis=0), [4, 2, 2])


def test_relative_mesh_path_and_resource_paths_argument(model_folder):
    sdf = sdf_world(
        '<model name="m"><link name="l"><visual name="v"><geometry><mesh>'
        "<uri>van/meshes/body.stl</uri></mesh></geometry></visual></link></model>"
    )
    world_file = model_folder / "models" / "w.sdf"
    world_file.write_text(sdf)
    assert len(gazebo_kit.sdf_to_model(world_file, "m")["cells"]) == 12

    include = model_folder / "w2.sdf"
    include.write_text(sdf_world("<include><uri>model://van</uri></include>"))
    with pytest.raises(FileNotFoundError, match="GZ_SIM_RESOURCE_PATH"):
        gazebo_kit.SdfWorld(include)
    world = gazebo_kit.SdfWorld(include, resource_paths=[model_folder / "models"])
    assert "van" in world.models


def test_fuel_cache_resolution(tmp_path, monkeypatch):
    monkeypatch.setenv("GZ_FUEL_CACHE_PATH", str(tmp_path))
    for version in ("1", "3"):
        (tmp_path / "fuel.gazebosim.org" / "openrobotics" / "models" / "truck" / version).mkdir(parents=True)
    path = gazebo_kit._fuel_cache_path("https://fuel.gazebosim.org/1.0/OpenRobotics/models/Truck")
    assert path.name == "3"
    path = gazebo_kit._fuel_cache_path("https://fuel.gazebosim.org/1.0/OpenRobotics/models/Truck/1/files/meshes/a.dae")
    assert path.parts[-4:] == ("truck", "1", "meshes", "a.dae")
    with pytest.raises(FileNotFoundError, match="Fuel cache"):
        gazebo_kit._resolve_uri("https://fuel.gazebosim.org/1.0/x/models/none", tmp_path)


def test_canonical_offset():
    sdf = BOX_CAR.replace('<model name="car">', '<model name="car" canonical_link="wheel">')
    world = gazebo_kit.SdfWorld(sdf_world(sdf))
    link, offset = world.canonical_offset("car")
    assert link == "car::wheel"
    np.testing.assert_allclose(offset @ world.models["car"].link_pose("wheel"), np.eye(4), atol=1e-12)
    assert world.canonical_offset("car::body") == ("car::body", None)
    # Without the attribute, the first link is canonical.
    assert gazebo_kit.SdfWorld(sdf_world(BOX_CAR)).canonical_offset("car")[0] == "car::body"


# =============================================================================
# Scene
# =============================================================================


def test_scene_matches_sdf_world_points(tx_rx):
    """With the SDF poses as the pose source, the mesh lands where Gazebo puts it"""
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR))
    source = StaticSource({"car": world.body_pose("car"), "car::wheel": world.body_pose("car::wheel")})
    scene = gazebo_kit.GazeboScene(world, pose_source=source)
    scene.add_target("car", permittivity="PEC")
    scene.add_target("car::wheel")
    targets = scene.targets_from_snapshot(scene.capture(0.0))
    assert targets[0]["permittivity"] == "PEC"

    radar = Radar(tx_rx[0], tx_rx[1])
    state = get_scene_state(targets, radar, 0.0)
    car_local = gazebo_kit.sdf_to_model(world, "car")["points"]
    wheel_local = gazebo_kit.sdf_to_model(world, "car::wheel")["points"]
    expected = np.vstack(
        [transform(car_local, world.body_pose("car")), transform(wheel_local, world.body_pose("car::wheel"))]
    )
    np.testing.assert_allclose(state["targets"]["points"], expected, atol=1e-4)


def test_scene_finite_differences_and_mount(tx_rx):
    del tx_rx
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR))

    def moving(t):
        pose = world.body_pose("car").copy()
        pose[:3, 3] += [5.0 * t, 0, 0]
        return pose

    source = StaticSource({"car": moving})
    scene = gazebo_kit.GazeboScene(world, pose_source=source)
    scene.add_target("car")
    scene.set_radar_mount("car", offset_location=(2, 0, 0))
    scene.prepare()
    assert source.prepared == ["car"]
    scene.capture(0.0)
    snapshot = scene.capture(0.1)
    np.testing.assert_allclose(snapshot["targets"][0][2], [5, 0, 0], atol=1e-9)
    radar = scene.radar_motion(snapshot)
    expected = transform(np.array([[2.0, 0, 0]]), moving(0.1))[0]
    np.testing.assert_allclose(radar["location"], expected, atol=1e-9)
    with pytest.raises(ValueError):
        scene.set_radar_mount("bus")


# =============================================================================
# In-process pose source with a fake gz.sim
# =============================================================================


class FakeVec:
    def __init__(self, values):
        self._v = [float(v) for v in values]

    def x(self):
        return self._v[0]

    def y(self):
        return self._v[1]

    def z(self):
        return self._v[2]


class FakeQuat(FakeVec):
    def w(self):
        return self._v[3]


class FakePose:
    def __init__(self, location, quat_xyzw):
        self._pos, self._rot = FakeVec(location), FakeQuat(quat_xyzw)

    def pos(self):
        return self._pos

    def rot(self):
        return self._rot


def fake_gz_sim(link_states, enabled):
    """A stand-in for gz.sim with World / Model / Link over a dict of link states"""

    class Link:
        def __init__(self, entity):
            self.name = entity

        def world_pose(self, ecm):
            del ecm
            location, quat, _, _ = link_states[self.name]
            return FakePose(location, quat)

        def world_linear_velocity(self, ecm):
            del ecm
            velocity = link_states[self.name][2]
            return None if velocity is None else FakeVec(velocity)

        def world_angular_velocity(self, ecm):
            del ecm
            omega = link_states[self.name][3]
            return None if omega is None else FakeVec(omega)

        def enable_velocity_checks(self, ecm, value):
            del ecm
            enabled.append((self.name, value))

    class Model:
        def __init__(self, entity):
            self.name = entity

        def link_by_name(self, ecm, name):
            del ecm
            scoped = f"{self.name}::{name}"
            return scoped if scoped in link_states else 0

    class World:
        def __init__(self, entity):
            self.entity = entity

        def model_by_name(self, ecm, name):
            del ecm
            return name if any(k.startswith(name + "::") for k in link_states) else 0

    return SimpleNamespace(World=World, Model=Model, Link=Link, world_entity=lambda ecm: 1)


def test_gz_sim_source_moves_canonical_link_to_model_frame(monkeypatch):
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR))
    # The canonical link "body" sits 0.5 m ahead of the model origin. Turn the
    # car about z at 1 rad/s while the link moves at 2 m/s along x.
    link_location = np.array([10.5, -2.0, 0.5])
    link_states = {
        "car::body": (link_location, np.array([0, 0, 0, 1.0]), [2.0, 0, 0], [0, 0, 1.0]),
        "car::wheel": ([0, 0, 0], [0, 0, 0, 1.0], None, None),
    }
    enabled = []
    fake = fake_gz_sim(link_states, enabled)
    monkeypatch.setattr(gazebo_kit, "import_gz_module", lambda name="sim": fake)

    source = gazebo_kit.GzSimPoseSource(world)
    source.prepare(["car", "car::wheel"])
    source.pre_update("ecm")
    source.pre_update("ecm")
    assert enabled == [("car::body", True), ("car::wheel", True)]

    source.post_update("ecm")
    locations, _, velocities, omegas = source.get_states(["car", "car::wheel"], 0.0)
    np.testing.assert_allclose(locations[0], link_location - [0.5, 0, 0])
    # v_model = v_link + w x (p_model - p_link) = (2, 0, 0) + (0, 0, 1) x (-0.5, 0, 0)
    np.testing.assert_allclose(velocities[0], [2.0, -0.5, 0])
    np.testing.assert_allclose(omegas[0], [0, 0, 1.0])
    assert np.all(np.isnan(velocities[1]))


def test_fixture_drives_sensor(monkeypatch, tx_rx):
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR))
    state = {"x": 10.5}
    link_states = {}

    def refresh():
        link_states["car::body"] = ([state["x"], -2.0, 0.5], [0, 0, 0, 1.0], [5.0, 0, 0], [0, 0, 0])
        link_states["car::wheel"] = ([0, 0, 0], [0, 0, 0, 1.0], None, None)

    refresh()
    fake = fake_gz_sim(link_states, [])
    monkeypatch.setattr(gazebo_kit, "import_gz_module", lambda name="sim": fake)

    class FakeFixture:
        def __init__(self):
            self.pre, self.post = [], []

        def on_pre_update(self, callback):
            self.pre.append(callback)

        def on_post_update(self, callback):
            self.post.append(callback)

        def step(self, sim_time, paused=False):
            info = SimpleNamespace(sim_time=datetime.timedelta(seconds=sim_time), paused=paused)
            for callback in self.pre:
                callback(info, "ecm")
            for callback in self.post:
                callback(info, "ecm")

    calls = []

    def fake_sim(radar, targets, device, **kwargs):
        del device, kwargs
        calls.append(targets[0]["speed"])
        return {"baseband": np.zeros(1), "noise": None, "timestamp": radar.time_prop["timestamp"]}

    scene = gazebo_kit.GazeboScene(world)
    scene.add_target("car")
    scene.set_radar_mount("car::wheel")
    sensor = gazebo_kit.GazeboRadarSensor(tx_rx[0], tx_rx[1], scene, frame_period=0.1, simulator=fake_sim)
    recorder = gazebo_kit.GazeboTrajectoryRecorder(scene)
    fixture = FakeFixture()
    sensor.attach(fixture)
    recorder.attach(fixture)

    fixture.step(0.0, paused=True)  # paused steps are ignored
    for step in range(1, 31):
        state["x"] += 5.0 / 100
        refresh()
        fixture.step(step / 100)
    np.testing.assert_allclose([f["time"] for f in sensor.frames], [0.01, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(calls[0], (5.0, 0, 0))
    assert len(recorder.times) == 30
    assert np.isclose(sensor.sim_time, 0.3)


def test_callback_errors_are_stored(monkeypatch, tx_rx):
    """An exception in a Gazebo callback is kept and raised by check(), not propagated"""
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR))
    monkeypatch.setattr(gazebo_kit, "import_gz_module", lambda name="sim": fake_gz_sim({}, []))
    scene = gazebo_kit.GazeboScene(world)
    scene.add_target("car")
    scene.set_radar_mount("car")
    sensor = gazebo_kit.GazeboRadarSensor(tx_rx[0], tx_rx[1], scene, frame_period=0.1)
    callbacks = {}
    fixture = SimpleNamespace(
        on_pre_update=lambda cb: callbacks.setdefault("pre", cb),
        on_post_update=lambda cb: callbacks.setdefault("post", cb),
    )
    sensor.attach(fixture)
    info = SimpleNamespace(sim_time=datetime.timedelta(seconds=0.001), paused=False)
    callbacks["pre"](info, "ecm")  # the fake world has no model "car"
    callbacks["post"](info, "ecm")
    with pytest.raises(RuntimeError, match="Gazebo callback") as raised:
        sensor.check()
    assert "no model 'car'" in str(raised.value.__cause__)


def test_attach_fixture_requires_in_process_source(tx_rx):
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR))
    scene = gazebo_kit.GazeboScene(world, pose_source=StaticSource({}))
    sensor = gazebo_kit.GazeboRadarSensor(tx_rx[0], tx_rx[1], scene, frame_period=0.1)
    with pytest.raises(TypeError):
        sensor.attach(object())


# =============================================================================
# Transport pose source with fake messages
# =============================================================================


def pose_msg(name, location, quat_xyzw=(0, 0, 0, 1)):
    return SimpleNamespace(
        name=name,
        position=SimpleNamespace(x=location[0], y=location[1], z=location[2]),
        orientation=SimpleNamespace(x=quat_xyzw[0], y=quat_xyzw[1], z=quat_xyzw[2], w=quat_xyzw[3]),
    )


def pose_v(sim_time, poses):
    sec = int(sim_time)
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nsec=int(round((sim_time - sec) * 1e9)))),
        pose=poses,
    )


def test_transport_source_and_poll(monkeypatch, tx_rx):
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR))
    source = gazebo_kit.GzTransportPoseSource(world.world_name)
    assert source.topic == "/world/test/pose/info"
    monkeypatch.setattr(source, "start", lambda: None)

    with pytest.raises(ValueError, match="whole models"):
        source.prepare(["car::body"])

    scene = gazebo_kit.GazeboScene(world, pose_source=source)
    scene.add_target("car")
    scene.set_radar_mount("car")

    with pytest.raises(RuntimeError, match="No message"):
        scene.capture(0.0)

    calls = []

    def fake_sim(radar, targets, device, **kwargs):
        del radar, device, kwargs
        calls.append(targets[0]["location"])
        return {"baseband": np.zeros(1), "noise": None, "timestamp": None}

    sensor = gazebo_kit.GazeboRadarSensor(tx_rx[0], tx_rx[1], scene, frame_period=0.1, simulator=fake_sim)
    recorder = gazebo_kit.GazeboTrajectoryRecorder(scene)
    sensor.attach()
    recorder.attach()
    assert sensor.poll() is None

    for step in range(0, 25):
        t = step * 0.01
        # A link sharing the model's name later in the message must not win.
        source.on_message(pose_v(t, [pose_msg("car", (10 + 5 * t, 0, 0)), pose_msg("car", (0, 0, 0))]))
        sensor.poll()
    np.testing.assert_allclose([f["time"] for f in sensor.frames], [0.0, 0.1, 0.2], atol=1e-9)
    np.testing.assert_allclose(calls[2][0], 11.0)
    assert len(recorder.times) == 25
    np.testing.assert_allclose(recorder.snapshots[-1]["targets"][0][2], [5, 0, 0], atol=1e-6)

    recorder.close()
    source.on_message(pose_v(0.5, [pose_msg("car", (12.5, 0, 0))]))
    assert len(recorder.times) == 25

    source.on_message(pose_v(0.6, [pose_msg("bus", (0, 0, 0))]))
    with pytest.raises(RuntimeError, match="'car' is not"):
        scene.capture(0.6)


# =============================================================================
# Offline vs online, and module hygiene
# =============================================================================


def test_offline_matches_online_for_linear_motion(tx_rx):
    """For constant velocity, per-sample interpolation equals linear extrapolation"""
    world = gazebo_kit.SdfWorld(sdf_world(BOX_CAR + '<model name="ego"><static>true</static><link name="l"/></model>'))

    def car(t):
        pose = np.eye(4)
        pose[:3, 3] = [10 + 5 * t, 1, 0]
        return pose

    def make_scene():
        source = StaticSource({"car::body": car, "ego": np.eye(4)})
        scene = gazebo_kit.GazeboScene(world, pose_source=source)
        scene.add_target("car::body")
        scene.set_radar_mount("ego")
        return scene

    frame_time = 0.5
    online_scene = make_scene()
    online_scene.capture(frame_time - 0.01)
    sensor = gazebo_kit.GazeboRadarSensor(tx_rx[0], tx_rx[1], online_scene, frame_period=1.0, device="cpu")
    online = sensor.simulate_frame(frame_time)

    recorder = gazebo_kit.GazeboTrajectoryRecorder(make_scene())
    for step in range(0, 101):
        recorder.record(step / 100.0)
    radar, targets = recorder.to_simulation(*tx_rx, frame_time=frame_time)

    from radarsimpy import sim_radar  # pylint: disable=import-outside-toplevel

    offline = sim_radar(radar, targets, device="cpu")
    peak = np.max(np.abs(online["baseband"]))
    assert peak > 0
    np.testing.assert_allclose(offline["baseband"], online["baseband"], atol=1e-3 * peak)


def test_import_without_gz_is_lazy():
    with open(gazebo_kit.__file__, encoding="utf-8") as file:
        source = file.read()
    top_level = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert not any(" gz" in line or "trimesh" in line for line in top_level)


def test_import_gz_module_errors():
    with pytest.raises(ValueError):
        gazebo_kit.import_gz_module("physics")
    if importlib.util.find_spec("gz") is None:
        with pytest.raises(ImportError, match="Gazebo"):
            gazebo_kit.import_gz_module("sim")


# =============================================================================
# Real Gazebo (skipped without gz.sim)
# =============================================================================


def _gz_sim():
    try:
        return gazebo_kit.import_gz_module("sim")
    except ImportError:
        pytest.skip("Gazebo Sim Python bindings are not installed")
        return None


MOVING_BOX_WORLD = """<?xml version="1.0"?>
<sdf version="1.10">
  <world name="moving">
    <physics name="1ms" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>0</real_time_factor></physics>
    <gravity>0 0 0</gravity>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <model name="ego">
      <static>true</static>
      <link name="base"><visual name="v"><geometry><box><size>0.1 0.1 0.1</size></box></geometry></visual></link>
    </model>
    <model name="box">
      <pose>10 0 0 0 0 0</pose>
      <link name="body">
        <inertial><mass>1</mass></inertial>
        <collision name="c"><geometry><box><size>1 1 1</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>1 1 1</size></box></geometry></visual>
      </link>
      <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
        <initial_linear>-5 0 0</initial_linear>
      </plugin>
    </model>
  </world>
</sdf>
"""


def test_gazebo_in_process(tmp_path, tx_rx):
    gz_sim = _gz_sim()
    world_file = tmp_path / "moving.sdf"
    world_file.write_text(MOVING_BOX_WORLD)

    scene = gazebo_kit.GazeboScene(world_file)
    scene.add_target("box")
    scene.set_radar_mount("ego")
    recorder = gazebo_kit.GazeboTrajectoryRecorder(scene)

    fixture = gz_sim.TestFixture(str(world_file))
    recorder.attach(fixture)
    fixture.finalize()
    fixture.server().run(True, 200, False)
    recorder.check()

    assert len(recorder.times) > 100
    assert np.isclose(recorder.times[-1], 0.2, atol=2e-3)
    location, _, velocity, _ = recorder.snapshots[-1]["targets"][0]
    np.testing.assert_allclose(velocity, [-5, 0, 0], atol=1e-3)
    np.testing.assert_allclose(location[0], 10 - 5 * recorder.times[-1], atol=0.02)

    radar, targets = recorder.to_simulation(*tx_rx, frame_time=0.1)
    assert targets[0]["location"][0].shape == radar.time_prop["timestamp_shape"]
