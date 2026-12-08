Gazebo Sim Scenes (SDFormat)
============================

:mod:`radarsimpy.gazebo_kit` simulates raw radar baseband for scenes running in
`Gazebo Sim <https://gazebosim.org>`_. Models and links of the SDF world become
ordinary RadarSimPy mesh targets, and a model or link carries the radar.
Gazebo's physics moves the scene; RadarSimPy computes the radar signal.

It works the same way as :doc:`isaac_sim`: the sensor, the recorder and the
frame results are shared between the two.


Setup
-----

Gazebo Jetty's Python bindings on Ubuntu 24.04 are built for the system
Python 3.12, so you need the RadarSimPy module built for Python 3.12 on Linux
x86_64.

**Recommended: the radarsimgz example project.** The `radarsimgz repository
<https://github.com/radarsimx/radarsimgz>`_ has SDF worlds, four demos
(online, offline, highway traffic and live transport) and a step-by-step
README:

.. code-block:: bash

    sudo apt-get install gz-jetty                 # from packages.osrfoundation.org
    git clone https://github.com/radarsimx/radarsimgz.git
    cd radarsimgz
    uv venv --system-site-packages && uv sync
    uv run python scripts/setup_radarsimpy.py /path/to/radarsimpy
    uv run python demos/online_moving_vehicle.py

**Your own environment.** Copy the ``radarsimpy/`` folder next to your script,
as in :doc:`installation`, and use a Python that can import ``gz.sim`` (the
system Python, or a virtual environment with ``--system-site-packages``).
Reading SDF geometry needs only ``trimesh``; ``gz`` is imported only when a
simulation is attached.


Two ways to connect
-------------------

**In-process** (default). The Gazebo server runs inside Python through
``gz.sim.TestFixture``. A pre-update callback enables Gazebo's link velocity
components, and a post-update callback captures the scene. The server waits
while a radar frame is simulated, so no frame is lost and velocities are exact.

**Transport.** :class:`~radarsimpy.gazebo_kit.GzTransportPoseSource` subscribes
to ``/world/<world>/pose/info`` of a ``gz sim`` started elsewhere (a launch
file, a ROS 2 stack). Velocities are finite-differenced between captures, only
whole models can be targets, and frames are skipped when ``sim_radar`` is
slower than the frame period.


Online: one simulation per radar frame
--------------------------------------

.. code-block:: python

    from gz.sim import TestFixture
    from radarsimpy.gazebo_kit import GazeboScene, GazeboRadarSensor

    scene = GazeboScene("worlds/highway.sdf")       # geometry from the SDF file
    scene.add_target("pickup", permittivity="PEC")  # a whole model
    scene.add_target("truck::trailer")              # or one link, "model::link"
    scene.set_radar_mount("ego", offset_location=(2.9, 0, 0.6))

    sensor = GazeboRadarSensor(tx, rx, scene, frame_period=0.1, device="gpu")
    fixture = TestFixture("worlds/highway.sdf")
    sensor.attach(fixture)                          # before finalize()
    fixture.finalize()

    while len(sensor.frames) < 10:
        fixture.server().run(True, 10, False)

    baseband = sensor.frames[-1]["baseband"]

With a running ``gz sim`` instead:

.. code-block:: python

    from radarsimpy.gazebo_kit import GzTransportPoseSource

    scene = GazeboScene("worlds/highway.sdf", pose_source=GzTransportPoseSource("highway"))
    ...
    sensor.attach()                                 # subscribes
    while len(sensor.frames) < 10:
        sensor.poll()                               # simulates when a frame is due


Offline: record, then simulate once
-----------------------------------

.. code-block:: python

    from radarsimpy.gazebo_kit import GazeboTrajectoryRecorder

    recorder = GazeboTrajectoryRecorder(scene)
    recorder.attach(fixture)                        # record every server step
    fixture.finalize()
    fixture.server().run(True, 1100, False)

    radar, targets = recorder.to_simulation(tx, rx, frame_time=[0.1, 0.5, 1.0])
    data = sim_radar(radar, targets)

The recorded states are interpolated at every radar sample time (slerp for
rotations), so motion inside a frame follows the recorded path.


Conventions
-----------

- Gazebo is Z-up and in meters, like RadarSimPy, so no frame conversion is
  applied.
- ``"model"`` merges all links of a top-level model into one rigid target in
  the model frame. Its state is read from the canonical link and moved to the
  model frame. ``"model::link"`` is one link in its own frame. Nested models
  are not supported.
- ``box``, ``sphere``, ``cylinder``, ``capsule``, ``ellipsoid`` and ``mesh``
  geometry is read (``visual`` by default, ``source="collision"`` otherwise).
  ``<scale>`` is applied; ``<submesh>`` is ignored with a warning; planes and
  heightmaps are skipped with a warning.
- Poses may be ``relative_to`` the model or another link of the same model.
- ``<include>`` and ``model://`` URIs are resolved through
  ``GZ_SIM_RESOURCE_PATH`` (or ``resource_paths=``); Fuel URLs through the
  local Fuel cache.
- The radar looks along the +X axis of its mount, after the optional mount
  offset.
- Call ``attach(fixture)`` before ``fixture.finalize()``.
