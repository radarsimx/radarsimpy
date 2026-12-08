Isaac Sim Scenes (OpenUSD)
==========================

:mod:`radarsimpy.isaac_kit` simulates raw radar baseband for scenes running in
NVIDIA Isaac Sim, or for any OpenUSD stage. Prims become ordinary RadarSimPy
mesh targets, and a prim carries the radar. Isaac Sim's physics moves the
scene; RadarSimPy computes the radar signal.

Isaac Sim's own RTX Radar returns processed detections. RadarSimPy returns the
baseband (ADC) samples, so your own signal processing can run on them.


Setup
-----

Isaac Sim 6.x runs Python 3.12, so you need the RadarSimPy module built for
Python 3.12 on Linux x86_64.

**Recommended: the radarsimis example project.** The `radarsimis repository
<https://github.com/radarsimx/radarsimis>`_ is a ready-to-run environment for
Isaac Sim 6.2 with two demos (online and offline). Its README is a step-by-step
tutorial:

.. code-block:: bash

    git clone https://github.com/radarsimx/radarsimis.git
    cd radarsimis
    uv sync                                                  # Isaac Sim 6.2, ~23 GB
    uv run python scripts/setup_radarsimpy.py /path/to/radarsimpy
    OMNI_KIT_ACCEPT_EULA=YES uv run python demos/online_moving_vehicle.py

``setup_radarsimpy.py`` copies the compiled ``radarsimpy/`` folder into the
project, checks that it is the Python 3.12 build and imports
:mod:`radarsimpy.isaac_kit`.

**Your own Isaac Sim environment.** Copy the ``radarsimpy/`` folder next to
your script, as in :doc:`installation`, and install RadarSimPy's dependencies
(``scipy``, ``trimesh``) into the Python that runs Isaac Sim (for example with
``./python.sh -m pip install scipy trimesh`` in a standalone Isaac Sim
install). ``pxr`` comes with Isaac Sim: do **not** install ``usd-core`` there.

**Outside Isaac Sim** (reading USD files, or running the tests):
``pip install usd-core``.


Online: one simulation per radar frame
--------------------------------------

.. code-block:: python

    from radarsimpy.isaac_kit import IsaacScene, IsaacRadarSensor

    scene = IsaacScene()                          # Isaac Sim's current stage
    scene.add_target("/World/car", permittivity="PEC")
    scene.set_radar_mount("/World/ego", offset_location=(2.0, 0, 0.5))

    sensor = IsaacRadarSensor(tx, rx, scene, frame_period=0.1, device="gpu")
    sensor.attach()                               # physics post-step callback

    for _ in range(300):
        simulation_app.update()

    sensor.close()
    baseband = sensor.frames[-1]["baseband"]

Each frame captures the prims' poses and velocities when it is due and calls
:func:`radarsimpy.sim_radar` with them. Motion within the frame is linear,
using the velocities captured at its start. Rigid bodies take their velocities
from the physics engine; other prims are finite-differenced between frames.


Offline: record, then simulate once
-----------------------------------

.. code-block:: python

    from radarsimpy.isaac_kit import TrajectoryRecorder

    recorder = TrajectoryRecorder(scene)
    recorder.attach()                             # record every physics step
    for _ in range(300):
        simulation_app.update()
    recorder.close()

    radar, targets = recorder.to_simulation(tx, rx, frame_time=[0.5, 0.6, 0.7])
    data = sim_radar(radar, targets)

The recorded states are interpolated at every radar sample time (slerp for
rotations), so motion inside a frame follows the recorded path rather than a
straight line.


Conventions
-----------

- Y-up stages and stages whose ``metersPerUnit`` is not 1 are converted to
  RadarSimPy's Z-up, meters frame.
- A prim's world scale (including non-uniform scale and shear) is baked into
  its mesh once, when the target is added. Scale that changes over time is
  not supported.
- The radar looks along the +X axis of its mount prim, after the optional
  mount offset.
- ``Mesh``, ``Cube`` and ``Sphere`` prims are read. Other shapes are skipped
  with a warning; convert them to meshes to include them.
- Invisible prims and prims with a ``guide`` or ``proxy`` purpose are skipped.
- Call ``attach()`` (or :meth:`IsaacScene.prepare`) after registering the
  prims and **before** the simulation starts playing. In Isaac Sim 6.2,
  creating a ``RigidPrim`` view while the simulation runs resets the bodies'
  velocities to zero.
- Each target is one rigid body. Register articulated parts (wheels, rotors)
  as separate targets to give them their own motion.
