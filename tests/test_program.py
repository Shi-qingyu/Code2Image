import json

import numpy as np
import pytest

from code2image.physics import simulate
from code2image.program import parse_program
from code2image.scene import parse_scene


def make_scene(*, height=0.3, gravity=True, restitution=0.8, extra=()):
    return parse_scene({
        "fps": 10, "substeps": 20, "frames": 11,
        "objects": [
            {"id": "ball", "mass": 2, "position": [0, 0, height],
             "gravity": gravity, "friction": 0, "restitution": restitution,
             "gaussians": [{"scale": [0.1] * 3}]},
            {"id": "table", "static": True, "position": [0, 0, -0.1],
             "restitution": 1, "gaussians": [{"scale": [2, 2, 0.1]}]},
            *extra,
        ],
    })


def run(scene, source):
    program = parse_program(source, scene)
    assert program.source == source
    return simulate(scene, program=program)


def test_pass_preserves_baseline():
    scene = make_scene()
    baseline = simulate(scene)
    motion = run(scene, "# no controls\npass\n")
    assert baseline.events == motion.events == []
    assert baseline.contacts == motion.contacts
    for name in ("positions", "rotations", "velocities", "angular_velocities"):
        np.testing.assert_array_equal(getattr(baseline, name), getattr(motion, name))


def test_initial_values_and_timed_impulse_in_world_space():
    scene = make_scene(gravity=False)
    motion = run(scene, """
        initial_angular_velocity('ball', [0, 2, 0])
        initial_velocity('ball', [-0.5, 0, 0])
        at(0.201, impulse('ball', [2, 0, 0]))
    """)
    assert scene.objects[0].initial_velocity == (0, 0, 0)
    assert [e["action"] for e in motion.events] == [
        "initial_angular_velocity", "initial_velocity", "impulse",
    ]
    assert motion.events[-1]["time"] == pytest.approx(0.205)
    np.testing.assert_allclose(motion.angular_velocities[:, 0, 1], 2)
    np.testing.assert_allclose(motion.velocities[:3, 0, 0], -0.5)
    np.testing.assert_allclose(motion.velocities[3:, 0, 0], 0.5)
    assert motion.positions[-1, 0, 0] == pytest.approx(0.5 - 0.205)


def test_force_duration_includes_fraction_of_last_substep():
    motion = run(make_scene(gravity=False), """
        at(0.2, force('ball', [4, 0, 0], 0.1025))
        at(0.2, force('ball', [0, 2, 0], 0.1))
    """)
    assert len(motion.events) == 2
    np.testing.assert_allclose(motion.velocities[2, 0], [0, 0, 0], atol=1e-10)
    np.testing.assert_allclose(motion.velocities[3, 0], [0.2, 0.1, 0], atol=1e-10)
    np.testing.assert_allclose(motion.velocities[-1, 0], [0.205, 0.1, 0], atol=1e-10)
    np.testing.assert_allclose(motion.angular_velocities, 0, atol=1e-10)


def test_hold_defers_velocities_and_restores_gravity_and_collisions():
    scene = make_scene()
    motion = run(scene, """
        hold('ball')
        initial_velocity('ball', [0.1, 0, 0])
        at(0.1, impulse('ball', [0, 0, 2]))
        at(0.2, release('ball'))
    """)
    np.testing.assert_allclose(motion.positions[:3, 0, 2], 0.3)
    np.testing.assert_allclose(motion.velocities[:2, 0], 0)
    np.testing.assert_allclose(motion.velocities[2, 0], [0.1, 0, 0])
    np.testing.assert_allclose(motion.velocities[3, 0, 2], -0.981)
    assert motion.contacts[0]["time"] == pytest.approx(simulate(scene).contacts[0]["time"] + 0.2)
    assert motion.velocities[5, 0, 2] > 0
    assert [e["action"] for e in motion.events] == ["initial_velocity", "hold", "release"]


def test_contact_counts_onsets_once_per_trigger_and_replays():
    scene = make_scene()
    program = parse_program("""
        on_contact('table', 'ball', 2, impulse('ball', [2, 0, 0]))
        on_contact('ball', 'table', 2, force('ball', [0, 2, 0], 0.1))
    """, scene)
    first = simulate(scene, program=program)
    replay = simulate(scene, program=program)
    np.testing.assert_array_equal(first.positions, replay.positions)
    assert json.loads(json.dumps(first.events)) == replay.events
    assert len(first.contacts) >= 3
    onset = first.contacts[1]["time"]
    dt = 1 / (scene.fps * scene.substeps)
    assert [e["action"] for e in first.events] == ["impulse", "force"]
    for event in first.events:
        assert event["target"] == "ball"
        assert event["time"] == pytest.approx(onset + dt)
    assert first.positions[-1, 0, 0] == pytest.approx(1 - onset - dt)
    assert first.velocities[-1, 0, 1] == pytest.approx(0.1)


def test_contact_can_release_a_different_body():
    block = {"id": "block", "position": [1, 0, 5], "gaussians": [{"scale": [0.1] * 3}]}
    scene = make_scene(extra=[block])
    motion = run(scene, "hold('block')\non_contact('ball', 'table', 1, release('block'))")
    hold, release = motion.events
    assert hold["time"] == 0
    assert release["time"] == pytest.approx(motion.contacts[0]["time"] + 0.005)
    assert motion.velocities[-1, 2, 2] == pytest.approx(-9.81 * (1 - release["time"]))


def test_final_sample_contact_has_no_next_substep():
    motion = run(make_scene(height=1.1, gravity=False), """
        initial_velocity('ball', [0, 0, -1])
        on_contact('ball', 'table', 1, impulse('ball', [2, 0, 0]))
    """)
    assert [c["time"] for c in motion.contacts] == [1.0]
    assert [e["action"] for e in motion.events] == ["initial_velocity"]
    assert motion.velocities[-1, 0, 0] == 0


@pytest.mark.parametrize("height, contact_count", [(0.1, 1), (2, 0)])
def test_persistent_or_absent_contact_never_triggers_second_onset(height, contact_count):
    scene = make_scene(height=height, gravity=False, restitution=0)
    motion = run(scene, "on_contact('ball', 'table', 2, impulse('ball', [2, 0, 0]))")
    assert len(motion.contacts) == contact_count
    assert motion.events == []
    np.testing.assert_allclose(motion.velocities, 0, atol=1e-10)


@pytest.mark.parametrize("source", [
    "", "pass\nhold('ball')", "hold('ball')\n" * 65, "#" * 8192 + "\npass",
    "hold('missing')", "hold('table')", "initial_velocity('table',[1,0,0])",
    "initial_velocity('ball', [0, 1])", "initial_velocity('ball', [True, 0, 0])",
    "initial_angular_velocity('ball', [1e500, 0, 0])", "hold('ball')\nhold('ball')",
    "at(0, release('ball'))", "at(-0.1, impulse('ball', [1, 0, 0]))",
    "at(1.01, impulse('ball', [1, 0, 0]))", "at(0, impulse('table', [0, 0, 1]))",
    "at(0, force('ball', [1, 0, 0], 0))", "at(0, force('ball', [1, 0, 0], 2))",
    "on_contact('ball', 'ball', 1, release('ball'))",
    "on_contact('missing', 'table', 1, impulse('ball', [1, 0, 0]))",
    "on_contact('ball', 'table', 0, impulse('ball', [1, 0, 0]))",
    "on_contact('ball', 'table', 1.0, impulse('ball', [1, 0, 0]))",
    "on_contact('ball', 'table', True, impulse('ball', [1, 0, 0]))",
    "import os", "while True: pass", "hold('ball'); pass", "x = hold('ball')",
    "hold(target='ball')", "hold(*['ball'])", "body.hold('ball')", "hold(",
    "at(0, hold('ball'))", "initial_velocity('ball', [0] * 3)",
    "initial_velocity('ball', [1+2,0,0])", "at(0, impulse('ball', [1,0,0], 2))",
])
def test_rejects_invalid_programs(source):
    with pytest.raises(ValueError):
        parse_program(source, make_scene())


def test_nested_python_call_is_never_executed(tmp_path):
    marker = tmp_path / "marker"
    source = f"hold(__import__('pathlib').Path({str(marker)!r}).touch())"
    with pytest.raises(ValueError, match="program line 1"):
        parse_program(source, make_scene())
    assert not marker.exists()
