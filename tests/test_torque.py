import numpy as np
import pytest

from code2image.appearance import sparse_cloud, world_arrays
from code2image.physics import simulate
from code2image.program import parse_program
from code2image.scene import parse_scene


@pytest.fixture
def scene():
    # Local +Z starts along world +X. Inertia about world Z is 0.05 kg*m².
    return parse_scene({
        "fps": 10, "substeps": 2, "frames": 11, "gravity": [0, 0, 0],
        "objects": [
            {"id": "box", "position": [1, 2, 3], "mass": 3, "rotation": [0, 1, 0, 1],
             "gaussians": [{"scale": [0.3, 0.2, 0.1]}]},
            {"id": "ball", "position": [0, 0, 0.1], "gaussians": [{"scale": [0.1] * 3}]},
            {"id": "table", "static": True, "position": [0, 0, -0.1],
             "gaussians": [{"scale": [1, 1, 0.1]}]},
        ],
    })


def test_world_torque_rotates_anisotropic_gaussian_in_place(scene):
    program = parse_program("at(0.11, torque('box', [0, 0, 0.5], 0.125))", scene)
    motion = simulate(scene, program=program)
    assert motion.events == [{"action": "torque", "time": 0.15, "target": "box",
                              "vector": [0, 0, 0.5], "duration": 0.125}]
    np.testing.assert_allclose(motion.velocities[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(motion.angular_velocities[2, 0], [0, 0, 0.5], atol=1e-12)
    np.testing.assert_allclose(motion.angular_velocities[3:, 0, 2], 1.25)

    clouds = [sparse_cloud(obj) for obj in scene.objects]
    _, cov, *_ = world_arrays(clouds, motion.positions[-1], motion.rotations[-1])
    # The box rotates the Gaussian's principal axes without changing its scales.
    assert cov[0, 0, 1] < -0.001
    np.testing.assert_allclose(np.linalg.eigvalsh(cov[0]), [0.05**2, 0.1**2, 0.15**2])


def test_force_at_tracks_rotating_point_with_fixed_world_force(scene):
    program = parse_program("at(0, force_at('box', [0, 6, 0], [0, 0, 0.1], 0.125))", scene)
    motion = simulate(scene, program=program)
    assert motion.events[0]["point"] == [0, 0, 0.1]
    np.testing.assert_allclose(motion.velocities[-1, 0], [0, 0.25, 0], atol=1e-12)
    # The lever arm along world X shrinks as the local point rotates toward +Y.
    angle = spin = 0.0
    for duration in (0.05, 0.05, 0.025):
        spin += 6 * 0.1 * np.cos(angle) * duration / 0.05
        angle += spin * 0.05
    np.testing.assert_allclose(motion.angular_velocities[-1, 0], [0, 0, spin], atol=1e-12)


def test_contact_starts_both_actions_after_release_and_skips_held_ones(scene):
    program = parse_program("""
        hold('box')
        at(0, torque('box', [0, 0, 1], 0.5))
        at(0, force_at('box', [0, 6, 0], [0, 0, 0.1], 0.5))
        on_contact('ball', 'table', 1, release('box'))
        on_contact('table', 'ball', 1, torque('box', [0, 0, 0.5], 0.05))
        on_contact('ball', 'table', 1, force_at('box', [0, 6, 0], [0, 0, 0.1], 0.05))
    """, scene)
    motion = simulate(scene, program=program)
    assert [e["action"] for e in motion.events] == ["hold", "release", "torque", "force_at"]
    assert [e["time"] for e in motion.events] == [0, 0.05, 0.05, 0.05]
    np.testing.assert_allclose(motion.angular_velocities[-1, 0], [0, 0, 1.1], atol=1e-12)
    np.testing.assert_allclose(motion.velocities[-1, 0], [0, 0.1, 0], atol=1e-12)


@pytest.mark.parametrize("action", [
    "torque('table', [0, 0, 1], 0.1)",
    "torque('box', [0, 0, 1], 0)",
    "torque('box', [0, 0, 1e500], 0.1)",
    "force_at('box', [0, 1, 0], 0.1)",
    "force_at('box', [0, 1, 0], [0, 0], 0.1)",
    "force_at('box', [0, 1, 0], [0, 0, False], 0.1)",
    "force_at('box', [0, 1, 0], [0, 0, abs(-1)], 0.1)",
    "force_at('box', [0, 1, 0], [0, 0, 0], 1.1)",
])
def test_invalid_rotational_actions(scene, action):
    with pytest.raises(ValueError, match="program line 1"):
        parse_program(f"at(0, {action})", scene)
