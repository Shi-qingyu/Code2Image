import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image
import pytest

from code2image.video_edit import primitive_render as renderer
from code2image.video_edit.primitives import open_vessel, rotation


def _part(shape, size, color, offset=(0, 0, 0), angles=(0, 0, 0)):
    return dict(shape=shape, size=size, color=color, offset=offset, rotation=rotation(list(angles)))


def _scene(tmp_path, *objects):
    path = tmp_path / "plate.png"
    Image.new("RGB", (40, 30), (23, 31, 45)).save(path)
    scene = dict(asset_mode="compound", width=160, height=120, fps=12, frames=3, background=str(path),
                 K=[[120., 0., 82.], [0., 120., 56.], [0., 0., 1.]], view=np.eye(4).tolist(),
                 objects=[dict(id="ground", shape="plane"), *objects])
    return scene, dict(bodies={o["id"]: dict(solver="rigid" if o.get("dynamic") else "static")
                               for o in scene["objects"]})


@pytest.mark.parametrize("shape,size,distance", [
    ("sphere", [.6, .6, .6], 2.7),
    ("ellipsoid", [.4, .8, 1.8], 2.1),
    ("box", [.4, .8, 1.8], 2.1),
    ("cylinder", [.4, .4, 1.8], 2.1),
    ("capsule", [.4, .4, 1.8], 2.1),
])
def test_surface_depth_and_parallel_rays(shape, size, distance):
    # The first ray is axial. The second is parallel to the end faces.
    rays = np.array([[[0., 0., 1.], [1., 0., 0.]]])
    center = np.array([0., 0., 3.])
    half = np.asarray(size) / 2
    z = renderer._entry(shape, rays, center, half)
    assert z[0, 0] == pytest.approx(distance)
    assert np.isinf(z[0, 1])
    normal = renderer._normal(shape, rays[0, :1] * z[0, 0] - center, half)
    np.testing.assert_allclose(normal, [[0., 0., -1.]])
    assert np.isinf(renderer._entry(shape, rays[:, :1], center + [1, 0, 0], half)).all()


def test_local_parts_follow_the_body_and_camera(tmp_path):
    cylinder = _part("cylinder", [.3, .3, 1.3], [1, 0, 0], [-.7, 0., 0.], [90, 0, 0])
    capsule = _part("capsule", [.3, .3, 1.3], [0, 1, 0], [.7, 0., 0.], [0, 90, 0])
    scene, program = _scene(tmp_path, dict(id="tool", shape="compound", dynamic=True,
                                          parts=[cylinder, capsule]))
    scene["view"][0][3] = -.5
    image = renderer._Renderer(scene, program).draw(
        dict(tool__pos=np.array([.5, 0., 3.]), tool__rot=np.array(rotation([0, 0, 90]))))
    # The parent turns the red cylinder horizontal above a vertical green capsule.
    assert image[28, 62, 0] > 128 and image[28, 102, 0] > 128
    assert image[64, 82, 1] > 128 and image[104, 82, 1] > 128
    assert tuple(image[56, 82]) == (23, 31, 45)
    assert tuple(image[84, 98]) == (23, 31, 45)


def test_nearest_surface_wins_across_bodies(tmp_path):
    # The sphere's center is farther away but its surface protrudes through
    # the plate. A painter's algorithm would hide either it or the plate.
    red = _part("sphere", [1.6]*3, [1, 0, 0])
    blue = _part("box", [2., 2., .1], [0, 0, 1])
    scene, program = _scene(tmp_path, dict(id="plate", shape="box", parts=[blue]),
                            dict(id="ball", shape="sphere", dynamic=True, parts=[red]))
    scene["asset_mode"] = "primitive"
    draw = renderer._Renderer(scene, program).draw
    pose = dict(plate__pos=np.array([0., 0., 2.5]), plate__rot=np.eye(3),
                ball__pos=np.array([0., 0., 3.]), ball__rot=np.eye(3))
    image = draw(pose)
    assert image[56, 82, 0] > 160
    assert image[56, 112, 2] > 160
    assert not np.array_equal(image[56, 82], image[56, 60])
    hidden = draw(dict(pose, ball__pos=np.array([0., 0., -2.])))
    assert hidden[56, 82, 2] > 160
    # Layout and depth must be rebuilt after a fixed object is removed.
    clear = draw(dict(ball__present=False, plate__present=False))
    assert np.all(clear == [23, 31, 45])


def test_compound_depth_does_not_depend_on_part_order(tmp_path):
    near = _part("box", [.3, .3, .3], [1, 0, 0], [0, 0, -.4])
    far = _part("box", [1., 1., .3], [0, 1, 0], [0, 0, .4])
    pose = dict(tool__pos=np.array([0., 0., 3.]), tool__rot=np.eye(3))
    for parts in ([near, far], [far, near]):
        scene, program = _scene(tmp_path, dict(id="tool", shape="compound", dynamic=True, parts=parts))
        image = renderer._Renderer(scene, program).draw(pose)
        assert image[56, 82, 0] > 160 and image[56, 94, 1] > 160


def test_render_clip_reads_saved_motion_and_presence(tmp_path):
    part = _part("ellipsoid", [.6, .8, .4], [1, 0, 0])
    scene, program = _scene(tmp_path, dict(id="fruit", shape="ellipsoid", parts=[part], dynamic=True))
    motion = tmp_path / "states"
    motion.mkdir()
    for i, x in enumerate([-.6, .6]):
        np.savez(motion / f"{i:05d}.npz", fruit__pos=[x, 0., 3.], fruit__rot=np.eye(3), fruit__present=True)
    np.savez(motion / "00002.npz", fruit__present=False)
    path = renderer.render(scene, program, tmp_path / "case", motion)
    assert path == tmp_path / "case/reference.mp4"
    assert imageio_ffmpeg.count_frames_and_secs(path) == (3, .25)
    data = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", path,
                                    "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    images = np.frombuffer(data, dtype=np.uint8).reshape(3, 120, 160, 3)
    assert images[0][56, 58, 0] > 180 and images[0][56, 106, 0] < 50
    assert images[1][56, 58, 0] < 50 and images[1][56, 106, 0] > 180
    assert images[2][..., 0].max() < 50


def _particle_scene(tmp_path, material="elastic", *, extra=()):
    shape = _part("box", [.55, .55, .15], [1., .05, 0.])
    obj = dict(id="soft", shape="box", parts=[shape], position=[0., 0., 3.], dynamic=True)
    scene, program = _scene(tmp_path, obj, *extra)
    program["bodies"]["soft"] = dict(solver="mpm", material=material)
    scene["particle_size"] = .1
    return scene, program


def _state(positions, F=None):
    points = np.asarray(positions, dtype=float)
    gradients = np.broadcast_to(np.eye(3) if F is None else F, (len(points), 3, 3))
    return dict(soft__particles=points, soft__F=gradients)


@pytest.mark.parametrize("material", ["elastic", "plastic", "liquid", "sand"])
def test_mpm_materials_follow_points_across_clip_and_disappear(tmp_path, material):
    scene, program = _particle_scene(tmp_path, material)
    path = tmp_path / "motion"
    path.mkdir()
    points = np.mgrid[-2:3, -2:3, :1].reshape(3, -1).T * .1
    for i, shift in enumerate((-.6, .6)):
        np.savez(path / f"{i:05d}.npz", **_state(points + [shift, 0., 3.]))
    np.savez(path / "00002.npz", soft__present=False)
    video = renderer.render(scene, program, tmp_path, path)
    data = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", video,
                                    "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    frames = np.frombuffer(data, dtype=np.uint8).reshape(3, 120, 160, 3)
    assert frames[0, 56, 58, 0] > 120 and frames[0, 56, 106, 0] < 50
    assert frames[1, 56, 58, 0] < 50 and frames[1, 56, 106, 0] > 120
    assert frames[2, ..., 0].max() < 50


def test_mpm_ellipsoids_use_deformation_gradient_and_camera(tmp_path):
    scene, program = _particle_scene(tmp_path)
    scene["view"][:3] = [[0., -1., 0., 0.], [1., 0., 0., -.2], [0., 0., 1., 0.]]
    draw = renderer._Renderer(scene, program, particle_size=.17).draw
    positions = [[.2, 0., 3.]]
    stretched = draw(_state(positions, np.diag([2., .5, 1.])))
    row, column = np.where(stretched[..., 0] > 80)
    assert np.ptp(row) > 3 * np.ptp(column)
    assert abs(row.mean() - 56) < 1 and abs(column.mean() - 82) < 1
    normal = draw(_state(positions))
    assert not np.array_equal(stretched, normal)
    behind = draw(_state([[.2, 0., -3.]]))
    assert np.all(behind == [23, 31, 45])


def test_mpm_static_occlusion_and_removed_deformable_without_state(tmp_path):
    wall = dict(id="wall", shape="box", parts=[_part("box", [.4, .45, .1], [0, 0, 1])])
    scene, program = _particle_scene(tmp_path, extra=[wall])
    draw = renderer._Renderer(scene, program).draw
    pose = dict(wall__pos=np.array([0., 0., 2.]), wall__rot=np.eye(3))
    for z, channel in ((3., 2), (1., 0)):
        image = draw(dict(pose, **_state([[0., 0., z]])))
        assert image[56, 82, channel] > 150
    assert draw(dict(pose, soft__present=False))[56, 82, 2] > 150


def test_compound_particle_color_binding_follows_ids_at_crossing(tmp_path):
    scene, program = _particle_scene(tmp_path)
    obj = scene["objects"][-1]
    obj.update(shape="compound", rotation=rotation([0, 0, 90]), parts=[
        _part("capsule", [.2, .2, .4], [1, 0, 0], [-.3, 0, 0]),
        _part("cylinder", [.2, .2, .4], [0, 1, 0], [.3, 0, 0])])
    draw = renderer._Renderer(scene, program).draw
    points = np.array([[0., -.3, 3.], [0., .3, 3.]])
    first, second = draw(_state(points)), draw(_state(points[::-1]))
    assert first[44, 82, 0] > 150 and first[68, 82, 1] > 150
    assert second[44, 82, 1] > 150 and second[68, 82, 0] > 150
    with pytest.raises(ValueError, match="particle count"):
        draw(_state(points[:1]))


def test_collapsed_liquid_stays_continuous_while_sand_retains_grains(tmp_path):
    points = np.mgrid[-4:5, -4:5, :1].reshape(3, -1).T * .1 + [0., 0., 3.]
    liquid = renderer._Renderer(*_particle_scene(tmp_path, "liquid")).draw
    sand = renderer._Renderer(*_particle_scene(tmp_path, "sand")).draw
    wet = liquid(_state(points, np.eye(3) * 1.e-6))
    dry = sand(_state(points))
    assert np.all(wet[42:71, 68:97, 0] > 100)
    assert dry[42:71, 68:97, 0].std() > wet[42:71, 68:97, 0].std() + 10
    np.testing.assert_array_equal(dry, sand(_state(points)))


def test_isotropic_fast_path_matches_rotated_rest_spheres(tmp_path):
    draw = renderer._Renderer(*_particle_scene(tmp_path, "liquid")).draw
    points = [[-.45, .10, 3.1], [-.42, .10, 3.11], [.25, .1, 1.9]]
    direct = draw(_state(points, 1.1 * np.eye(3)))
    rotated = draw(_state(points, 1.1 * np.asarray(rotation([20., 45., 60.]))))
    np.testing.assert_allclose(direct, rotated, atol=1)


@pytest.mark.parametrize("shape", ["box", "cylinder"])
def test_fill_surface_stays_behind_thin_vessel_walls_until_spilled(tmp_path, shape):
    parts, cavity = open_vessel(shape, [1., 1., 1.], [0., 0., 1.])
    cup = dict(id="cup", dynamic=True, shape="compound", parts=parts, cavity=cavity)
    scene, program = _particle_scene(tmp_path, "liquid", extra=[cup])
    scene["objects"][1]["fill"] = dict(container="cup")
    draw = renderer._Renderer(scene, program).draw
    # The camera faces the cup's local -Y wall, which is thinner than one
    # particle radius. The same point should remain hidden as the cup moves.
    for offset in (-.25, .25):
        pose = dict(cup__pos=np.array([offset, 0., 3.]), cup__rot=np.array(rotation([90, 0, 0])))
        inside = _state([[offset, 0., 2.57]])
        u = round(82 + 120 * offset / 2.57)
        assert draw(dict(pose, **inside))[56, u, 2] > 150
    splash = _state([[offset, -.6, 2.57]])
    assert draw(dict(pose, **splash))[28, u, 0] > 150
    spilled = _state([[offset, 0., 2.3]])
    assert draw(dict(pose, **spilled))[56, u, 0] > 150
    assert draw(dict(inside, cup__present=False))[56, u, 0] > 150
