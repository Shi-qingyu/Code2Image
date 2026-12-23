"""Render saved poses with Blender 4.2+ or a Python environment containing bpy."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ENGINES = {"workbench": "BLENDER_WORKBENCH", "eevee": "BLENDER_EEVEE_NEXT",
           "cycles": "CYCLES", "target": "CYCLES"}


def render(world_path: Path, mode: str, output: Path, blender: str, samples: int) -> None:
    """Isolate Blender/OpenGL from the main process and reuse the shared MP4 encoder."""
    import numpy as np
    from PIL import Image
    from ..video import video_writer

    if mode not in ENGINES or samples < 1:
        raise ValueError("Expected workbench, eevee, cycles or target and positive samples")
    binary = shutil.which(blender)
    if not binary:
        raise FileNotFoundError(f"Missing Blender or bpy Python executable: {blender}")
    world = json.loads(world_path.read_text(encoding="utf-8"))
    args = [binary]
    if not Path(binary).name.startswith("python"):
        args += ["--background", "--factory-startup", "--python-exit-code", "1", "--python"]
    with TemporaryDirectory(prefix="draft-blender-") as tmp:
        args += [str(Path(__file__).resolve()), "--", str(world_path.resolve()), mode, tmp, str(samples)]
        proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"Blender {mode} failed ({proc.returncode}). "
                               "Workbench and Eevee need a working OpenGL context.\n"
                               + proc.stdout[-1800:].decode(errors="replace"))
        output.parent.mkdir(parents=True, exist_ok=True)
        with video_writer(output, world["width"], world["height"], world["fps"]) as write:
            for i in range(1, world["frames"] + 1):
                with Image.open(Path(tmp) / f"{i:05d}.png") as im:
                    write(np.asarray(im.convert("RGB")))


def _material(item, target):
    import bpy

    mat = bpy.data.materials.new(item["id"])
    mat.use_nodes = True
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    shader = nodes.get("Principled BSDF")
    color = shader.inputs["Base Color"]
    color.default_value = [*((c / 255) ** 2.2 for c in item["color"]), 1]
    if target:
        # Local coordinates move with each object. The target uses its own
        # grain, surface relief and roughness, independently of the drafts.
        wood = item["shape"] == "plane"
        coords = nodes.new("ShaderNodeTexCoord")
        stretch = nodes.new("ShaderNodeVectorMath")
        stretch.operation = "MULTIPLY"
        stretch.inputs[1].default_value = (2, 60, 1) if wood else (42, 42, 42)
        link(coords.outputs["Generated"], stretch.inputs[0])
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 2.5
        link(stretch.outputs[0], noise.inputs["Vector"])
        if wood:
            ramp = nodes.new("ShaderNodeValToRGB")
            dark, light = ramp.color_ramp.elements
            dark.position, dark.color = .25, (.16, .055, .018, 1)
            light.position, light.color = .75, (.53, .28, .12, 1)
            link(noise.outputs["Fac"], ramp.inputs[0])
            link(ramp.outputs[0], color)
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = .17
        bump.inputs["Distance"].default_value = .001 * item["size"][0]
        link(noise.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs[0], shader.inputs["Normal"])
        shader.inputs["Roughness"].default_value = .44 if wood else .32
    return mat


def _render_frames(world, mode, folder, samples):
    import bpy
    from mathutils import Matrix, Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    target = mode == "target"
    scene.render.engine = ENGINES[mode]
    w, h = world["width"], world["height"]
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(folder / "#####")
    scene.frame_start, scene.frame_end, scene.render.fps = 1, world["frames"], world["fps"]
    scene.view_settings.view_transform = "AgX" if target else "Standard"
    if mode == "workbench":
        scene.display.shading.color_type = "OBJECT"
        scene.display.shading.light = "STUDIO"
        scene.display.render_aa = "8"
    elif mode == "eevee":
        scene.eevee.taa_render_samples = 8
    else:
        scene.cycles.samples = samples if target else 4
        scene.cycles.use_denoising = target
        scene.cycles.max_bounces = 6 if target else 2
        scene.render.use_persistent_data = True

    # OpenCV (+Z forward, +Y down) to Blender (-Z forward, +Y up).
    k = world["K"]
    if abs(k[0][0]-k[1][1]) > 1e-5 or k[0][1] != 0:
        raise ValueError("Blender pilot requires square pixels and zero skew")
    bpy.ops.object.camera_add()
    cam = scene.camera = bpy.context.object
    cam.matrix_world = Matrix(world["view"]).inverted() @ Matrix.Diagonal((1, -1, -1, 1))
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.lens = cam.data.sensor_width * k[0][0] / w
    cam.data.shift_x = ((w-1) / 2 - k[0][2]) / w
    cam.data.shift_y = (k[1][2] - (h-1) / 2) / w
    cam.data.clip_start = .001

    world_bg = scene.world = bpy.data.worlds.new("Studio")
    world_bg.color = (.38, .38, .38)
    focus = Vector(next(o for o in world["objects"] if o["shape"] != "plane")["positions"][0])
    scale = (focus - cam.location).length * w / k[0][0]
    lights = [((-.6, -.5, 1.0), 34, (1, 1, 1))]
    if target:
        lights = [((-.65, -.2, .85), 31, (1, .88, .76)), ((.7, .6, .6), 16, (.7, .85, 1))]
    for offset, energy, rgb in lights:
        bpy.ops.object.light_add(type="AREA", location=focus + Vector(offset) * scale)
        lamp = bpy.context.object
        lamp.rotation_euler = (focus - lamp.location).to_track_quat("-Z", "Y").to_euler()
        lamp.data.energy, lamp.data.size, lamp.data.color = energy * scale**2, scale * .68, rgb

    for item in world["objects"]:
        shape, size = item["shape"], item["size"]
        if shape == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=size[0] / 2)
            bpy.ops.object.shade_smooth()
        elif shape == "box":
            bpy.ops.mesh.primitive_cube_add(size=1)
            bpy.context.object.scale = size
        elif shape == "plane":
            bpy.ops.mesh.primitive_plane_add(size=1)
            bpy.context.object.scale = (*size[:2], 1)
        else:
            raise ValueError(f"Unsupported Blender primitive {shape}")
        obj = bpy.context.object
        if mode == "workbench":
            # Keep the ball silhouette legible against the neutral contact plane.
            gray = .14 if shape == "plane" else .75
            obj.color = (gray, gray, gray, 1)
        obj.data.materials.append(_material(item, target))
        obj.rotation_mode = "QUATERNION"
        for i in range(world["frames"]):
            obj.location = item["positions"][i]
            obj.rotation_quaternion = Matrix(item["rotations"][i]).to_quaternion()
            obj.keyframe_insert("location", frame=i+1)
            obj.keyframe_insert("rotation_quaternion", frame=i+1)
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    path, mode, destination, samples = sys.argv[sys.argv.index("--") + 1:]
    _render_frames(json.loads(Path(path).read_text(encoding="utf-8")), mode, Path(destination), int(samples))
