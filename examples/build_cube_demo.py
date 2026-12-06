"""Minimal self-contained Blender script for testing `colab-blender exec` end-to-end.

Builds a lit beveled cube on a studio backdrop, enables Cycles on GPU (OPTIX -> CUDA)
with GPU OpenImageDenoise, renders `demo_render.png` in the project directory, and
prints `DEMO_OK`.
"""

import os
import bpy


def configure_cycles_gpu(scene: bpy.types.Scene) -> str:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                return f"{backend}:{gpus[0].name}"
        except Exception:
            continue
    scene.cycles.device = "CPU"
    return "CPU"


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    device = configure_cycles_gpu(scene)

    scene.cycles.samples = 32
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True

    scene.render.resolution_x = 640
    scene.render.resolution_y = 360
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Subject cube with bevel
    bpy.ops.mesh.primitive_cube_add(size=1.4, location=(0.0, 0.0, 0.7))
    cube = bpy.context.active_object
    cube.rotation_euler = (0.0, 0.0, 0.6)
    bevel = cube.modifiers.new("Bevel", "BEVEL")
    bevel.width = 0.08
    bevel.segments = 3

    mat = bpy.data.materials.new("CubeMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.16, 0.45, 0.78, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.28
    cube.data.materials.append(mat)

    # Floor plane
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))

    # Key light
    bpy.ops.object.light_add(type="AREA", location=(3.5, -3.0, 4.5))
    key = bpy.context.active_object
    key.data.energy = 350.0
    key.data.size = 2.5
    key.rotation_euler = (0.75, 0.0, 0.85)

    # Camera
    bpy.ops.object.camera_add(location=(3.4, -3.4, 2.3), rotation=(1.12, 0.0, 0.78))
    scene.camera = bpy.context.active_object

    out_path = os.path.abspath("demo_render.png")
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"DEMO_OK device={device} out={out_path}", flush=True)


if __name__ == "__main__":
    main()
