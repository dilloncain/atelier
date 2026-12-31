"""Open a .glb in Blender:  blender --python blender_open_glb.py -- model.glb

Runs inside Blender. Starts from an empty scene, imports the model and shows it with its textures.
"""

import sys

import bpy

path = sys.argv[sys.argv.index("--") + 1]


def open_model():
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            area.spaces.active.shading.type = "MATERIAL"
            region = next(r for r in area.regions if r.type == "WINDOW")
            with bpy.context.temp_override(window=window, area=area, region=region):
                bpy.ops.view3d.view_all()


open_model()
