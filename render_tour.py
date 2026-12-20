"""Batch-render equirectangular 360 panoramas from a .blend file, headless.

Run (from the 3d-walker folder):

    blender -b path/to/scene.blend --python render_tour.py -- \
        --out tour/panoramas

By default every camera whose name starts with "pano_" is rendered, and the
output file is named after the camera without that prefix:
    pano_living-room  ->  tour/panoramas/living-room.jpg
    pano_entryway     ->  tour/panoramas/entryway.jpg
so the camera name (minus the prefix) is the scene id / file name used in
tour.json.

Every run also writes each rendered camera's floor position and heading to
tour/cameras.json (merged with what is already there), which the viewer uses
to work out the yaw and distance of every link. To refresh only that file
after moving cameras, without rendering:

    blender -b path/to/scene.blend --python render_tour.py -- --positions-only

Useful options (everything after the lone "--" goes to this script):
    --cameras pano_living-room pano_entryway   render only these
    --prefix pano_                             change the camera-name prefix
    --width 4096 --height 2048                 resolution (keep 2:1)
    --samples 256                              Cycles samples
    --quality 90                               JPEG quality
    --device GPU                               use the GPU (CPU is default)
    --list                                     list cameras and exit (no render)
    --positions-only                           write cameras.json, no render
    --positions-file tour/cameras.json         where to write positions
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="tour/panoramas", help="output folder")
    p.add_argument("--prefix", default="pano_")
    p.add_argument("--cameras", nargs="*", help="camera object names to render")
    p.add_argument("--width", type=int, default=4096)
    p.add_argument("--height", type=int, default=2048)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--quality", type=int, default=90)
    p.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    p.add_argument("--list", action="store_true",
                   help="list cameras in the file and exit without rendering")
    p.add_argument("--positions-only", action="store_true",
                   help="only write camera positions, do not render")
    p.add_argument("--positions-file", default="tour/cameras.json",
                   help="JSON file receiving camera positions and headings")
    return p.parse_args(argv)


def enable_gpu():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue  # backend not available in this build
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type != "CPU"]
        if gpus:
            for d in prefs.devices:
                d.use = d.type != "CPU"
            bpy.context.scene.cycles.device = "GPU"
            print(f"Using GPU backend {kind}: {[d.name for d in gpus]}")
            return
    print("No GPU found, falling back to CPU")


def make_equirectangular(cam):
    cam.data.type = "PANO"
    if hasattr(cam.data, "panorama_type"):          # Blender 4.0+
        cam.data.panorama_type = "EQUIRECTANGULAR"
    else:                                           # Blender 3.x
        cam.data.cycles.panorama_type = "EQUIRECTANGULAR"
    # full sphere
    target = cam.data if hasattr(cam.data, "latitude_min") else cam.data.cycles
    target.latitude_min, target.latitude_max = -1.5707963, 1.5707963
    target.longitude_min, target.longitude_max = -3.1415926, 3.1415926


def scene_id(cam, prefix):
    return cam.name[len(prefix):] if cam.name.startswith(prefix) else cam.name


def write_positions(cams, prefix, path):
    """Merge each camera's position and heading into the positions file.

    position: Blender world coordinates in metres.
    heading:  direction of the panorama's centre (yaw 0), in degrees
              counter-clockwise from +X seen from above (atan2(y, x)).
    """
    path = os.path.abspath(path)
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    scenes = data.setdefault("scenes", {})
    for cam in cams:
        m = cam.matrix_world
        fwd = m.to_3x3() @ Vector((0, 0, -1))   # camera looks down local -Z
        scenes[scene_id(cam, prefix)] = {
            "position": [round(v, 4) for v in m.translation],
            "heading": round(math.degrees(math.atan2(fwd.y, fwd.x)), 3),
        }
    data["scenes"] = dict(sorted(scenes.items()))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(f"Wrote {len(cams)} camera position(s) to {path}")


def main():
    a = parse_args()
    scene = bpy.context.scene

    if a.list:
        print("Cameras in file (* = would be rendered by default):")
        for o in sorted((o for o in bpy.data.objects if o.type == "CAMERA"),
                        key=lambda o: o.name):
            mark = "*" if o.name.startswith(a.prefix) else " "
            kind = o.data.type
            active = "  (active scene camera)" if o == scene.camera else ""
            print(f"  {mark} {o.name}  [{kind}]{active}")
        return
    if a.cameras:
        cams = [bpy.data.objects[n] for n in a.cameras]
    else:
        cams = [o for o in bpy.data.objects
                if o.type == "CAMERA" and o.name.startswith(a.prefix)]
    if not cams:
        sys.exit(f"No cameras found (prefix '{a.prefix}'). Nothing to render.")

    write_positions(cams, a.prefix, a.positions_file)
    if a.positions_only:
        return

    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)

    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y = a.width, a.height
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    r.image_settings.file_format = "JPEG"
    r.image_settings.quality = a.quality
    r.image_settings.color_mode = "RGB"
    r.use_file_extension = True
    if a.samples:
        scene.cycles.samples = a.samples
    scene.cycles.use_denoising = True
    if a.device == "GPU":
        enable_gpu()

    t0 = time.time()
    for cam in cams:
        name = scene_id(cam, a.prefix)
        make_equirectangular(cam)
        scene.camera = cam
        r.filepath = os.path.join(out_dir, name)    # Blender adds ".jpg"
        print(f"--- Rendering {cam.name} -> {r.filepath}.jpg")
        bpy.ops.render.render(write_still=True)
    print(f"Done: {len(cams)} image(s) in {time.time() - t0:.0f}s")


main()
