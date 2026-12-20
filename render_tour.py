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

Useful options (everything after the lone "--" goes to this script):
    --cameras pano_living-room pano_entryway   render only these
    --prefix pano_                             change the camera-name prefix
    --width 4096 --height 2048                 resolution (keep 2:1)
    --samples 256                              Cycles samples
    --quality 90                               JPEG quality
    --device GPU                               use the GPU (CPU is default)
    --list                                     list cameras and exit (no render)
"""
import argparse
import os
import sys
import time

import bpy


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
    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)

    if a.cameras:
        cams = [bpy.data.objects[n] for n in a.cameras]
    else:
        cams = [o for o in bpy.data.objects
                if o.type == "CAMERA" and o.name.startswith(a.prefix)]
    if not cams:
        sys.exit(f"No cameras found (prefix '{a.prefix}'). Nothing to render.")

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
        name = cam.name[len(a.prefix):] if cam.name.startswith(a.prefix) else cam.name
        make_equirectangular(cam)
        scene.camera = cam
        r.filepath = os.path.join(out_dir, name)    # Blender adds ".jpg"
        print(f"--- Rendering {cam.name} -> {r.filepath}.jpg")
        bpy.ops.render.render(write_still=True)
    print(f"Done: {len(cams)} image(s) in {time.time() - t0:.0f}s")


main()
