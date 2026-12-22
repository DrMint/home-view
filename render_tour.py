"""Batch-render equirectangular 360 panoramas from a .blend file, headless.

Run (from the 3d-walker folder):

    blender -b path/to/scene.blend --python render_tour.py -- \
        --out tour/panoramas

By default every camera whose name starts with "pano_" is rendered, and the
output file is named after the camera without that prefix:
    pano_living-room  ->  tour/panoramas/living-room.webp
    pano_entryway     ->  tour/panoramas/entryway.webp
so the camera name (minus the prefix) is the scene id / file name used in
tour.json.

Every run also writes tour/cameras.json, which the viewer uses for
navigation:
  - each rendered camera's position, heading and floor height (merged with
    what is already in the file);
  - the links between all pano cameras, found by line of sight: two cameras
    are linked when a corridor of rays between them is clear at several
    heights (so you can walk there, not just see there) and they are at most
    --link-max-distance apart. Glass is seen through. tour.json can add or
    remove links on top of these.
To refresh only that file after moving cameras, without rendering:

    blender -b path/to/scene.blend --python render_tour.py -- --positions-only

Useful options (everything after the lone "--" goes to this script):
    --cameras pano_living-room pano_entryway   render only these
    --prefix pano_                             change the camera-name prefix
    --width 4096 --height 2048                 resolution (keep 2:1)
    --noise-threshold 0                        adaptive sampling noise target;
                                               smaller = cleaner and slower,
                                               0 = Blender chooses
    --samples 1024                             cap on samples per pixel
                                               (0: no cap)
    --denoise-passes RGB_ALBEDO_NORMAL         denoiser guides (default), or
                                               RGB_ALBEDO / RGB
    --dither 2                                 more dither against banding in
                                               8-bit output (file value: 1)
    --time-limit 240                           cap in seconds (0: none)
    --format WEBP                              WEBP (default, lossless at
                                               quality 100), JPEG, PNG, EXR
    --color-depth 16                           bits per channel (PNG: 8/16,
                                               EXR: 16 half / 32 float;
                                               WEBP and JPEG are always 8)
    --quality 100                              WEBP / JPEG quality; WEBP 100
                                               is lossless (default)
    --device GPU                               force GPU or CPU (default: keep
                                               the .blend file's setting)
    --persistent-data                          keep scene data on the GPU between
                                               cameras (off: runs out of memory)
    --hiprt                                    AMD hardware ray tracing: faster
                                               sampling, about 4 GB more memory
    --list                                     list cameras and exit (no render)
    --positions-only                           write cameras.json, no render
    --positions-file tour/cameras.json         where to write positions
    --no-links                                 do not compute links
    --link-max-distance 4                      longest link (metres)
    --link-heights 0.3 0.6 1.0 1.5             ray heights above the floor
    --link-width 0.2                           side offset of the outer rays
    --see-through glass                        material name parts treated
                                               as transparent
"""
import argparse
import json
import math
import os
import re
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
    p.add_argument("--noise-threshold", type=float, default=0.0,
                   help="adaptive sampling threshold, the quality target "
                        "(0 = Blender picks it automatically)")
    p.add_argument("--denoise-passes", default="RGB_ALBEDO_NORMAL",
                   choices=["RGB", "RGB_ALBEDO", "RGB_ALBEDO_NORMAL"],
                   help="denoiser guide passes; more = sharper detail")
    p.add_argument("--dither", type=float, default=None,
                   help="dither intensity against banding in 8-bit output "
                        "(default: keep the file's, 1.0 here)")
    p.add_argument("--samples", type=int, default=1024,
                   help="max samples per pixel, 0 = no cap")
    p.add_argument("--time-limit", type=float, default=240.0,
                   help="max seconds per render, 0 = no limit")
    p.add_argument("--format", choices=["WEBP", "JPEG", "PNG", "EXR"],
                   default="WEBP",
                   help="output format; PNG and EXR are lossless")
    p.add_argument("--color-depth", type=int, default=None,
                   help="bits per channel (default: 16 for PNG and EXR)")
    p.add_argument("--quality", type=int, default=100,
                   help="WEBP / JPEG quality (WEBP 100 = lossless)")
    p.add_argument("--device", choices=["CPU", "GPU"], default=None,
                   help="default: keep the scene's own device setting")
    p.add_argument("--persistent-data", action="store_true",
                   help="keep scene data in GPU memory between cameras")
    p.add_argument("--hiprt", action="store_true",
                   help="use AMD hardware ray tracing (needs more GPU memory)")
    p.add_argument("--list", action="store_true",
                   help="list cameras in the file and exit without rendering")
    p.add_argument("--positions-only", action="store_true",
                   help="only write camera positions, do not render")
    p.add_argument("--positions-file", default="tour/cameras.json",
                   help="JSON file receiving camera positions and headings")
    p.add_argument("--no-links", action="store_true",
                   help="do not compute links by line of sight")
    p.add_argument("--link-max-distance", type=float, default=5.0)
    p.add_argument("--link-heights", type=float, nargs="+",
                   default=[0.3, 0.6, 1.0, 1.5])
    p.add_argument("--link-width", type=float, default=0.2)
    p.add_argument("--see-through", nargs="*", default=["glass"],
                   help="materials whose name contains one of these "
                        "(case-insensitive) do not block links")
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


def limit_gpu_memory(a):
    """Override the settings that make this scene run out of GPU memory.

    Persistent data keeps the previous camera's data on the GPU while the next
    one loads. HIP-RT's ray tracing structures take about 4 GB more than the
    default BVH here. Both changes last for this process only: neither the
    .blend file nor the user preferences are saved.
    """
    bpy.context.scene.render.use_persistent_data = a.persistent_data
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if hasattr(prefs, "use_hiprt"):
        prefs.use_hiprt = a.hiprt
    print(f"Persistent data: {a.persistent_data}, HIP-RT: {a.hiprt}")


def install_timing_handlers():
    """Print when each phase of a render starts, to see where time goes.

    Cycles' time limit only covers sampling, not scene sync, BVH build, kernel
    compilation or denoising. render_stats fires whenever Blender's status
    line changes (sync steps, sample progress, denoising), so the gaps
    between its prints show how long each stretch took.
    """
    h = bpy.app.handlers
    state = {"t0": time.time(), "last": 0.0, "n": 0}

    def stamp(label):
        return f"[{time.time() - state['t0']:7.1f}s] {label}"

    def on_init(*_):
        state["t0"], state["n"] = time.time(), 0
        print(stamp("render_init"))

    def on_pre(*_):
        print(stamp("render_pre (frame setup done)"))

    def on_stats(*_):
        state["n"] += 1
        now = time.time() - state["t0"]
        if now - state["last"] >= 5.0:      # at most one line per 5 s
            state["last"] = now
            print(stamp(f"render_stats update #{state['n']}"))

    def on_post(*_):
        print(stamp(f"render_post ({state['n']} status updates)"))

    def on_complete(*_):
        print(stamp("render_complete (image saved)"))

    for lst, fn in ((h.render_init, on_init), (h.render_pre, on_pre),
                    (h.render_stats, on_stats), (h.render_post, on_post),
                    (h.render_complete, on_complete)):
        lst.append(fn)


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


class LineOfSight:
    """Ray casts through the evaluated scene, ignoring see-through surfaces."""

    def __init__(self, see_through):
        self.scene = bpy.context.scene
        self.depsgraph = bpy.context.evaluated_depsgraph_get()
        self.see_through = [n.lower() for n in see_through]

    def _transparent(self, obj, face):
        if obj.hide_render:
            return True
        ev = obj.evaluated_get(self.depsgraph)
        try:
            slot = ev.data.polygons[face].material_index
            mat = ev.material_slots[slot].material
        except (AttributeError, IndexError):
            return False
        if mat is None:
            return False
        if any(n in mat.name.lower() for n in self.see_through):
            return True
        if mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type in ("BSDF_GLASS", "BSDF_REFRACTION"):
                    return True
                if node.type == "BSDF_PRINCIPLED":
                    for key in ("Transmission Weight", "Transmission"):
                        sock = node.inputs.get(key)
                        if sock and not sock.is_linked and sock.default_value > 0.5:
                            return True
        return False

    def hit(self, origin, direction, distance):
        """First opaque hit (location) along the ray, or None."""
        direction = direction.normalized()
        o, left = origin.copy(), distance
        for _ in range(16):
            ok, loc, _n, face, obj, _m = self.scene.ray_cast(
                self.depsgraph, o, direction, distance=left)
            if not ok:
                return None
            if not self._transparent(obj, face):
                return loc
            left -= (loc - o).length + 1e-3
            if left <= 0:
                return None
            o = loc + direction * 1e-3
        return o

    def clear(self, a, b):
        return self.hit(a, b - a, (b - a).length) is None


def find_links(cams, prefix, floors, los, a):
    """Pairs of scene ids with a walkable line of sight between them.

    For each height, three parallel rays (centre and +-link_width sideways)
    run from one camera's floor spot to the other's; a height passes when at
    least two of them are clear, and the pair is linked when every height
    passes. The side rays stop a doorframe edge or a single chair leg from
    deciding alone; the low heights catch furniture you can see over but not
    walk through.
    """
    links = []
    for i, A in enumerate(cams):
        for B in cams[i + 1:]:
            pa, pb = A.matrix_world.translation, B.matrix_world.translation
            flat = Vector((pb.x - pa.x, pb.y - pa.y, 0))
            if flat.length > a.link_max_distance or flat.length < 1e-6:
                continue
            side = Vector((-flat.y, flat.x, 0)).normalized() * a.link_width
            ok = True
            for h in a.link_heights:
                ra = Vector((pa.x, pa.y, floors[A.name] + h))
                rb = Vector((pb.x, pb.y, floors[B.name] + h))
                clear = sum(los.clear(ra + side * k, rb + side * k) for k in (-1, 0, 1))
                if clear < 2:
                    ok = False
                    break
            if ok:
                links.append(sorted([scene_id(A, prefix), scene_id(B, prefix)]))
    return sorted(links)


def write_positions(cams, all_cams, a):
    """Write camera positions, headings, floors and links to the positions file.

    position: Blender world coordinates in metres.
    heading:  direction of the panorama's centre (yaw 0), in degrees
              counter-clockwise from +X seen from above (atan2(y, x)).
    floor:    z of the first surface below the camera (rugs count).
    links:    recomputed from all pano cameras on every run.
    """
    path = os.path.abspath(a.positions_file)
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    los = LineOfSight(a.see_through)
    floors = {}
    for cam in all_cams:
        p = cam.matrix_world.translation
        hit = los.hit(p, Vector((0, 0, -1)), 10.0)
        floors[cam.name] = hit.z if hit is not None else 0.0
    scenes = data.setdefault("scenes", {})
    for cam in cams:
        m = cam.matrix_world
        fwd = m.to_3x3() @ Vector((0, 0, -1))   # camera looks down local -Z
        scenes[scene_id(cam, a.prefix)] = {
            "position": [round(v, 4) for v in m.translation],
            "heading": round(math.degrees(math.atan2(fwd.y, fwd.x)), 3),
            "floor": round(floors[cam.name], 4),
        }
    data["scenes"] = dict(sorted(scenes.items()))
    if not a.no_links:
        data["links"] = find_links(all_cams, a.prefix, floors, los, a)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        txt = json.dumps(data, indent=2)
        # One link per line.
        txt = re.sub(r'\[\s*("[^"]+"),\s*("[^"]+")\s*\]', r"[\1, \2]", txt)
        f.write(txt + "\n")
    links = "" if a.no_links else f" and {len(data['links'])} link(s)"
    print(f"Wrote {len(cams)} camera position(s){links} to {path}")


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

    all_cams = sorted(
        {o for o in bpy.data.objects
         if o.type == "CAMERA" and o.name.startswith(a.prefix)} | set(cams),
        key=lambda o: o.name)
    write_positions(cams, all_cams, a)
    if a.positions_only:
        return

    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)

    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y = a.width, a.height
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    if a.dither is not None:
        r.dither_intensity = a.dither
    ims = r.image_settings
    ims.file_format = "OPEN_EXR" if a.format == "EXR" else a.format
    ims.color_mode = "RGB"
    if a.format in ("WEBP", "JPEG"):
        ims.quality = a.quality
        ext = "webp" if a.format == "WEBP" else "jpg"
    elif a.format == "PNG":
        ims.color_depth = str(a.color_depth or 16)
        ims.compression = 15    # lossless, only affects file size / speed
        ext = "png"
    else:
        ims.color_depth = str(a.color_depth or 16)
        ims.exr_codec = "ZIP"   # lossless
        ext = "exr"
    r.use_file_extension = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = a.noise_threshold
    # Blender has no "unlimited" (0 is clamped to 1): use its maximum instead.
    scene.cycles.samples = a.samples or 16777216
    scene.cycles.time_limit = a.time_limit
    scene.cycles.use_denoising = True
    # Albedo + normal guide passes let the denoiser keep textures and edges
    # sharp instead of smearing them (the file had colour only).
    scene.cycles.denoising_input_passes = a.denoise_passes
    if a.device == "GPU":
        enable_gpu()
    elif a.device == "CPU":
        scene.cycles.device = "CPU"
    limit_gpu_memory(a)
    print(f"Cycles device: {scene.cycles.device}, samples: {scene.cycles.samples}, "
          f"time limit: {scene.cycles.time_limit}s, "
          f"adaptive: {scene.cycles.use_adaptive_sampling}")
    install_timing_handlers()

    t0 = time.time()
    for cam in cams:
        name = scene_id(cam, a.prefix)
        make_equirectangular(cam)
        scene.camera = cam
        r.filepath = os.path.join(out_dir, name)    # Blender adds the extension
        print(f"--- Rendering {cam.name} -> {r.filepath}.{ext}")
        bpy.ops.render.render(write_still=True)
    print(f"Done: {len(cams)} image(s) in {time.time() - t0:.0f}s")


main()
