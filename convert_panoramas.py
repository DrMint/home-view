"""Convert the lossless WebP master panoramas to the web formats.

Run (from the 3d-walker folder):

    python3 convert_panoramas.py                 # every .webp in tour/panoramas
    python3 convert_panoramas.py --only loggia-1 loggia-2
    python3 convert_panoramas.py --force         # redo files that already exist

For each <name>.webp it writes, next to it:
  <name>.jxl  JPEG XL, `cjxl -q 96 -e 10`.
  <name>.jpg  progressive JPEG, with the quality chosen so the file is as close
              as possible to the size of the .jxl (a fair comparison, and a
              similar download for browsers that cannot show JPEG XL).

Files that already exist are skipped unless --force is given. Needs `magick`
(ImageMagick, with WebP support) and `cjxl` (libjxl) on the PATH.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor


def run(*cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.PIPE)


def encode_jpeg(png, out, quality):
    run("magick", png, "-interlace", "Plane", "-quality", str(quality), out)
    return os.path.getsize(out)


def jpeg_matching_size(png, out, target, lo=60, hi=99):
    """Write `out` with the JPEG quality whose size is closest to `target`."""
    best = None                     # (distance, quality)
    tmp = out + ".tmp.jpg"
    try:
        while lo <= hi:
            q = (lo + hi) // 2
            size = encode_jpeg(png, tmp, q)
            if best is None or abs(size - target) < best[0]:
                best = (abs(size - target), q)
            if size > target:
                hi = q - 1
            else:
                lo = q + 1
        # The search can end one step away from the closest quality: the
        # winner is always among the tried ones, so encode it for real.
        return best[1], encode_jpeg(png, out, best[1])
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def convert(webp, args, tmpdir):
    base = os.path.splitext(webp)[0]
    name = os.path.basename(base)
    jxl, jpg = base + ".jxl", base + ".jpg"
    need_jxl = args.force or not os.path.exists(jxl)
    need_jpg = args.force or not os.path.exists(jpg)
    if not (need_jxl or need_jpg):
        return f"skip {name} (jxl and jpg exist)"
    png = os.path.join(tmpdir, name + ".png")
    run("magick", webp, png)
    notes = []
    if need_jxl:
        run("cjxl", png, jxl, "-q", str(args.jxl_quality),
            "-e", str(args.jxl_effort))
        notes.append(f"jxl {os.path.getsize(jxl) / 1e6:.2f} MB")
    if need_jpg:
        q, size = jpeg_matching_size(png, jpg, os.path.getsize(jxl))
        notes.append(f"jpg q{q} {size / 1e6:.2f} MB")
    os.remove(png)
    return f"ok   {name}: " + ", ".join(notes)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dir", default="tour/panoramas",
                   help="folder holding the .webp masters")
    p.add_argument("--only", nargs="*", help="names to convert (no extension)")
    p.add_argument("--force", action="store_true",
                   help="overwrite existing .jxl and .jpg")
    p.add_argument("--jxl-quality", type=int, default=96)
    p.add_argument("--jxl-effort", type=int, default=10)
    p.add_argument("-j", "--jobs", type=int, default=2,
                   help="images converted at once (cjxl is multithreaded)")
    args = p.parse_args()

    for tool in ("magick", "cjxl"):
        if not shutil.which(tool):
            sys.exit(f"'{tool}' not found on the PATH")
    folder = os.path.abspath(args.dir)
    names = sorted(f for f in os.listdir(folder) if f.endswith(".webp"))
    if args.only:
        wanted = {n.removesuffix(".webp") for n in args.only}
        names = [f for f in names if f.removesuffix(".webp") in wanted]
    if not names:
        sys.exit(f"No matching .webp files in {folder}")

    with tempfile.TemporaryDirectory() as tmpdir, \
            ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(convert, os.path.join(folder, f), args, tmpdir)
                   for f in names]
        failed = 0
        for f, fut in zip(names, futures):
            try:
                print(fut.result(), flush=True)
            except subprocess.CalledProcessError as e:
                failed += 1
                print(f"FAIL {f}: {e.stderr.decode(errors='replace').strip()}")
    sys.exit(1 if failed else 0)


main()
