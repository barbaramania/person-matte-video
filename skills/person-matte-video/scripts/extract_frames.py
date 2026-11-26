"""Video -> numbered PNG frames (lossless), using the ffmpeg bundled with imageio-ffmpeg.

usage: python extract_frames.py input.mp4 out_dir [--fps 30] [--start 0]
Writes out_dir/00000.png, 00001.png, ... and prints the source frame rate: put it into the project config as "fps"
and set "frames": "out_dir/%05d.png".
"""
import argparse, os, re, subprocess
import imageio_ffmpeg

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video")
ap.add_argument("out_dir")
ap.add_argument("--fps", type=float, default=None, help="resample to this frame rate (default: keep)")
ap.add_argument("--start", type=int, default=0, help="first output index")
ap.add_argument("--overwrite", action="store_true", help="delete the numbered PNGs already in out_dir first")
a = ap.parse_args()
FF = imageio_ffmpeg.get_ffmpeg_exe()
os.makedirs(a.out_dir, exist_ok=True)
old = [f for f in os.listdir(a.out_dir) if re.fullmatch(r"\d+\.png", f)]
if old and not a.overwrite:
    raise SystemExit("%s already holds %d frames - use another folder or --overwrite" % (a.out_dir, len(old)))
for f in old:
    os.remove(os.path.join(a.out_dir, f))
info = subprocess.run([FF, "-hide_banner", "-i", a.video], capture_output=True, text=True).stderr
m = re.search(r"(\d+(?:\.\d+)?) fps", info)
cmd = [FF, "-loglevel", "error", "-i", a.video]
if a.fps:
    cmd += ["-vf", "fps=%g" % a.fps]
cmd += ["-start_number", str(a.start), os.path.join(a.out_dir, "%05d.png")]
subprocess.run(cmd, check=True)
print("frames ->", a.out_dir, len([f for f in os.listdir(a.out_dir) if f.endswith(".png")]))
print("source fps:", a.fps or (m.group(1) if m else "unknown"), "-> set \"fps\" in the project config")
