"""End-to-end check of the scripts on a synthetic clip (no real footage).

By default the neural pass is replaced by noisy ground-truth key mattes, so the test runs anywhere in ~1 minute
and checks the logic of every other step. With --model it runs the real BiRefNet pass too (needs rembg + model
download on first use).

usage: python test_pipeline.py [--model] [--keep DIR]
"""
import argparse, json, os, shutil, subprocess, sys, tempfile
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(HERE, "..", "scripts")
ap = argparse.ArgumentParser()
ap.add_argument("--model", action="store_true")
ap.add_argument("--keep", default=None)
a = ap.parse_args()
d = a.keep or tempfile.mkdtemp(prefix="pmv_test_")
MARK = os.path.join(d, ".pmv_test_dir")
if a.keep and os.path.isdir(d) and os.listdir(d) and not os.path.exists(MARK):
    raise SystemExit("--keep %s: folder exists and was not made by this test - pick a new or empty folder" % d)
os.makedirs(d, exist_ok=True)
open(MARK, "w").close()
N = 24


def run(*args):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:])
        raise SystemExit("FAILED: " + " ".join(args))
    return r.stdout


def iou(m, gt):
    a, b = m > 0.5, gt > 127
    return (a & b).sum() / max((a | b).sum(), 1)


ok = []
shutil.rmtree(os.path.join(d, "work"), ignore_errors=True)     # a reused --keep dir must not keep old keys
run(os.path.join(HERE, "make_synthetic.py"), d, str(N))
cfg = os.path.join(d, "project.json")
work = os.path.join(d, "work")

# 1. keys
os.makedirs(os.path.join(work, "keys"), exist_ok=True)
if a.model:
    run(os.path.join(S, "matte_keys.py"), cfg)
else:
    rng = np.random.RandomState(1)
    for i in range(0, N, 3):
        gt = cv2.imread(os.path.join(d, "gt", "%05d.png" % i), 0).astype(np.float32)
        noisy = cv2.GaussianBlur(gt, (0, 0), 1.0) + rng.normal(0, 25, gt.shape) * (cv2.Laplacian(gt, cv2.CV_32F) != 0)
        cv2.imwrite(os.path.join(work, "keys", "%05d.png" % i), np.clip(noisy, 0, 255).astype(np.uint8))
    gt = cv2.imread(os.path.join(d, "gt", "%05d.png" % (N - 1)), 0)
    cv2.imwrite(os.path.join(work, "keys", "%05d.png" % (N - 1)), gt)

# 2. interpolation
run(os.path.join(S, "matte_interp.py"), cfg)
ious = []
for i in range(N):
    m = cv2.imread(os.path.join(work, "matte_raw", "%05d.png" % i), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
    ious.append(iou(m, cv2.imread(os.path.join(d, "gt", "%05d.png" % i), 0)))
print("interp IoU min %.3f mean %.3f" % (min(ious), np.mean(ious)))
sug = json.load(open(os.path.join(work, "interp_suggest.json")))
print("frames suggested for their own key:", sug["frames"])
ok.append(("interp flags fast-arm frames", len(sug["frames"]) > 0))
if not a.model:                                    # simulate running matte_keys on the suggested frames (per_frame)
    for i in sug["frames"]:
        gt = cv2.imread(os.path.join(d, "gt", "%05d.png" % i), 0)
        cv2.imwrite(os.path.join(work, "keys", "%05d.png" % i), cv2.GaussianBlur(gt, (0, 0), 1.0))
else:
    c = json.load(open(cfg)); c["matte"]["per_frame"] = sug["ranges"]; json.dump(c, open(cfg, "w"), indent=1)
    run(os.path.join(S, "matte_keys.py"), cfg)
run(os.path.join(S, "matte_interp.py"), cfg)
ious = []
for i in range(N):
    m = cv2.imread(os.path.join(work, "matte_raw", "%05d.png" % i), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
    ious.append(iou(m, cv2.imread(os.path.join(d, "gt", "%05d.png" % i), 0)))
print("after per-frame keys: IoU min %.3f mean %.3f" % (min(ious), np.mean(ious)))
ok.append(("interpolation IoU >= 0.9 after per-frame keys", min(ious) >= 0.9))
ok.append(("suggestions cleared after fix", len(json.load(open(os.path.join(work, "interp_suggest.json")))["frames"]) == 0))

# 3. refine (shadow veto must not eat the figure)
run(os.path.join(S, "matte_refine.py"), cfg)
m = cv2.imread(os.path.join(work, "matte_refined", "%05d.png" % 5), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
ok.append(("refine keeps the figure (IoU >= 0.85)", iou(m, cv2.imread(os.path.join(d, "gt", "00005.png"), 0)) >= 0.85))
shadow_zone = m[238:250, 262:320]
ok.append(("cast shadow not in matte", float(shadow_zone.max()) < 0.3))

# 4. stabilise: still legs must flicker less
run(os.path.join(S, "matte_stabilize.py"), cfg)
def flick(kind):
    t = 0
    for i in range(1, N):
        p = cv2.imread(os.path.join(work, kind, "%05d.png" % i), cv2.IMREAD_UNCHANGED).astype(np.float32)[180:240, 220:260]
        q = cv2.imread(os.path.join(work, kind, "%05d.png" % (i - 1)), cv2.IMREAD_UNCHANGED).astype(np.float32)[180:240, 220:260]
        t += np.abs(p - q).mean()
    return t
f0, f1 = flick("matte_refined"), flick("matte")
print("leg flicker before %.1f after %.1f" % (f0, f1))
ok.append(("stabilise reduces still-leg flicker", f1 < f0 * 0.8 or f0 < 1))

# 5. roto
roto = {"shapes": [{"name": "patch", "mode": "add", "colour_from": "camera",
                    "keys": {"0": [[300, 200], [320, 200], [320, 215], [300, 215]], str(N - 1): [[310, 200], [330, 200], [330, 215], [310, 215]]}}]}
json.dump(roto, open(os.path.join(d, "roto.json"), "w"))
c = json.load(open(cfg)); c["roto"] = "roto.json"
c["composite"]["shade_regions"] = [{"frames": [0, N], "box": [200, 150, 330, 260], "strength": 0.6, "ramp": [0, 4]}]
c["composite"]["fringe_regions"] = [{"frames": [0, N], "box": [250, 90, 330, 180]}]
json.dump(c, open(cfg, "w"), indent=1)

# 6. composite
run(os.path.join(S, "composite.py"), cfg)
O = cv2.imread(os.path.join(work, "out", "%05d.png" % 10))
painted = cv2.imread(os.path.join(d, "painted.png"))
F = cv2.imread(os.path.join(d, "frames", "00010.png"))
ok.append(("composite: background replaced far from the figure", np.abs(O[20:60, 20:100].astype(int) - painted[20:60, 20:100]).mean() < 3))
ok.append(("composite: figure kept (body)", np.abs(O[120:160, 228:252].astype(int) - F[120:160, 228:252]).mean() < 25))
ok.append(("composite: roto patch forced in", np.abs(O[203:212, 306:318].astype(int) - F[203:212, 306:318]).mean() < 20))

# 7. locate a screenshot (crop + downscale of frame 12)
shot = cv2.resize(O[60:200, 180:340] if False else cv2.imread(os.path.join(work, "out", "00012.png"))[60:200, 180:340], None, fx=0.5, fy=0.5)
cv2.imwrite(os.path.join(d, "shot.png"), shot)
res = run(os.path.join(S, "locate_screenshot.py"), os.path.join(d, "shot.png"), os.path.join(work, "out", "%05d.png"), "0", str(N), "--step", "1", "--top", "3")
first = res.splitlines()[0]
print("locate:", first)
ok.append(("locate finds frame 11-13", any(" frame %d " % g in first for g in (11, 12, 13)) and float(first.split()[1]) > 0.9))

# 8. jitter + sheets + encode
json.dump([{"name": "legs", "box": [220, 180, 260, 240], "frames": [0, N]}], open(os.path.join(d, "regions.json"), "w"))
print(run(os.path.join(S, "jitter.py"), cfg, os.path.join(d, "regions.json"), os.path.join(work, "out")).strip())
run(os.path.join(S, "sheets.py"), "compare", os.path.join(d, "cmp.jpg"), "180", "60", "340", "250", "frames=4,12",
    "dirs=%s,%s" % (os.path.join(d, "frames", "%05d.png"), os.path.join(work, "out", "%05d.png")), "labels=CAMERA,NEW")
run(os.path.join(S, "sheets.py"), "strip", os.path.join(d, "strip.jpg"), "180", "60", "340", "250", "0", str(N), os.path.join(work, "out", "%05d.png"))
run(os.path.join(S, "sheets.py"), "grid", os.path.join(d, "grid.png"), "220", "180", "270", "240", "5", os.path.join(d, "frames", "%05d.png"))
ok.append(("sheets written", all(os.path.exists(os.path.join(d, f)) for f in ("cmp.jpg", "strip.jpg", "grid.png"))))
run(os.path.join(S, "encode.py"), os.path.join(work, "out", "%05d.png"), os.path.join(d, "test"), "--project", cfg, "--profiles", "master,social", "--overwrite")
cap = cv2.VideoCapture(os.path.join(d, "test_social.mp4"))
ok.append(("encode: social file has all frames at the project fps", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N and abs(cap.get(cv2.CAP_PROP_FPS) - 24) < 0.01))
print(run(os.path.join(S, "sheets.py"), "sharp", "-", "228", "100", "252", "170", "frames=10",
          "dirs=%s,%s" % (os.path.join(d, "frames", "%05d.png"), os.path.join(work, "out", "%05d.png")), "labels=CAMERA,NEW").strip())

# 9. awkward inputs: non-ASCII folder, numbering that starts at 100, odd frame size, no 'scenes' in the config
import numpy as _np
u = os.path.join(d, "caf\u00e9 \u6d4b\u8bd5 100%")                  # non-ASCII and a % in the folder name
os.makedirs(os.path.join(u, "f"), exist_ok=True)
for i in range(6):
    im = cv2.imread(os.path.join(d, "frames", "%05d.png" % i))[:269, :479]    # odd size
    cv2.imencode(".png", im)[1].tofile(os.path.join(u, "f", "%05d.png" % (100 + i)))
json.dump({"frames": "f/%05d.png", "fps": 24, "matte": {"key_stride": 5}}, open(os.path.join(u, "p.json"), "w"))
os.makedirs(os.path.join(u, "work", "keys"), exist_ok=True)
for i in (100, 105):
    gt = cv2.imread(os.path.join(d, "gt", "%05d.png" % (i - 100)), 0)[:269, :479]
    cv2.imencode(".png", gt)[1].tofile(os.path.join(u, "work", "keys", "%05d.png" % i))
run(os.path.join(S, "matte_interp.py"), os.path.join(u, "p.json"))
run(os.path.join(S, "matte_stabilize.py"), os.path.join(u, "p.json"))
run(os.path.join(S, "composite.py"), os.path.join(u, "p.json"))
n_out = len([f for f in os.listdir(os.path.join(u, "work", "out"))])
run(os.path.join(S, "encode.py"), os.path.join(u, "work", "out", "%05d.png"), os.path.join(u, "o"), "--project", os.path.join(u, "p.json"), "--overwrite")
ok.append(("non-ASCII path, start 100, odd size, no scenes: all steps run", n_out == 6 and os.path.exists(os.path.join(u, "o_social.mp4"))))

# 9b. audio shorter than the video must not cut the video; a gap in the numbering must stop encode
import imageio_ffmpeg
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.3",
                os.path.join(d, "short.m4a")], check=True)
run(os.path.join(S, "encode.py"), os.path.join(work, "out", "%05d.png"), os.path.join(d, "aud"), "--fps", "24", "--audio", os.path.join(d, "short.m4a"), "--overwrite")
cap = cv2.VideoCapture(os.path.join(d, "aud_social.mp4"))
ok.append(("short audio does not cut the video", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N))
cap.release()
r = subprocess.run([sys.executable, os.path.join(S, "encode.py"), os.path.join(work, "out", "%05d.png"), os.path.join(d, "aud"), "--fps", "24"],
                   capture_output=True, text=True)
ok.append(("encode never silently replaces an existing file", r.returncode != 0 and "already exists" in (r.stdout + r.stderr)))
gapdir = os.path.join(d, "gap"); os.makedirs(gapdir, exist_ok=True)
for i in (0, 1, 3):
    shutil.copy(os.path.join(work, "out", "%05d.png" % i), os.path.join(gapdir, "%05d.png" % i))
r = subprocess.run([sys.executable, os.path.join(S, "encode.py"), os.path.join(gapdir, "%05d.png"), os.path.join(d, "gapv"), "--fps", "24"],
                   capture_output=True, text=True)
ok.append(("encode refuses a gap in the numbering", r.returncode != 0 and "gap" in (r.stdout + r.stderr)))

# 10. every script prints its usage without arguments
for sc in ("matte_keys", "matte_interp", "matte_refine", "matte_stabilize", "roto", "composite", "jitter", "sheets"):
    r = subprocess.run([sys.executable, os.path.join(S, sc + ".py")], capture_output=True, text=True)
    ok.append(("%s prints usage" % sc, "usage" in (r.stdout + r.stderr) and "Traceback" not in r.stderr))

print()
for name, passed in ok:
    print("PASS" if passed else "FAIL", name)
if not a.keep:
    shutil.rmtree(d, ignore_errors=True)
sys.exit(0 if all(p for _, p in ok) else 1)
