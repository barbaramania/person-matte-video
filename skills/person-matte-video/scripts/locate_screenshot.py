"""Find which frame (and where in it) a reviewer's phone screenshot shows.

Reviewers send small cropped screenshots ("the mask jumps here"). Multi-scale template matching against the
rendered frames finds the frame and the box in full-resolution coordinates in seconds - do this first, instead
of guessing the scene by eye. Run a coarse pass (--step 2 over the clip), then a fine pass with --step 1 around the
hit; near-equal scores on neighbouring frames mean "this range", not one frame.

usage: python locate_screenshot.py screenshot.png "work/out/%05d.png" first last [--step 2] [--top 8] [--scales ...]
prints the best matches: score, frame, scale, box (x0 y0 x1 y1) in frame pixels. Score > ~0.9 is a confident hit.
"""
import argparse, os, sys
import cv2

sys.path.insert(0, os.path.dirname(__file__))
from pmv_common import imread_u

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("shot")
ap.add_argument("frames")
ap.add_argument("first", type=int)
ap.add_argument("last", type=int)
ap.add_argument("--step", type=int, default=2)
ap.add_argument("--top", type=int, default=8)
ap.add_argument("--scales", default="0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.15,1.3,1.6,2.0,2.5,3.0")
a = ap.parse_args()
T = imread_u(a.shot)
if T is None:
    raise SystemExit("cannot read " + a.shot)
if min(T.shape[:2]) < 8 or cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).std() < 3:
    print("warning: the screenshot is tiny or almost flat - matches are unreliable; crop a bigger, textured area",
          file=sys.stderr)
scales = [float(s) for s in a.scales.split(",")]
best, seen, fitted = [], 0, 0
for g in range(a.first, a.last, a.step):
    F = imread_u(a.frames % g)
    if F is None:
        continue
    seen += 1
    for s in scales:
        r = cv2.resize(F, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        if r.shape[0] < T.shape[0] or r.shape[1] < T.shape[1]:
            continue
        fitted += 1
        m = cv2.matchTemplate(r, T, cv2.TM_CCOEFF_NORMED)
        _, v, _, (lx, ly) = cv2.minMaxLoc(m)
        best.append((v, g, s, lx, ly))
if not seen:
    raise SystemExit("no frames found for %s in %d..%d" % (a.frames, a.first, a.last))
if not fitted:
    raise SystemExit("the screenshot is larger than every scaled frame - add larger --scales (e.g. 3.5,4,5)")
best.sort(reverse=True)
for v, g, s, lx, ly in best[:a.top]:
    x0, y0 = int(lx / s), int(ly / s)
    print("score %.3f  frame %d  scale %.2f  box %d %d %d %d" % (v, g, s, x0, y0, x0 + int(T.shape[1] / s), y0 + int(T.shape[0] / s)))
