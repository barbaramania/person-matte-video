"""Fill the frames between key mattes by optical flow.

For a frame g between keys lo and hi of the same scene, both key mattes are warped to g with DIS optical flow
computed on the camera frames, then blended by temporal distance. Never crosses a scene boundary.

When the two warped keys disagree a lot (fast or thin motion the flow cannot follow - a waving arm, a turning
hand), the blend shows a doubled, ghosted limb. Such frames are listed in work/interp_suggest.json; add those ranges
to `matte.per_frame` and re-run matte_keys + this script (and every later pass) for them. If most of a scene gets
flagged, lower `key_stride` for the clip instead.

usage: python matte_interp.py project.json [first last]
-> work/matte_raw/NNNNN.png (16-bit) for every frame of every scene (keys are copied through)
-> work/interp_suggest.json: {"frames": [...], "ranges": [[a,b], ...]} frames that need their own key
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from pmv_common import need_args

need_args(1, __doc__)
import cv2
import numpy as np
from pmv_common import Project, frange, read_matte, write_matte

P = Project(sys.argv[1])
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
kd = P.wpath("keys")
keys = sorted(int(f[:-4]) for f in os.listdir(kd) if f.endswith(".png") and f[:-4].isdigit())
if not keys:
    sys.exit("no key mattes in %s - run matte_keys.py first" % kd)
_grid = {}
suggest = []
done = set()


def warp(k, g):
    """key matte k warped onto frame g (flow from g to k: where each pixel of g sits in k)."""
    a, b = P.frame(g, gray=True), P.frame(k, gray=True)
    fl = dis.calc(a, b, None)
    h, w = a.shape
    if (h, w) not in _grid:
        _grid[(h, w)] = np.mgrid[0:h, 0:w].astype(np.float32)
    yy, xx = _grid[(h, w)]
    m = read_matte(P.wpath("keys", k))
    return cv2.remap(m, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


for g in frange(sys.argv[2:], P):
    sc = P.scene_of(g)
    if sc < 0:
        continue
    done.add(g)
    if g in keys:
        write_matte(P.wpath("matte_raw", g), read_matte(P.wpath("keys", g)))
        continue
    same = [k for k in keys if P.scene_of(k) == sc]
    lo = max([k for k in same if k < g], default=None)
    hi = min([k for k in same if k > g], default=None)
    parts = [(warp(k, g), 1.0 / abs(g - k)) for k in (lo, hi) if k is not None]
    if not parts:
        print(g, "no key in this scene - run matte_keys.py for it", file=sys.stderr, flush=True)
        continue
    if len(parts) == 2:
        dis_px = int((np.abs(parts[0][0] - parts[1][0]) > 0.5).sum())
        area = max(int((parts[0][0] > 0.5).sum()), 1)
        if dis_px > max(40, 0.01 * area):
            suggest.append(g)
    m = sum(p * w for p, w in parts) / sum(w for _, w in parts)
    write_matte(P.wpath("matte_raw", g), np.clip(m, 0, 1))
    print(g, lo, hi, flush=True)

sp = os.path.join(P.work, "interp_suggest.json")
old = json.load(open(sp)) if os.path.exists(sp) else {"frames": []}
fr = sorted((set(old["frames"]) - done) | set(suggest))   # frames re-checked in this run drop out if fixed
ranges = []
for f in fr:
    if ranges and f <= ranges[-1][1] + 1:
        ranges[-1][1] = f + 2
    else:
        ranges.append([max(f - 1, 0), f + 2])
json.dump({"frames": fr, "ranges": ranges}, open(sp, "w"))
if suggest:
    print("WARNING: %d frames where the keys disagree (ghosted limbs likely): add to matte.per_frame -> %s"
          % (len(suggest), ranges), file=sys.stderr)
