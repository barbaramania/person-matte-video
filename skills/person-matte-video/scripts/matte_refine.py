"""Clean the raw matte (optional).

- reference gate: if you already have an approved matte/cut-out of the same shots (an earlier version, a rough roto),
  `refine.reference` (a %05d path of mattes or RGBA cut-outs) limits the new matte to that outline grown by 4 px and
  keeps its solid core -> the neural matte can refine the edge but cannot add or drop whole parts.
- shadow veto (`refine.shadow_veto` + `refine.clean_plate`): the person's cast shadow on the ground is darker than the
  clean plate (background without the person); where the matte is semi-transparent (outside the solid body) it is
  removed. A shadow the model matted SOLIDLY (alpha ~1) is not touched: use a roto `sub` shape or refine.reference.
  CAUTION: skin or dark clothes in shade are ALSO darker than the plate. If a hand/foot in shadow gets cut, exclude
  those frames (`refine.shadow_veto_skip`: [[a,b],...]) or roto that part (roto.py).
- hole fill (`refine.hole_fill`): small holes inside the body whose camera colour differs from the clean plate are
  filled. Regions touching any image edge never count as holes.

usage: python matte_refine.py project.json [first last]   reads work/matte_raw, writes work/matte_refined
"""
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from pmv_common import need_args

need_args(1, __doc__)
import cv2
import numpy as np
from pmv_common import Project, frange, read_matte, write_matte, gblur, ellipse, in_ranges, imread_u

P = Project(sys.argv[1])
R = P.cfg["refine"]
plate = imread_u(P.abs(R["clean_plate"])) if R.get("clean_plate") else None
if R.get("clean_plate") and plate is None:
    sys.exit("clean plate not found: %s" % P.abs(R["clean_plate"]))
plate_g = None if plate is None else gblur(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY).astype(np.float32), 1.5)
if (R.get("shadow_veto") or R.get("hole_fill")) and plate is None:
    print("note: no refine.clean_plate -> shadow veto and hole fill are skipped", file=sys.stderr)

n = 0
missing_ref = 0
for g in frange(sys.argv[2:], P):
    m = read_matte(P.wpath("matte_raw", g))
    if m is None:
        continue
    real = P.frame(g).astype(np.float32)
    if plate is not None and plate.shape[:2] != real.shape[:2]:
        sys.exit("clean plate size %s differs from frame size %s" % (plate.shape[:2], real.shape[:2]))
    ref = read_matte(P.pattern_path(R["reference"], g)) if R.get("reference") else None
    if R.get("reference") and ref is None:
        missing_ref += 1
    if ref is not None:
        gate = np.clip(gblur(cv2.dilate((ref > 0.05).astype(np.uint8), ellipse(4)).astype(np.float32), 1.5), 0, 1)
        floor = gblur(cv2.erode((ref > 0.95).astype(np.uint8), ellipse(3)).astype(np.float32), 1.0)
        m = np.maximum(np.minimum(m, gate), floor)
    if R.get("shadow_veto") and plate_g is not None and not in_ranges(g, R.get("shadow_veto_skip", [])):
        Rg = gblur(cv2.cvtColor(real.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32), 1.5)
        ratio = Rg / np.maximum(plate_g, 1)
        body = cv2.dilate((m > 0.5).astype(np.uint8), ellipse(1)).astype(np.float32)
        shade = np.clip((R["shadow_ratio"] - ratio) / 0.15, 0, 1) * (1 - body)
        m = m * (1 - gblur(shade, 1.0))
    if R.get("hole_fill") and plate is not None:
        sol = np.pad((m > 0.5).astype(np.uint8), 1)          # 1 px border: anything touching an edge is outside
        ff = np.zeros((sol.shape[0] + 2, sol.shape[1] + 2), np.uint8)
        filled = sol.copy()
        cv2.floodFill(filled, ff, (0, 0), 1)
        holes = (1 - filled)[1:-1, 1:-1].astype(np.uint8)    # not reachable from outside = enclosed holes
        nh, lb, st, _ = cv2.connectedComponentsWithStats(holes, 8)
        diffp = np.abs(real - plate.astype(np.float32)).max(-1)
        for k in range(1, nh):
            if st[k, cv2.CC_STAT_AREA] < R["hole_max_area"]:
                mk = lb == k
                if diffp[mk].mean() > 22:                      # the camera shows something other than background there
                    m = np.maximum(m, cv2.dilate(mk.astype(np.uint8), ellipse(3)).astype(np.float32))
    write_matte(P.wpath("matte_refined", g), np.clip(m, 0, 1))
    n += 1
    print(g, flush=True)
if n == 0:
    print("no raw mattes in this range - run matte_interp.py first", file=sys.stderr)
if missing_ref:
    print("WARNING: refine.reference missing for %d frames - the gate was skipped there" % missing_ref, file=sys.stderr)
