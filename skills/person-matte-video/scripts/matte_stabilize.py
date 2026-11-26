"""Steady the matte where the person is still.

A neural matte re-draws a static edge slightly differently every frame -> still parts of the person
"boil". Each pixel's matte is averaged over +-radius frames, weighted by
  w = exp(-(dR/frame_sigma)^2) * exp(-(dM/mask_sigma)^2) * (1 - |d|/(radius+1))
  dR = blurred mean abs difference of the CAMERA frames (big where something moves),
  dM = blurred abs difference of the two mattes (guards against low-contrast motion that dR cannot see).
Still parts get a long average, moving parts keep their own frame. Never averages across a scene boundary.
Tune `mask_sigma` per frame range with `stabilize.overrides` ([{"frames":[a,b],"mask_sigma":0.5}]):
too small -> still edges keep jittering; too big -> moving dark parts ghost (semi-transparent double edges).

Input per frame: work/matte_refined if that frame exists there and is newer than work/matte_raw, else matte_raw.
After changing an earlier pass, re-run every later pass for those frames.

usage: python matte_stabilize.py project.json [first last]   -> work/matte
"""
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from pmv_common import need_args

need_args(1, __doc__)
import numpy as np
from pmv_common import Project, frange, read_matte, write_matte, gblur

P = Project(sys.argv[1])
S = P.cfg["stabilize"]
K = int(S["radius"])
cr, cm = {}, {}
used = {"matte_refined": 0, "matte_raw": 0}


def src(h):
    a, b = P.wpath("matte_refined", h), P.wpath("matte_raw", h)
    if os.path.exists(a) and (not os.path.exists(b) or os.path.getmtime(a) >= os.path.getmtime(b)):
        return a, "matte_refined"
    return b, "matte_raw"


def real(h):
    if h not in cr:
        cr[h] = P.frame(h).astype(np.float32)
    return cr[h]


def mat(h):
    if h not in cm:
        cm[h] = read_matte(src(h)[0])
    return cm[h]


def mask_sigma(g):
    for o in S["overrides"]:
        if o["frames"][0] <= g < o["frames"][1]:
            return o.get("mask_sigma", S["mask_sigma"])
    return S["mask_sigma"]


for g in frange(sys.argv[2:], P):
    if mat(g) is None:
        continue
    used[src(g)[1]] += 1
    num = mat(g).copy()
    den = np.ones_like(num)
    ms = mask_sigma(g)
    for d in range(-K, K + 1):
        h = g + d
        if d == 0 or P.scene_of(h) != P.scene_of(g) or mat(h) is None:
            continue
        dR = gblur(np.abs(real(h) - real(g)).mean(-1), 3)
        dM = gblur(np.abs(mat(h) - mat(g)), 5)
        w = np.exp(-(dR / S["frame_sigma"]) ** 2) * np.exp(-(dM / ms) ** 2) * (1 - abs(d) / (K + 1))
        num += w * mat(h)
        den += w
    write_matte(P.wpath("matte", g), num / den)
    for h in [h for h in cr if h < g - K]:
        cr.pop(h); cm.pop(h, None)
    print(g, round(float(den.mean()), 2), flush=True)
print("inputs used: %s" % used, file=sys.stderr)
