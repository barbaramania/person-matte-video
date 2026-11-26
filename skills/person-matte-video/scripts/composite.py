"""Put the person (camera pixels) over the new background, scene by scene.

Per scene (`scenes[k]`): "background" is an image (one still painting/plate), a %05d frame pattern (animated
background), or "keep" (leave the camera frame). A pattern is indexed by the camera frame number, unless the scene
sets "background_start": then the scene's first frame reads background index `background_start`, and so on.
Frames outside every scene are copied from the camera.
Matte per frame: work/matte, else work/matte_refined, else work/matte_raw; then roto shapes are applied.

Options (`composite`):
- edge_decontaminate: edge pixels are a mix of person and OLD background; the old background is estimated from just
  outside the matte and removed, so no halo of the old world shows on the new one.
- detail_from: a %05d path of graded/approved frames of the same geometry (e.g. an earlier colour-graded cut).
  The person then takes LOW frequencies (colour, grade) from it and HIGH frequencies (sharpness) from the camera
  (detail_sigma). Use it when the graded version was resampled/compressed and looks softer than the camera.
- shadow: the person's cast shadow, measured as camera/clean-plate darkening, multiplied onto the new background.
  `tint` = B,G,R share of the darkening; pick it to match the new background's palette (a tint foreign to the
  palette reads as a stain or a hole rather than shade). Needs refine.clean_plate.
- shade_regions: [{"frames":[a,b], "box":[x0,y0,x1,y1], "strength":0.8, "tint":[0.6,0.5,0.45], "dark_below":70,
  "ramp":[a0,a1], "ramp_out":[b0,b1]}] - where the camera shows a body part resting IN shade but the new background
  is lit there, paint the camera's shade (camera luma < dark_below, plus the person's own outline) onto the
  background so the shaded part does not read as a cut-out. ramp fades it in, ramp_out fades it out.
- fringe_regions: [{"frames":[a,b], "box":[...], "threshold":35}] - needs detail_from. Inside the box, matte pixels
  whose detail_from colour departs strongly from camera+local offset carry the OLD background of that graded version
  (a coloured fringe along a thin edge); their alpha is lowered so the new background shows. Keep it box-limited:
  applied everywhere it would also open real gaps onto the camera background.

usage: python composite.py project.json [first last]   -> work/out/NNNNN.png
"""
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from pmv_common import need_args

need_args(1, __doc__)
import cv2
import numpy as np
from pmv_common import Project, frange, read_matte, gblur, ellipse, imread_u, imwrite_u
import roto

P = Project(sys.argv[1])
CO = P.cfg["composite"]
_bg = {}
plate = imread_u(P.abs(P.cfg["refine"]["clean_plate"])) if P.cfg["refine"].get("clean_plate") else None
if P.cfg["refine"].get("clean_plate") and plate is None:
    sys.exit("clean plate not found: %s" % P.abs(P.cfg["refine"]["clean_plate"]))
plate_g = None if plate is None else cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY).astype(np.float32)
if CO["shadow"].get("enabled") and plate is None:
    print("note: composite.shadow needs refine.clean_plate -> cast shadow skipped", file=sys.stderr)
if CO.get("fringe_regions") and not CO.get("detail_from"):
    print("note: composite.fringe_regions needs composite.detail_from -> skipped", file=sys.stderr)
if all(s.get("background", "keep") == "keep" for s in P.cfg["scenes"]):
    print("note: every scene has background 'keep' -> output equals the camera; set scenes[].background", file=sys.stderr)


def background(sc, g, hw):
    b = sc.get("background", "keep")
    if b == "keep":
        return None
    if "%" in b:
        idx = g - sc["start"] + sc["background_start"] if "background_start" in sc else g
        p = P.pattern_path(b, idx)
        im = imread_u(p)
    else:
        p = P.abs(b)
        if p not in _bg:
            _bg[p] = imread_u(p)
        im = _bg[p]
    if im is None:
        sys.exit("background not found: %s" % p)
    if im.shape[:2] != hw:
        im = cv2.resize(im, (hw[1], hw[0]), interpolation=cv2.INTER_CUBIC)
    return im.astype(np.float32)


def nconv(img, w, s):
    """normalized convolution: img averaged over weight w (fills where w=0 from nearby w>0)."""
    num = gblur(img * w[..., None], s)
    den = gblur(w, s)[..., None]
    return num / np.maximum(den, 1e-4)


def cast_shadow(real, A):
    if plate_g is None:
        return None
    I = cv2.cvtColor(real.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    r = gblur(I, 3) / np.maximum(gblur(plate_g, 3), 1)
    s = np.clip((1 - r - 0.06) / 0.5, 0, 1)
    body = cv2.dilate((A > 0.1).astype(np.uint8), ellipse(3)).astype(np.float32)
    w = 1 - body
    s = np.where(body > 0, gblur(s * w, 6) / np.maximum(gblur(w, 6), 1e-3), s)   # continue it under the body
    return gblur(s, 4)


def ramp(g, r, rising=True):
    if not r:
        return 1.0
    r0, r1 = r
    if r1 <= r0:
        return 1.0
    t = float(np.clip((g - r0) / (r1 - r0), 0, 1))
    return t if rising else 1 - t


def load_matte(g):
    for kind in ("matte", "matte_refined", "matte_raw"):
        m = read_matte(P.wpath(kind, g))
        if m is not None:
            return m
    return None


for g in frange(sys.argv[2:], P):
    real = P.frame(g).astype(np.float32)
    hw = real.shape[:2]
    if plate is not None and plate.shape[:2] != hw:
        sys.exit("clean plate size %s differs from frame size %s" % (plate.shape[:2], hw))
    sc = P.scene(g)
    W = background(sc, g, hw) if sc else None
    if W is None:
        imwrite_u(P.wpath("out", g), real.astype(np.uint8)); continue
    A = load_matte(g)
    if A is None:
        sys.exit("no matte for frame %d - run the matte passes first" % g)
    add, sub, cam = roto.alpha(P, g, hw)
    if add is not None:
        A = np.maximum(A, add)
    if sub is not None:
        A = A * (1 - sub)

    # person colour
    C = real.copy()
    if CO.get("detail_from"):
        L = imread_u(P.pattern_path(CO["detail_from"], g))
        if L is None:
            sys.exit("detail_from frame missing: %s" % P.pattern_path(CO["detail_from"], g))
        L = L.astype(np.float32)
        if L.shape[:2] != hw:
            sys.exit("detail_from frames must have the camera frame size %s" % (hw,))
        core = cv2.erode((A > 0.97).astype(np.uint8), ellipse(3)).astype(np.float32)
        wD = gblur(core, 1.5)[..., None]
        s = CO["detail_sigma"]
        C = L + wD * ((real - gblur(real, s)) - (L - gblur(L, s)))      # graded colour + camera detail inside the body
        cw = (A > 0.97).astype(np.float32)
        off = gblur((L - real) * cw[..., None], 6) / np.maximum(gblur(cw, 6), 1e-3)[..., None]
        if cam is not None:                                               # roto parts the graded cut painted over
            C = C * (1 - cam[..., None]) + (real + off) * cam[..., None]
        for fr in CO.get("fringe_regions", []):
            if not (fr["frames"][0] <= g < fr["frames"][1]):
                continue
            x0, y0, x1, y1 = fr["box"]
            box = np.zeros(hw, np.float32); box[max(0, y0):y1, max(0, x0):x1] = 1
            dev = np.abs(L - (real + off)).max(-1)
            wF = np.clip((dev - fr.get("threshold", 35)) / 25, 0, 1) * np.clip((A - 0.1) / 0.15, 0, 1) * gblur(box, 3)
            A = A * (1 - wF)

    # background shading
    sh = CO["shadow"]
    if sh.get("enabled"):
        s = cast_shadow(real, A)
        if s is not None:
            W = W * (1 - (s * sh["depth"])[..., None] * np.array(sh["tint"], np.float32))
    for sr in CO.get("shade_regions", []):
        a, b = sr["frames"]
        if not (a <= g < b):
            continue
        k_t = ramp(g, sr.get("ramp")) * ramp(g, sr.get("ramp_out"), rising=False)
        x0, y0, x1, y1 = sr["box"]
        Lr = gblur(real.mean(-1), 1.5)
        dark = np.maximum((Lr < sr.get("dark_below", 70)).astype(np.float32),
                          cv2.dilate((A > 0.3).astype(np.uint8), ellipse(3)).astype(np.float32))
        box = np.zeros(hw, np.float32); box[max(0, y0):y1, max(0, x0):x1] = 1
        k = (sr.get("strength", 0.8) * gblur(dark * gblur(box, 10), 4) * (1 - A) * k_t)[..., None]
        W = W * (1 - k) + W * np.array(sr.get("tint", [0.6, 0.5, 0.45]), np.float32) * k

    # edges: remove the old background from mixed pixels
    if CO.get("edge_decontaminate", True):
        core = cv2.erode((A > 0.97).astype(np.uint8), ellipse(1)).astype(np.float32)
        world = 1 - cv2.dilate((A > 0.03).astype(np.uint8), ellipse(2)).astype(np.float32)
        F = nconv(C, core, 3)
        Wo = nconv(real, world, 4)
        Fh = np.clip((C - (1 - A)[..., None] * Wo) / np.maximum(A, 0.2)[..., None], 0, 255)
        Fh = np.clip(Fh, np.minimum(F, C) - 25, np.maximum(F, C) + 25)
        Fh = np.where((A > 0.97)[..., None], C, Fh)
    else:
        Fh = C
    O = A[..., None] * Fh + (1 - A)[..., None] * W
    imwrite_u(P.wpath("out", g), np.clip(np.rint(O), 0, 255).astype(np.uint8))
    print(g, flush=True)
