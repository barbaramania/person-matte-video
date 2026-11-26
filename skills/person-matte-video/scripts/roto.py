"""Keyframed polygon masks ("rotoscoping") for the parts no neural matte gets right
(any part the matte keeps missing or adding: a part the same tone as the ground, a gap that is not the person).

roto.json (path in the project config key "roto"):
{"shapes": [
  {"name": "hand", "mode": "add",                    # add = force into the matte, sub = force out of it
   "soft": 1.0,                                      # edge softness in px
   "fade": {"42": 0.3, "43": 0.6, "44": 0.85},       # optional opacity per listed frame, inside the key span,
                                                     #   not interpolated; unlisted frames are 1
   "colour_from": "camera",                          # optional, add shapes with composite.detail_from only: camera
                                                     #   pixels shifted by the local grade offset
   "keys": {"42": [[x,y], ...], "50": [[x,y], ...]}} # same vertex count in every key; frames between keys interpolate
]}
A shape exists from its first to its last key frame. Read polygon vertices off a brightened, gridded crop
(`sheets.py grid`) of the camera frame.

usage (preview): python roto.py project.json frame out.png   -> full camera frame with the shapes outlined
                                                                (green = add, red = sub)
library: alpha(proj, frame, (h, w)) -> (add, sub, camera) float32 masks, each None when no shape covers the frame
"""
import json, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

_cache = {}


def load(path):
    if path not in _cache:
        with open(path, encoding="utf-8") as f:
            _cache[path] = json.load(f)
    return _cache[path]


def polygon(shape, g):
    keys = {int(k): v for k, v in shape["keys"].items()}
    ks = sorted(keys)
    if g < ks[0] or g > ks[-1]:
        return None
    a = max(k for k in ks if k <= g)
    b = min(k for k in ks if k >= g)
    t = 0.0 if a == b else (g - a) / (b - a)
    if len(keys[a]) != len(keys[b]):
        raise ValueError("roto shape %r: keys %d and %d have different vertex counts" % (shape.get("name"), a, b))
    return [((1 - t) * p[0] + t * q[0], (1 - t) * p[1] + t * q[1]) for p, q in zip(keys[a], keys[b])]


def raster(poly, shape_hw, soft=1.0, ss=4):
    """Anti-aliased polygon raster (4x supersampled) with a soft edge of `soft` px. Empty if fully outside."""
    h, w = shape_hw
    out = np.zeros((h, w), np.float32)
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    mg = int(np.ceil(3 * soft)) + 3                       # room for the soft edge to fall to 0
    x0, y0 = max(int(min(xs)) - mg, 0), max(int(min(ys)) - mg, 0)
    x1, y1 = min(int(max(xs)) + mg + 1, w), min(int(max(ys)) + mg + 1, h)
    if x1 <= x0 or y1 <= y0:
        return out
    loc = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    pts = np.array([[(x - x0) * ss, (y - y0) * ss] for x, y in poly], np.int32)
    cv2.fillPoly(loc, [pts], 255, lineType=cv2.LINE_AA)
    loc = cv2.resize(loc, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    out[y0:y1, x0:x1] = cv2.GaussianBlur(loc, (0, 0), soft) if soft > 0 else loc
    return out


def alpha(proj, g, hw):
    """-> (add, sub, camera) masks for frame g; each None when no shape covers g."""
    path = proj.abs(proj.cfg.get("roto")) if proj.cfg.get("roto") else None
    if not path:
        return None, None, None
    if not os.path.exists(path):
        sys.exit("roto file not found: %s" % path)
    add = sub = cam = None
    for s in load(path)["shapes"]:
        poly = polygon(s, g)
        if poly is None:
            continue
        a = raster(poly, hw, s.get("soft", 1.0)) * float(s.get("fade", {}).get(str(g), 1.0))
        if s.get("mode", "add") == "sub":
            sub = a if sub is None else np.maximum(sub, a)
        else:
            add = a if add is None else np.maximum(add, a)
            if s.get("colour_from") == "camera":
                cam = a if cam is None else np.maximum(cam, a)
    return add, sub, cam


if __name__ == "__main__":
    from pmv_common import Project, need_args, imwrite_u
    need_args(3, __doc__)
    P = Project(sys.argv[1]); g = int(sys.argv[2])
    F = P.frame(g)
    add, sub, _ = alpha(P, g, F.shape[:2])
    v = F.copy()
    for m, col in ((add, (0, 255, 0)), (sub, (0, 0, 255))):
        if m is not None:
            cn, _ = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(v, cn, -1, col, 1)
    imwrite_u(sys.argv[3], v)
