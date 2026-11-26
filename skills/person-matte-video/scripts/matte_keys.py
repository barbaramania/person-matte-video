"""Person matte with BiRefNet (via rembg) on key frames.

Runs every `matte.key_stride` frames of each scene (plus each scene's last frame), on every frame inside
`matte.per_frame` ranges (fast hands, turns, anything the flow interpolation would smear), and re-runs small parts
zoomed in (`matte.zoom_boxes`, applied on key frames only): a 1024 px crop of a small part recovers detail the
full-frame pass loses.
Everything runs locally; no frame leaves the machine. The model is always named explicitly (rembg's own default
model has a different licence).

usage: python matte_keys.py project.json [first last]
-> work/keys/NNNNN.png (8-bit). Memory: each process holds one model instance (a few GB of RAM); size parallel
runs to your RAM. After changing matte settings, move away old files in work/keys for the affected range first:
matte_interp uses every key file it finds.
"""
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from pmv_common import need_args

need_args(1, __doc__)
import cv2
import numpy as np
from PIL import Image
from rembg import new_session, remove
from pmv_common import Project, frange, in_ranges, imwrite_u

LOCAL_MODELS = {"birefnet-general-lite", "birefnet-general", "birefnet-portrait", "birefnet-hrsod", "birefnet-massive",
                "birefnet-dis", "birefnet-cod", "u2net", "u2netp", "u2net_human_seg", "isnet-general-use", "silueta"}
P = Project(sys.argv[1])
M = P.cfg["matte"]
if M["model"] not in LOCAL_MODELS:              # some rembg sessions upload the image to a web API, others have other licences
    sys.exit("matte.model %r is not in the local-model list %s - frames of a person must not leave the machine"
             % (M["model"], sorted(LOCAL_MODELS)))
sess = new_session(M["model"])


def run(img_bgr):
    return np.array(remove(Image.fromarray(img_bgr[:, :, ::-1].copy()), session=sess, only_mask=True))


def is_key(i):
    k = P.scene_of(i)
    if k < 0:
        return False
    s = P.cfg["scenes"][k]
    return (i - s["start"]) % M["key_stride"] == 0 or i == s["end"] - 1 or in_ranges(i, M["per_frame"])


n = 0
for i in frange(sys.argv[2:], P):
    if not is_key(i):
        continue
    F = P.frame(i)
    h, w = F.shape[:2]
    x0, x1 = M["x_range"] or (0, w)                     # optional: only the part of a wide frame where the person is
    x0, x1 = max(0, x0), min(w, x1)
    m = np.zeros((h, w), np.uint8)
    m[:, x0:x1] = run(F[:, x0:x1])
    for zb in M["zoom_boxes"]:
        a, b = zb["frames"]
        if not (a <= i < b):
            continue
        bx0, by0, bx1, by1 = zb["box"]
        bx0, by0, bx1, by1 = max(0, bx0), max(0, by0), min(w, bx1), min(h, by1)
        if bx1 - bx0 < 8 or by1 - by0 < 8:
            continue
        crop = cv2.resize(F[by0:by1, bx0:bx1], (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
        z = cv2.resize(run(crop), (bx1 - bx0, by1 - by0), interpolation=cv2.INTER_AREA)
        if zb.get("mode", "max") == "replace":
            m[by0:by1, bx0:bx1] = z
        else:
            m[by0:by1, bx0:bx1] = np.maximum(m[by0:by1, bx0:bx1], z)
    imwrite_u(P.wpath("keys", i), m)
    n += 1
    print(i, flush=True)
if n == 0:
    print("no key frames in this range (check 'scenes' and the frame range)", file=sys.stderr)
