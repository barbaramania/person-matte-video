"""QA images and measurements for reviewing a matte change (by you, by review agents, or to show 2-3 options).

  compare : side-by-side crops of several frame folders (e.g. camera | previous | new), one row per frame
  strip   : one folder, many consecutive frames in a grid (temporal flicker check)
  grid    : one crop, brightened, enlarged, with a pixel-coordinate grid - for reading roto polygon vertices
            in dark areas
  sharp   : sharpness (variance of the Laplacian) of a box in several folders vs the first one (the camera) -
            use on a head crop whenever the person's pixels come from another, possibly softer version

usage:
  python sheets.py compare out.jpg x0 y0 x1 y1 frames=100,120,140 dirs="frames/%05d.png,work/out_v1/%05d.png,work/out/%05d.png" [labels=CAMERA,OLD,NEW] [scale=2]
  python sheets.py strip   out.jpg x0 y0 x1 y1 first last "work/out/%05d.png" [cols=7] [scale=1]
  python sheets.py grid    out.png x0 y0 x1 y1 frame "frames/%05d.png" [gain=2.4] [scale=12]
  python sheets.py sharp   -       x0 y0 x1 y1 frames=100,200 dirs="frames/%05d.png,work/out/%05d.png"
"""
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from pmv_common import need_args

need_args(6, __doc__)
import cv2
import numpy as np
from pmv_common import imread_u, imwrite_u


def kv(args):
    return dict(a.split("=", 1) for a in args if "=" in a)


def label(im, text, org=(6, 22)):
    cv2.putText(im, text, org, 0, 0.6, (0, 0, 0), 4)
    cv2.putText(im, text, org, 0, 0.6, (0, 255, 255), 1)
    return im


def need(path):
    im = imread_u(path)
    if im is None:
        sys.exit("missing frame: " + path)
    return im


mode, out = sys.argv[1], sys.argv[2]
x0, y0, x1, y1 = map(int, sys.argv[3:7])
if mode in ("compare", "sharp"):
    o = kv(sys.argv[7:])
    frames = [int(f) for f in o["frames"].split(",")]
    dirs = o["dirs"].split(",")
    labels = o.get("labels", ",".join("v%d" % i for i in range(len(dirs)))).split(",")
    if len(labels) != len(dirs):
        sys.exit("labels= needs one label per dirs= entry")
    if mode == "sharp":
        for g in frames:
            vals = []
            for d in dirs:
                c = cv2.cvtColor(need(d % g)[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                vals.append(cv2.Laplacian(c, cv2.CV_64F).var())
            print("frame %d  " % g + "  ".join("%s %.0f (%.0f%%)" % (lb, v, 100 * v / max(vals[0], 1e-6)) for lb, v in zip(labels, vals)))
        sys.exit(0)
    sc = float(o.get("scale", 2))
    rows = []
    for g in frames:
        r = []
        for d, lb in zip(dirs, labels):
            im = imread_u(d % g)
            tile = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)              # missing frame or box past the edge -> black
            if im is not None:
                c = im[max(0, y0):y1, max(0, x0):x1]
                tile[:c.shape[0], :c.shape[1]] = c
            im = tile
            r.append(label(cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC), "%s %d" % (lb, g)))
        rows.append(np.hstack(r))
    imwrite_u(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
elif mode == "strip":
    need_args(9, __doc__)
    first, last, pat = int(sys.argv[7]), int(sys.argv[8]), sys.argv[9]
    o = kv(sys.argv[10:]); cols = int(o.get("cols", 7)); sc = float(o.get("scale", 1))
    tiles = []
    for g in range(first, last):
        im = imread_u(pat % g)
        if im is None:
            continue
        tiles.append(label(cv2.resize(im[y0:y1, x0:x1], None, fx=sc, fy=sc), str(g)))
    if not tiles:
        sys.exit("no frames found for %s in %d..%d" % (pat, first, last))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    imwrite_u(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
elif mode == "grid":
    need_args(8, __doc__)
    g, pat = int(sys.argv[7]), sys.argv[8]
    o = kv(sys.argv[9:]); gain = float(o.get("gain", 2.4)); S = int(o.get("scale", 12))
    R = need(pat % g)[y0:y1, x0:x1].astype(np.float32)
    big = cv2.resize(np.clip((R - 15) * gain, 0, 255).astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    for x in range(x0, x1):
        if x % 5 == 0:
            cv2.line(big, ((x - x0) * S, 0), ((x - x0) * S, big.shape[0]), (0, 255, 255) if x % 10 == 0 else (90, 90, 90), 1)
        if x % 10 == 0:
            label(big, str(x), ((x - x0) * S + 2, 14))
    for y in range(y0, y1):
        if y % 5 == 0:
            cv2.line(big, (0, (y - y0) * S), (big.shape[1], (y - y0) * S), (0, 255, 255) if y % 10 == 0 else (90, 90, 90), 1)
        if y % 10 == 0:
            label(big, str(y), (2, max((y - y0) * S - 3, 14)))
    imwrite_u(out, big)
else:
    sys.exit(__doc__)
