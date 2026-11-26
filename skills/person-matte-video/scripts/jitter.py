"""Matte jitter per region, comparable across versions.

Counts, per frame, the pixels inside a box where the OUTPUT changes by more than 12 levels while the CAMERA frame
changes by less than 6 there - i.e. the composite flickers although nothing moved. Averaged over the frame range.
Use it before/after every matte change on each place the reviewer flagged; a boiling edge drops toward 0 when
fixed.

regions.json: [{"name": "region1", "box": [x0,y0,x1,y1], "frames": [a,b]}, ...]
usage: python jitter.py project.json regions.json work/out_v1 work/out_v2 ...   (folders of %05d.png)
A real movement keeps a high count in every version; compare versions, not absolute numbers.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from pmv_common import need_args

need_args(3, __doc__)
import numpy as np
from pmv_common import Project, imread_u

P = Project(sys.argv[1])
regions = json.load(open(sys.argv[2], encoding="utf-8"))
vers = sys.argv[3:]
for r in regions:
    x0, y0, x1, y1 = r["box"]
    a, b = r["frames"]
    row = []
    for v in vers:
        t = n = 0
        for g in range(a + 1, b):
            if P.scene_of(g) != P.scene_of(g - 1):
                continue
            o1 = imread_u(os.path.join(v, "%05d.png" % g)); o0 = imread_u(os.path.join(v, "%05d.png" % (g - 1)))
            if o1 is None or o0 is None:
                continue
            dO = np.abs(o1[y0:y1, x0:x1].astype(np.float32) - o0[y0:y1, x0:x1].astype(np.float32)).max(-1)
            c1 = P.frame(g)[y0:y1, x0:x1].astype(np.float32); c0 = P.frame(g - 1)[y0:y1, x0:x1].astype(np.float32)
            dC = np.abs(c1 - c0).max(-1)
            t += int(((dO > 12) & (dC < 6)).sum()); n += 1
        row.append(t / n if n else float("nan"))
    print("%-24s " % r["name"] + "  ".join("%s %7.1f" % (v, x) for v, x in zip(vers, row)), flush=True)
