"""Synthetic test clip: a textured 'figure' (still body and legs, a waving arm) with a cast shadow on textured ground.
No real footage is needed or shipped. Writes, under the given folder:
  frames/%05d.png      camera frames
  gt/%05d.png          ground-truth matte (8-bit)
  plate.png            clean plate (background without the figure and its shadow)
  painted.png          the 'new world' (a posterised, recoloured background)
  graded/%05d.png      a soft, colour-shifted 'approved grade' of the frames (for detail_from)
  project.json         a ready project config
usage: python make_synthetic.py out_dir [n_frames]
"""
import json, os, sys
import cv2
import numpy as np

out = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 24
H, W = 270, 480
rng = np.random.RandomState(7)
for d in ("frames", "gt", "graded"):
    os.makedirs(os.path.join(out, d), exist_ok=True)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
sky = np.dstack([200 + 0 * xx, 170 + 0.05 * yy, 120 + 0.1 * yy])
ground = np.dstack([90 + 20 * np.sin(xx / 9), 120 + 15 * np.cos(yy / 7), 140 + 0 * xx])
plate = np.where((yy > 170)[..., None], ground, sky) + rng.normal(0, 6, (H, W, 3))
plate = np.clip(plate, 0, 255).astype(np.float32)
cv2.imwrite(os.path.join(out, "plate.png"), plate.astype(np.uint8))
painted = cv2.GaussianBlur(plate, (0, 0), 3)
painted = (np.floor(painted / 48) * 48 + 24)[..., ::-1]                   # posterised + channel-swapped = 'repainted'
cv2.imwrite(os.path.join(out, "painted.png"), np.clip(painted, 0, 255).astype(np.uint8))

skin = np.array([120, 150, 210], np.float32)
shirt = np.array([40, 40, 40], np.float32)
for i in range(N):
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (240, 70), (16, 20), 0, 0, 360, 255, -1)                # head
    cv2.rectangle(m, (222, 90), (258, 175), 255, -1)                       # body
    cv2.rectangle(m, (226, 175), (238, 240), 255, -1)                      # legs (still)
    cv2.rectangle(m, (242, 175), (254, 240), 255, -1)
    ang = 20 + 50 * np.sin(i / N * 2 * np.pi)                              # waving arm
    c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    p0 = np.array([258, 100]); p1 = p0 + 55 * np.array([c, -s])
    cv2.line(m, tuple(p0.astype(int)), tuple(p1.astype(int)), 255, 9)
    F = plate.copy()
    shadow = np.zeros((H, W), np.float32)
    cv2.ellipse(shadow, (275, 243), (45, 8), 0, 0, 360, 1.0, -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 3)
    F = F * (1 - 0.45 * shadow[..., None])
    tex = rng.normal(0, 5, (H, W, 3))
    person = np.where((yy < 92)[..., None] | ((xx > 256) & (yy < 175))[..., None], skin, shirt) + tex
    a = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 0.8)[..., None]
    F = a * person + (1 - a) * F
    cv2.imwrite(os.path.join(out, "frames", "%05d.png" % i), np.clip(F, 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(out, "gt", "%05d.png" % i), m)
    G = cv2.GaussianBlur(F, (0, 0), 1.2) * np.array([0.95, 1.0, 1.06])    # soft + warmer 'approved grade'
    cv2.imwrite(os.path.join(out, "graded", "%05d.png" % i), np.clip(G, 0, 255).astype(np.uint8))

cfg = {
    "frames": "frames/%05d.png", "fps": 24, "work": "work",
    "scenes": [{"name": "painted", "start": 0, "end": N, "background": "painted.png"}],
    "matte": {"key_stride": 3, "per_frame": []},
    "refine": {"clean_plate": "plate.png", "shadow_veto": True, "hole_fill": True},
    "stabilize": {"radius": 4},
    "composite": {"detail_from": "graded/%05d.png", "shadow": {"enabled": True, "depth": 0.4, "tint": [0.8, 0.85, 0.95]}},
}
json.dump(cfg, open(os.path.join(out, "project.json"), "w"), indent=1)
print("synthetic clip ->", out, N, "frames")
