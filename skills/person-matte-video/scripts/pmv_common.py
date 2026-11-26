"""Shared helpers for the person-matte-video scripts: project config, frame paths, scene lookup, image I/O.

A project is one JSON file (see references/config.md). Every script takes the config path as its first argument.
Mattes are stored as 16-bit PNG (0..65535) so temporal averaging does not band.
Image I/O goes through imread_u/imwrite_u: OpenCV's own imread/imwrite fail silently on non-ASCII paths on Windows.
"""
import glob, json, os, re, sys
import cv2
import numpy as np

DEFAULTS = {
    "fps": 30,
    "work": "work",
    "scenes": None,
    "matte": {"model": "birefnet-general-lite", "key_stride": 3, "per_frame": [], "zoom_boxes": [], "x_range": None},
    "refine": {"reference": None, "clean_plate": None, "shadow_veto": False, "shadow_ratio": 0.85, "shadow_veto_skip": [],
               "hole_fill": True, "hole_max_area": 900},
    "stabilize": {"radius": 8, "frame_sigma": 6.0, "mask_sigma": 0.2, "overrides": []},
    "roto": None,
    "composite": {"edge_decontaminate": True, "detail_from": None, "detail_sigma": 2.5,
                  "shadow": {"enabled": False, "depth": 0.4, "tint": [0.8, 0.85, 0.95]},
                  "shade_regions": [], "fringe_regions": []},
}


def need_args(n, doc):
    """Print the script's usage (its docstring) and exit when fewer than n arguments are given or -h/--help is asked."""
    if len(sys.argv) < n + 1 or sys.argv[1] in ("-h", "--help"):
        sys.exit((doc or "").strip())


def imread_u(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that also works with non-ASCII paths; returns None if the file is missing or unreadable."""
    try:
        data = np.fromfile(path, np.uint8)
    except (FileNotFoundError, OSError):
        return None
    return cv2.imdecode(data, flags) if data.size else None


def imwrite_u(path, img, params=None):
    """cv2.imwrite that works with non-ASCII paths and raises if encoding/writing fails."""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        raise IOError("could not encode " + path)
    buf.tofile(path)


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def pattern_indices(pattern):
    """Frame indices that exist for a printf pattern such as 'frames/%05d.png' (any start number)."""
    ms = list(re.finditer(r"%0?(\d*)d", pattern))
    m = ms[-1] if ms else None
    if not m:
        raise ValueError("frame pattern needs a %d / %05d field: " + pattern)
    head, tail = pattern[:m.start()], pattern[m.end():]
    out = []
    for f in glob.glob(glob.escape(head) + "*" + glob.escape(tail)):
        mid = f[len(head):len(f) - len(tail)] if tail else f[len(head):]
        if mid.isdigit():
            out.append(int(mid))
    return sorted(out)


class Project:
    """Loaded project config with resolved paths (relative paths are relative to the config file)."""

    def __init__(self, path):
        if not os.path.exists(path):
            sys.exit("config not found: %s" % path)
        self.path = os.path.abspath(path)
        self.root = os.path.dirname(self.path)
        with open(self.path, encoding="utf-8") as f:
            self.cfg = _merge(DEFAULTS, json.load(f))
        if "frames" not in self.cfg:
            sys.exit("config: 'frames' is required")
        self.work = self.abs(self.cfg["work"])
        os.makedirs(self.work, exist_ok=True)
        self._idx = None
        if not self.cfg["scenes"]:                       # no scenes given: one scene over the whole clip, camera kept
            ix = self.indices()
            self.cfg["scenes"] = [{"name": "all", "start": ix[0], "end": ix[-1] + 1, "background": "keep"}]
            print("note: no 'scenes' in config -> one scene %d-%d with background 'keep' (set a background to composite)"
                  % (ix[0], ix[-1] + 1), file=sys.stderr)
        else:                                            # a scene end past the last frame would leave the tail unkeyed
            last = self.indices()[-1] + 1
            for s in self.cfg["scenes"]:
                s["end"] = min(s["end"], last)

    def abs(self, p):
        return p if p is None or os.path.isabs(p) else os.path.join(self.root, p)

    # ---- frames -------------------------------------------------------------------------------------------
    def frame_path(self, i):
        return self.abs(self.cfg["frames"] % i)          # % on the config value only: the folder may contain '%'

    def pattern_path(self, pattern, i):
        """A %05d source from the config (background, detail_from, reference) for frame i."""
        return self.abs(pattern % i)

    def frame(self, i, gray=False):
        im = imread_u(self.frame_path(i), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(self.frame_path(i))
        return im

    def indices(self):
        if self._idx is None:
            self._idx = pattern_indices(self.abs(self.cfg["frames"]))
            if not self._idx:
                sys.exit("no frames found for %s" % self.abs(self.cfg["frames"]))
            gaps = sorted(set(range(self._idx[0], self._idx[-1] + 1)) - set(self._idx))
            if gaps:
                sys.exit("frame sequence has gaps (missing %s%s) - re-extract or renumber the frames"
                         % (gaps[:10], " ..." if len(gaps) > 10 else ""))
        return self._idx

    # ---- scenes -------------------------------------------------------------------------------------------
    def scene_of(self, i):
        """Index of the scene that contains frame i (scenes are [start, end) ranges); -1 if none.
        Mattes are never averaged or interpolated across a scene boundary (hard cuts, style changes)."""
        for k, s in enumerate(self.cfg["scenes"]):
            if s["start"] <= i < s["end"]:
                return k
        return -1

    def scene(self, i):
        k = self.scene_of(i)
        return self.cfg["scenes"][k] if k >= 0 else None

    # ---- work dirs ----------------------------------------------------------------------------------------
    def wpath(self, kind, i=None, ext="png"):
        d = os.path.join(self.work, kind)
        os.makedirs(d, exist_ok=True)
        return d if i is None else os.path.join(d, "%05d.%s" % (i, ext))


def in_ranges(i, ranges):
    return any(a <= i < b for a, b in ranges)


def read_matte(path):
    """-> float32 0..1, or None. Accepts 8/16-bit single-channel mattes; for RGBA cut-outs the alpha channel is used,
    for 3-channel images the brightest channel."""
    m = imread_u(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    scale = 65535.0 if m.dtype == np.uint16 else 255.0
    if m.ndim == 3:
        m = m[..., 3] if m.shape[2] == 4 else m.max(-1)
    return m.astype(np.float32) / scale


def write_matte(path, m):
    imwrite_u(path, np.clip(np.rint(m * 65535), 0, 65535).astype(np.uint16))


def gblur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s) if s > 0 else x


def ellipse(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def frange(argv, proj):
    """Frame range from argv ('first last', last exclusive) or, when not given, every existing frame."""
    if len(argv) >= 2:
        return range(int(argv[0]), int(argv[1]))
    ix = proj.indices()
    return range(ix[0], ix[-1] + 1)
