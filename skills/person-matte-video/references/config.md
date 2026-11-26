# Project config

One JSON file per project. Relative paths are relative to the file. Only `frames` is required; without `scenes`
the whole clip is one scene with background `"keep"` (mattes work, the composite equals the camera).

```json
{
  "frames": "frames/%05d.png",
  "fps": 30,
  "work": "work",
  "scenes": [
    {"name": "intro",   "start": 0,   "end": 40,  "background": "keep"},
    {"name": "styleA",  "start": 40,  "end": 160, "background": "bg/style_a.png"},
    {"name": "styleB",  "start": 160, "end": 300, "background": "bg/style_b/%05d.png"}
  ],
  "matte": {
    "model": "birefnet-general-lite",
    "key_stride": 3,
    "per_frame": [[120, 136]],
    "zoom_boxes": [{"frames": [200, 240], "box": [800, 600, 1040, 840], "mode": "max"}],
    "x_range": [400, 1500]
  },
  "refine": {
    "reference": null,
    "clean_plate": "bg/plate.png",
    "shadow_veto": true, "shadow_ratio": 0.85, "shadow_veto_skip": [[200, 240]],
    "hole_fill": true, "hole_max_area": 900
  },
  "stabilize": {"radius": 8, "frame_sigma": 6.0, "mask_sigma": 0.2,
                "overrides": [{"frames": [160, 300], "mask_sigma": 0.5}]},
  "roto": "roto.json",
  "composite": {
    "edge_decontaminate": true,
    "detail_from": null, "detail_sigma": 2.5,
    "shadow": {"enabled": true, "depth": 0.4, "tint": [0.8, 0.85, 0.95]},
    "shade_regions": [{"frames": [200, 240], "box": [780, 640, 1060, 820], "strength": 0.8,
                       "tint": [0.6, 0.5, 0.45], "dark_below": 70, "ramp": [200, 206], "ramp_out": [234, 240]}],
    "fringe_regions": [{"frames": [40, 160], "box": [1100, 700, 1220, 800], "threshold": 35}]
  }
}
```

| key | meaning | default |
|---|---|---|
| `frames` | camera frames, printf pattern; any start number | required |
| `fps` | frame rate for encoding (`encode.py --project`); `extract_frames.py` prints the source value | 30 |
| `work` | folder for intermediate and output frames | `work` |
| `scenes[]` | `name`, `start`, `end` (exclusive; clamped to the clip), `background`: image, `%05d` pattern or `"keep"` | one scene, `"keep"` |
| `scenes[].background_start` | for a pattern: index of the background frame shown at the scene's first frame (else patterns use the camera frame number) | camera numbering |
| `matte.model` | rembg model name; keep it explicit | `birefnet-general-lite` |
| `matte.key_stride` | BiRefNet every N frames per scene (plus each scene's last frame) | 3 |
| `matte.per_frame` | `[a,b)` ranges keyed on every frame (fast hands, turns) | `[]` |
| `matte.zoom_boxes` | re-run on a 1024 px zoom of a box, on key frames only (add the range to `per_frame` to zoom every frame); `mode`: `max` adds, `replace` overrides | `[]` |
| `matte.x_range` | only run the model on this column range of wide frames | whole width |
| `refine.reference` | approved earlier matte or RGBA cut-out to gate to (`%05d`) | none |
| `refine.clean_plate` | background without the person, same size and framing | none |
| `refine.shadow_veto` / `shadow_ratio` | drop semi-transparent cast shadow where camera/plate < ratio (needs plate; a solidly matted shadow needs roto `sub`) | false / 0.85 |
| `refine.shadow_veto_skip` | ranges where it must not run (a limb in shade) | `[]` |
| `refine.hole_fill` / `hole_max_area` | fill enclosed holes smaller than this many px (needs plate) | true / 900 |
| `stabilize.radius` | frames averaged each side | 8 |
| `stabilize.frame_sigma` | camera-difference tolerance (8-bit levels) | 6 |
| `stabilize.mask_sigma` | matte-difference guard: raise for still parts over similar-colour ground, lower if moving dark parts ghost | 0.2 |
| `stabilize.overrides` | `[{"frames":[a,b], "mask_sigma": x}]` | `[]` |
| `roto` | path of the roto shapes file (below) | none |
| `composite.edge_decontaminate` | remove the old background from edge pixels | true |
| `composite.detail_from` / `detail_sigma` | graded frames (same size): colour from them, detail from the camera | none / 2.5 |
| `composite.shadow` | `enabled`, `depth`, `tint` (B,G,R share of darkening; match the new palette); needs plate | off |
| `composite.shade_regions` | paint the camera's shade into the new background around a part resting in shade; `ramp`/`ramp_out` fade | `[]` |
| `composite.fringe_regions` | lower alpha where the graded version's edge carries its old background; needs `detail_from` | `[]` |

## Roto shapes (`roto.json`)

```json
{"shapes": [
  {"name": "hand", "mode": "add", "soft": 1.0, "colour_from": "camera",
   "fade": {"42": 0.3, "43": 0.6, "44": 0.85},
   "keys": {"42": [[100, 200], [140, 196], [150, 230], [104, 236]],
            "50": [[106, 202], [146, 198], [156, 232], [110, 238]]}}
]}
```
`mode`: `add` forces the shape into the matte, `sub` out of it. Every key needs the same number of vertices; frames
between keys interpolate linearly; the shape exists from its first to its last key. `fade` sets opacity for the
listed frames only (inside the key span, not interpolated; others are 1). `colour_from: camera` (add shapes, with
`composite.detail_from` only) takes those pixels from the camera, shifted by the local grade offset - for parts the
graded version painted over.

Work folders: `work/keys` (8-bit keys), `work/matte_raw`, `work/matte_refined`, `work/matte` (16-bit, before roto),
`work/out` (rendered frames), `work/interp_suggest.json`. All `%05d` sources (background, `detail_from`,
`refine.reference`) must be numbered like the camera frames, except backgrounds with `background_start`.
