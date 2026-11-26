# Symptom -> cause -> fix

Always locate the frame first (`locate_screenshot.py`) and look at the matte value, the camera pixel and the
background layer at the bad spot before choosing a fix.

| Typical report | Likely cause | Fix |
|---|---|---|
| Matte jitters on a still part (a leg, foot, resting hand) | the neural edge is redrawn slightly differently each frame | `matte_stabilize.py`; check with `jitter.py` (should drop toward 0) |
| Still edges keep boiling after stabilising, esp. dark clothing on a light ground | `mask_sigma` guard too strict | raise `mask_sigma` for that range (e.g. 0.5) via `stabilize.overrides` |
| Semi-transparent double edge / ghost on a moving dark limb (dark clothing over a dark shadow) | stabiliser averaged across real motion the camera difference could not see | lower `mask_sigma` for that range; it is the guard against exactly this |
| Doubled, ghosted arm or hand during fast motion | flow interpolation between keys that disagree | add the frames from `work/interp_suggest.json` to `matte.per_frame` |
| Fingers or another small part missing | the full-frame model loses small parts | `matte.zoom_boxes` on that part; if still lost, roto |
| A hand or foot in shadow is cut off | shadow veto treats skin in shade as cast shadow; models also see shaded skin as ground | `refine.shadow_veto_skip` for those frames; roto the shaded part with `colour_from: camera` |
| The shaded part has the right shape but still reads as a cut-out | in the camera it rests in shade; the new background is lit there | `composite.shade_regions` to paint the camera's shade into the background. Do not relight the part to skin tone: it contradicts the light in the original footage |
| Background visible through or next to a limb | (a) the edge of the person layer carries the OLD background of a graded version (matte ~0.8-1.0 there), or (b) the new background itself has a gap there, or a shadow tint that reads as a hole | (a) `composite.fringe_regions` box there; (b) fix the background plate, or pick a `shadow.tint` that matches its palette |
| Halo / light or dark rim around the person on the new background | mixed edge pixels still contain the old background | keep `edge_decontaminate`; if a dark outline remains, the graded source has a dark rim |
| The person looks softer than in the original | the person's pixels come from a resampled/compressed grade | `composite.detail_from` = that grade; camera detail is added back (check with `sheets.py sharp`) |
| A gap between limbs shows the camera background | the matte filled a real gap | roto `sub` shape for that gap; do not use global edge fixes for it |
| A sudden pop where a fix starts or ends | a range switches on/off in one frame | fade over 2-4 frames (`roto fade`, `shade_regions.ramp` / `ramp_out`), or start the range at a cut |
| No visible change after a fix | the fix touched the wrong layer or the wrong frames | locate the reported frame again; diff old vs new output at that box; show 2-3 options next to the original |

Notes
- Do not average or interpolate across scene cuts; split scenes at every cut and style change.
- Keep any per-spot fix box-limited and frame-limited. Global versions of local fixes cause regressions elsewhere
  (camera background leaking into real gaps, photo texture inside a painted background).
- Replacing a contaminated edge with camera pixels brings real-world texture and grain into a painting;
  lowering alpha so the painted background shows is usually cleaner.
