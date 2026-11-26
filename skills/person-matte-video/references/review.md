# Review before sending a version

## Material

For each flagged place build, with `sheets.py`:
- `compare` crops: camera | previous version | new version, for 5-8 frames across the range (2-2.5x);
- `strip`: the new version, every frame of the range, for flicker;
- 2-4 full frames of the new version for phone-size judgement;
- `grid` crops (brightened) when the question is the shape of something in shadow.

Measure with `jitter.py` per place (old vs new) and, if the person's pixels come from another version,
`sheets.py sharp` on a head crop against the camera.

## Lenses (one reviewer each, run in parallel)

1. Viewer on a phone at normal speed: does the flagged problem still read? anything new that catches the eye?
2. Compositor at pixel level: edges, haloes, hard boundaries of a fix box, colour mismatch, anything changed that
   should not have (diff old vs new outside the fix).
3. Temporal: pops where a fix starts/ends, flicker, crawling texture (strip + consecutive crops).
4. Colour / light: does the person still sit in the scene's light; does a painted shadow look painted.
5. Identity (whenever face pixels changed): features, proportions and expression identical to the camera; no
   double contours from misregistration.

Prompt each reviewer with: what the owner reported (their words), what the fix does, where the images are, "try to
refute that it is fixed; give frame numbers and severity (blocker / visible / minor); do not modify files".
Verify every non-minor finding with a second reviewer told to refute it before acting on it.

## Report to the owner

Short, in their language: what changed per place, the numbers (before -> after), what reviewers found and what
remains, what was not verified. Do not claim a fix you did not see in the rendered frames.
