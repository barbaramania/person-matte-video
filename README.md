# person-matte-video

An agent skill (Claude Code, Codex and other Agent Skills clients) that keeps a real person from video footage over
a new or repainted background with a stable, clean matte - and helps fix the usual problems: a matte that jumps or
flickers, limbs cut off in shadow, the background showing through, haloes, a person who looks softer than in the
original. Everything runs locally in Python; the agent reads `SKILL.md` and drives the scripts.

## Install

- Claude Code: `/plugin marketplace add barbaramania/person-matte-video`, then
  `/plugin install person-matte-video@person-matte-video` (or copy `skills/person-matte-video` to `~/.claude/skills/`).
- Codex and other Agent Skills clients: copy `skills/person-matte-video` to `~/.agents/skills/`.
- Python 3.12+: `pip install -r skills/person-matte-video/requirements.txt` (a virtual environment is recommended).
- Self-check without any real footage: `python skills/person-matte-video/tests/test_pipeline.py` (add `--model` to run the neural matte too).

## What it downloads and sends

- On the first neural run, rembg downloads the BiRefNet-general-lite model (about 220 MB) from the rembg GitHub
  releases (`github.com/danielgatis/rembg/releases`) into rembg's model folder; rembg checks the first download against a fixed MD5 checksum. The skill
  always names this model explicitly.
- `pip install` downloads the packages in `requirements.txt` from PyPI.
- Nothing else goes over the network. Frames, mattes and videos stay on your machine; the skill tells the agent never
  to upload footage of a person without that person's consent.

## Example requests

- "Cut me out of `walk.mp4` and put me into `painting.png`; keep my face exactly as it is."
- "In this composite the edge of the jacket shimmers around 0:10 - here is a screenshot. Fix it."
- "The fingers on the keyboard disappear in the new version; compare with the original and fix it."

## Licence

MIT (see `LICENSE`). Third-party components and their licences: `skills/person-matte-video/THIRD_PARTY_NOTICES.md`.
Issues and questions: open an issue in this repository.
