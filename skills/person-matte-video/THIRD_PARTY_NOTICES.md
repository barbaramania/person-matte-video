# Third-party components

The skill's own code is MIT-licensed. It does not bundle third-party code or model weights; it installs or
downloads the following at run time. Their licences apply to them.

| Component | Used for | Licence | Source |
|---|---|---|---|
| rembg | running the matte model | MIT | https://github.com/danielgatis/rembg |
| BiRefNet (general-lite weights, ONNX export distributed by rembg) | the neural person matte | MIT (BiRefNet code and model cards) | https://github.com/ZhengPeng7/BiRefNet |
| ONNX Runtime | model inference | MIT | https://github.com/microsoft/onnxruntime |
| OpenCV (opencv-python-headless) | image processing, optical flow | Apache-2.0 | https://github.com/opencv/opencv-python |
| NumPy | arrays | BSD-3-Clause | https://numpy.org |
| Pillow | image hand-off to rembg | MIT-CMU (HPND) | https://python-pillow.org |
| imageio-ffmpeg | bundled ffmpeg binary for frame extraction and encoding | BSD-2-Clause (package); the ffmpeg binary it ships is LGPL/GPL | https://github.com/imageio/imageio-ffmpeg |

Notes
- rembg's own default model (when no model is named) has a different, non-commercial licence; this skill always
  requests `birefnet-general-lite` explicitly.
- The statement that rembg's `birefnet-general-lite` ONNX file is an export of BiRefNet comes from its name and the
  rembg source; check the upstream licences yourself before commercial use. This list is not legal advice.
