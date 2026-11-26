"""Numbered PNG frames -> H.264 MP4 (BT.709, yuv420p), with the ffmpeg bundled in imageio-ffmpeg.

profiles:
  master : crf 14, slow, film tune, no audio track
  social : High@4.1, crf 15, max 20 Mb/s, GOP 1 s, AAC audio - what phones and social apps handle well;
           written as <out_base>_social.mp4. Audio: the track of --audio (padded with silence or cut to the video
           length), or silence.
Frame size is cropped to even numbers (yuv420p needs it). The frame rate comes from --fps, or from the project
config ("fps", default 30) with --project; the first frame index is detected from the pattern; a gap in the
numbering stops the script (ffmpeg would silently end the video there).

usage: python encode.py "work/out/%05d.png" out_base [--project project.json | --fps 30] [--profiles social]
                        [--audio source.mp4] [--overwrite]
Existing output files are never replaced without --overwrite; the output can never be the --audio source.
Relative paths on the command line are relative to the current folder.
"""
import argparse, json, os, re, subprocess, sys
import imageio_ffmpeg

sys.path.insert(0, os.path.dirname(__file__))
from pmv_common import pattern_indices

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("pattern")
ap.add_argument("out_base")
ap.add_argument("--fps", type=float, default=None)
ap.add_argument("--project", default=None, help="read fps from this project config")
ap.add_argument("--profiles", default="social", help="comma list: master,social")
ap.add_argument("--audio", default=None, help="audio source for the social profile (a video or audio file)")
ap.add_argument("--overwrite", action="store_true", help="replace output files that already exist")
a = ap.parse_args()
fps = a.fps
if fps is None and a.project:
    fps = json.load(open(a.project, encoding="utf-8")).get("fps")
    if fps is None:
        fps = 30
        print("note: no 'fps' in %s -> 30" % a.project, file=sys.stderr)
if fps is None:
    raise SystemExit("give --fps or --project (frame rate of the source; check it before encoding)")
ix = pattern_indices(a.pattern)
if not ix:
    raise SystemExit("no frames found for " + a.pattern)
gaps = sorted(set(range(ix[0], ix[-1] + 1)) - set(ix))
if gaps:
    raise SystemExit("frame numbering has gaps (missing %s) - render them first" % gaps[:10])
if a.audio and not os.path.exists(a.audio):
    raise SystemExit("audio source not found: " + a.audio)
FF = imageio_ffmpeg.get_ffmpeg_exe()


def target(path):
    """Refuse to overwrite an existing file (unless --overwrite) and never write onto the audio source."""
    if a.audio and os.path.exists(path) and os.path.samefile(path, a.audio):
        raise SystemExit("output %s is the --audio source - choose another output name" % path)
    if os.path.exists(path) and not a.overwrite:
        raise SystemExit("%s already exists - choose another name or pass --overwrite" % path)
    return path


dur = "%.6f" % (len(ix) / fps)
COL = ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
X = ["-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off"]
VF = ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2,scale=out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p,setsar=1"]
_m = list(re.finditer(r"%0?\d*d", a.pattern))[-1]          # the frame field; any other '%' (folder names) -> '%%'
ff_pattern = a.pattern[:_m.start()].replace("%", "%%") + _m.group(0) + a.pattern[_m.end():].replace("%", "%%")
IN = ["-framerate", str(fps), "-start_number", str(ix[0]), "-i", ff_pattern]
for p in a.profiles.split(","):
    if p == "master":
        if a.audio:
            print("note: the master profile has no audio; --audio is used by 'social' only", file=sys.stderr)
        out = target(a.out_base + ".mp4")
        subprocess.run([FF, "-y", "-loglevel", "error", *IN, *VF, *COL, *X, "-c:v", "libx264", "-crf", "14", "-tune", "film",
                        "-preset", "slow", "-movflags", "+faststart", out], check=True)
    elif p == "social":
        out = target(a.out_base + "_social.mp4")
        has_audio = False
        if a.audio:
            probe = subprocess.run([FF, "-hide_banner", "-i", a.audio], capture_output=True, text=True).stderr
            has_audio = "Audio:" in probe
            if not has_audio:
                print("note: %s has no audio stream -> silent track" % a.audio, file=sys.stderr)
        src = ["-i", a.audio] if has_audio else ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
        subprocess.run([FF, "-y", "-loglevel", "error", *IN, *src, "-map", "0:v", "-map", "1:a:0", *VF, *COL, *X,
                        "-af", "apad", "-t", dur,                 # the video decides the length; audio padded or cut
                        "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.1", "-preset", "slow", "-tune", "film",
                        "-crf", "15", "-maxrate", "20M", "-bufsize", "40M", "-g", str(int(round(fps))),
                        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", out], check=True)
    else:
        raise SystemExit("unknown profile " + p)
    print("encoded", p, "fps", fps, "frames", len(ix))
