"""One-off: photograph every (tilt, step) spot the ceiling cam can reach with ptzctl, for labelling areas.
usage: ptzmap.py OUTDIR [tilt_s ...]"""
import json, subprocess, sys, threading, time
from pathlib import Path

import cv2
import numpy as np

from ptzctl import Ptz

HERE = Path(__file__).parent
CFG = json.loads((HERE / "config.json").read_text())
CAM = CFG["cameras"][0]
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
TILTS = [float(t) for t in sys.argv[2:]] or [2.7, 5.4]
STEPS = 11

latest = {"f": None, "t": 0.0}


def reader():
    cmd = [CFG["ffmpeg"], "-hide_banner", "-loglevel", "quiet", "-rtsp_transport", "tcp", "-i", CAM["url"],
           "-vf", "fps=4,scale=640:360", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    while True:                                   # the camera drops RTSP sometimes; reconnect
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        while True:
            b = p.stdout.read(640 * 360 * 3)
            if len(b) < 640 * 360 * 3:
                break
            latest["f"], latest["t"] = np.frombuffer(b, np.uint8).reshape(360, 640, 3), time.time()
        p.kill()
        time.sleep(1)


def grab():
    t0 = time.time()
    while latest["t"] < t0:
        time.sleep(0.1)
    return latest["f"]


threading.Thread(target=reader, daemon=True).start()
ptz = Ptz(CAM["url"], grab)
for tilt in TILTS:
    for step in range(STEPS + 1):
        ptz.goto(tilt, step)
        time.sleep(1.0)
        name = f"t{tilt:03.1f}_s{step:02d}.jpg"
        cv2.imwrite(str(OUT / name), grab())
        print(name, flush=True)
