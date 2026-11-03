"""Ceiling-cam positioning without ONVIF presets.

The camera only supports ContinuousMove (no position feedback, no Absolute/Relative moves, and the
app's presets are not exposed over ONVIF). So: drive into the pan stop and the floor-side tilt stop
("home"), then reach a spot by one tilt move plus N fixed-length pan steps. Same routine every time
= the same view every time.
"""
import logging
import os, time

import cv2
import numpy as np
import onvif
from onvif import ONVIFCamera
from zeep.transports import Transport

WSDL = os.path.join(os.path.dirname(os.path.dirname(onvif.__file__)), "wsdl")
if not os.path.isdir(WSDL):
    WSDL = os.path.join(os.path.dirname(onvif.__file__), "wsdl")

STEP_S = 2.0          # one pan step
FLOOR = 1.0           # +tilt drives this (ceiling-mounted) cam toward its floor-side stop


class Ptz:
    def __init__(self, url, grab):
        """grab() must return a fresh BGR frame (any size)."""
        ip = url.split("@")[1].split(":")[0]
        user, pw = url.split("//")[1].split("@")[0].split(":")
        self.svc = ONVIFCamera(ip, 8899, user, pw, WSDL, transport=Transport(timeout=5, operation_timeout=5)).create_ptz_service()
        self.tok = "Profile_token1"
        self.grab = grab
        self.at = None                     # (tilt_s, steps) we are parked at, None = unknown

    def _call(self, fn, arg, tries=3):
        """The camera's control port often stalls for a moment; one slow reply must not end a sweep."""
        for i in range(tries):
            try:
                return fn(arg)
            except Exception as e:
                if i == tries - 1:
                    raise
                logging.getLogger("dogcam").warning("ptz: %s failed (%s), retrying", getattr(fn, "__name__", "call"), type(e).__name__)
                time.sleep(1)

    def move(self, x, y, s):
        self._call(self.svc.ContinuousMove, {"ProfileToken": self.tok, "Velocity": {"PanTilt": {"x": x, "y": y}}})
        time.sleep(s)
        self._call(self.svc.Stop, {"ProfileToken": self.tok, "PanTilt": True})
        time.sleep(1.5)

    def _gray(self):
        return cv2.cvtColor(cv2.resize(self.grab(), (640, 360)), cv2.COLOR_BGR2GRAY).astype(np.float32)

    def _run_to_stop(self, x, y, limit=40):
        win = cv2.createHanningWindow((640, 360), cv2.CV_32F)
        prev, t = self._gray(), 0
        while t < limit:
            self.move(x, y, 1.0)
            t += 1
            cur = self._gray()
            (dx, dy), _ = cv2.phaseCorrelate(prev, cur, win)   # picture shift; ignores colour-cycling lights
            if np.hypot(dx, dy) < 4:
                return
            prev = cur

    def home(self):
        self._run_to_stop(-1.0, 0)
        self._run_to_stop(0, FLOOR)
        self.at = (0.0, 0)

    def goto(self, tilt_s, steps, ref=None):
        """Park at a mapped spot. Re-homes unless we can get there by stepping right on the same tilt.
        With ref (that spot's photo features) it then nudges left/right until the view lines up."""
        if not (self.at and self.at[0] == tilt_s and self.at[1] <= steps):
            self.home()
            if tilt_s:
                self.move(0, -FLOOR, tilt_s)
            self.at = (tilt_s, 0)
        for _ in range(steps - self.at[1]):
            self.move(1.0, 0, STEP_S)
        self.at = (tilt_s, steps)
        for _ in range(3 if ref else 0):
            off = offset(features(self.grab()), ref)
            n = 0 if off is None else int(round(off[0] / STEP_PX))
            if n == 0:
                break
            for _ in range(min(abs(n), 3)):
                self.move(np.sign(n) * 1.0, 0, STEP_S)
            # self.at stays the nominal spot: step counts drift, the picture is what we trust


STEP_PX = 104         # one pan step moves the 640px-wide view this far (measured)
_orb = cv2.ORB_create(1500)
_bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def features(frame):
    g = cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2GRAY)
    return _orb.detectAndCompute(g, None)


def offset(cur, ref):
    """Where the current view's centre lands in the reference photo, as (dx, dy) px; None = no overlap."""
    (ka, da), (kb, db) = cur, ref
    if da is None or db is None:
        return None
    m = [a for a, b in (p for p in _bf.knnMatch(da, db, k=2) if len(p) == 2) if a.distance < 0.75 * b.distance]
    if len(m) < 12:
        return None
    H, inl = cv2.findHomography(np.float32([ka[a.queryIdx].pt for a in m]),
                                np.float32([kb[a.trainIdx].pt for a in m]), cv2.RANSAC, 6.0)
    if H is None or inl.sum() < 25:
        return None
    c = cv2.perspectiveTransform(np.float32([[[320, 180]]]), H)[0, 0]
    return float(c[0] - 320), float(c[1] - 180)


def identify(frame, refs):
    """Name of the mapped spot whose photo is centred closest to what the camera sees now."""
    cur = features(frame)
    d = {}
    for name, ref in refs.items():
        o = offset(cur, ref)
        if o is not None:
            d[name] = np.hypot(*o)
    best = min(d, key=d.get, default=None)
    return best if best is not None and d[best] < 160 else None
