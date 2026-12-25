"""Dog tracker: local dog detection on the RTSP cams -> rare state-change pushes via ntfy.

Nothing here calls a cloud AI. YOLO (dog/person) and CLIP (mess check) run on this PC;
ntfy.sh only carries the phone push.

Notifies on: nap start, wake up (merged with where she went), outdoor out / back in,
and immediately on a likely puke / bile / poop spot on the floor.
"""
import json, logging, os, subprocess, threading, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")       # CLIP weights are cached; start fine without internet
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import requests
from ultralytics import YOLO

HERE = Path(__file__).parent
CFG = json.loads((HERE / "config.json").read_text())
STATE = HERE / "state.json"                          # inside/outside survives restarts
W, H = 1280, 720                                   # analysis resolution
CONF = CFG.get("min_conf", 0.45)
NAP_S = CFG.get("nap_min", 15) * 60                # still this long = napping
OUT_CONFIRM_S = CFG.get("out_confirm_s", 90)       # quick peeks outside are not reported
OUT_PHOTO_WAIT_S = CFG.get("out_photo_wait_s", 90)  # after that, wait up to this long for a shot showing her face
GOOD_FACE = CFG.get("good_face", 0.2)              # face score that counts as a good photo
POST_MIN_FACE = CFG.get("post_min_face", 0.01)
IN_GONE_S = CFG.get("in_gone_s", 300)              # outdoor cam empty this long = she came in
FLAP_MOTION = CFG.get("flap_motion", 8.0)          # mean pixel change in the flap = flap moving
MESS_P = CFG.get("mess_p", 0.55)                   # CLIP probability needed for a mess alert
PERSON, CAT, DOG, SHEEP = 0, 15, 16, 18
PERSON_IS_DOG_MEDIAN = CFG.get("person_is_dog_median", 0.35)

logging.basicConfig(filename=HERE / "dogcam.log", level=logging.INFO,
                    format="%(asctime)s %(threadName)s %(message)s", force=True)
log = logging.getLogger()
for noisy in ("httpx", "open_clip", "root.open_clip", "huggingface_hub", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

yolo = YOLO(str(HERE / "yolo11s.pt"))
yolo_lock = threading.Lock()


def dur(s):
    m = int(s // 60)
    return f"{m // 60}h {m % 60}m" if m >= 60 else f"{m}m"


def for_how_long(s):
    """Duration for a message: "under a minute" instead of "0m"."""
    return "under a minute" if s < 60 else dur(s)


def clock(t):
    return time.strftime("%I:%M %p", time.localtime(t)).lstrip("0")


def place(area):
    """'on the outdoor' / 'in the kitchen' - patrol names like 'the apartment' already have 'the'."""
    a = str(area).strip()
    a = a[4:] if a.lower().startswith("the ") else a
    return f"on the {a}" if "outdoor" in a.lower() else f"in the {a}"


NTFY_MAX = 1_900_000


def phone_gif(gif):
    """The same clip, shrunk under NTFY_MAX for the phone. None if it will not fit."""
    if len(gif) <= NTFY_MAX:
        return gif
    src, out = HERE / "dog_phone_in.gif", HERE / "dog_phone.gif"
    try:
        src.write_bytes(gif)
        for width, fps in ((480, 10), (400, 8), (320, 8), (260, 6)):
            vf = (f"fps={fps},scale={width}:-2:flags=lanczos,split[a][b];"
                  "[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3")
            subprocess.run([CFG["ffmpeg"], "-hide_banner", "-loglevel", "error", "-i", str(src),
                            "-vf", vf, "-loop", "0", "-y", str(out)], timeout=90, check=True)
            data = out.read_bytes()
            if len(data) <= NTFY_MAX:
                log.info("phone GIF: %d KB -> %d KB (%d px, %d fps)", len(gif) // 1024, len(data) // 1024, width, fps)
                return data
        log.info("phone GIF: still %d KB at 260 px, sending the photo", len(data) // 1024)
    except Exception as e:
        log.warning("phone GIF shrink failed: %s", e)
    finally:
        src.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
    return None


def private_post(title, msg, frame=None, gif=None, hook=None):
    """"Gifs don't work on ntfy. Maybe webhook a dm to my discord? Full GIF, else the photo, else text. Returns True when Discord took it."""
    hook = hook or CFG.get("private_webhook")
    if not hook:
        return False
    body = {"content": f"<@{CFG.get('private_user', '100000000000000001')}> **{title}**\n{msg}",
            "allowed_mentions": {"users": [CFG.get('private_user', '100000000000000001')]}}
    tries = []
    if gif:
        tries.append((gif, "dog.gif"))
    if frame is not None:
        tries.append((None, "dog.jpg"))
    tries.append((None, None))
    for data, name in tries:
        try:
            if name == "dog.jpg":
                data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
            files = {"files[0]": (name, data)} if name else None
            r = requests.post(hook, data={"payload_json": json.dumps(body)}, files=files, timeout=60)
            if r.ok:
                if name != tries[0][1]:
                    log.info("private channel: sent with %s instead", name or "text only")
                return True
            log.warning("private channel refused %s: HTTP %d %s", name or "text", r.status_code, r.text[:160])
        except Exception as e:
            log.warning("private channel failed (%s): %s", name or "text", e)
    return False


def notify(title, msg, frame=None, priority=3, tags="dog", actions=None, gif=None, cam=None):
    log.info("NOTIFY %s | %s", title, msg)
    # TEMPORARY: can't install apps on the iPhone, so the living room cam's Dog
    # alerts (nap / wake / puke; not person alerts) are ALSO copied to the user's "Dog" Discord
    # webhook (CFG indoor_webhook) until CFG indoor_webhook_until. Nothing else changes: ntfy is sent
    # exactly as before. Delete indoor_webhook from config.json to stop it early.
    hook = CFG.get("indoor_webhook")
    if (hook and cam is not None and cam.name == CFG.get("indoor_webhook_cam", "Living room")
            and time.time() < time.mktime(time.strptime(CFG.get("indoor_webhook_until", "2000-01-01 00:00"), "%Y-%m-%d %H:%M"))):
        threading.Thread(target=private_post, args=(title, msg, frame, gif, hook), daemon=True).start()
    if CFG.get("private_webhook"):
        def both():
            sent = private_post(title, msg, frame, gif)
            # ntfy stops (user's choice), except alerts with buttons (That's me / false alarm /
            # Discord on-off): webhooks cannot carry buttons, so those keep a text-only ntfy copy.
            # If Discord failed, ntfy (text + photo) is the fallback so nothing is lost.
            if actions or not sent:
                _ntfy(title, msg, None if sent else frame, priority, tags, actions, None)
        threading.Thread(target=both, daemon=True).start()
        return
    _ntfy(title, msg, frame, priority, tags, actions, gif)


def _ntfy(title, msg, frame=None, priority=3, tags="dog", actions=None, gif=None):
    headers = {"Title": title, "Message": msg, "Priority": str(priority), "Tags": tags}
    if actions:
        headers["Actions"] = actions

    def jpg():
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def send():
        tries = []
        small = phone_gif(gif) if gif else None
        if small:
            tries.append((small, "dog.gif"))
        if frame is not None:
            tries.append((None, "dog.jpg"))
        tries.append((b"", None))                  # text alone, last resort
        for data, name in tries:
            try:
                if name == "dog.jpg":
                    data = jpg()
                h = dict(headers)
                if name:
                    h["Filename"] = name
                r = requests.put(f"https://ntfy.sh/{CFG['ntfy_topic']}", data=data, headers=h, timeout=30)
                if r.ok:
                    if name != tries[0][1]:
                        log.info("ntfy: sent with %s instead", name or "text only")
                    return
                log.warning("ntfy refused %s (%d KB): HTTP %d %s", name or "text", len(data) // 1024,
                            r.status_code, r.text[:160].replace("\n", " "))
            except Exception as e:
                log.warning("ntfy failed (%s): %s", name or "text", e)
        log.warning("ntfy: alert not delivered: %s", title)
    threading.Thread(target=send, daemon=True).start()


def with_wx(title):
    """Title plus the outside temperature, the same text the Discord posts carry."""
    try:
        wx = Discord.weather()
    except Exception:
        wx = None
    return f"{title} \u00b7 {wx}" if wx else title


class OutdoorBuffer:
    """The last 10 minutes of outdoor video, kept in RAM. GIFs used to be a fresh 4 s recording started *after* the alert was confirmed, by which time
    she had often walked out of view, so the clip was an empty outdoor. Now the GIF is cut from
    this buffer at the moment the detector actually saw her. If the buffer is down, GIFs fall back to the old live recording.
    """
    DIR = Path("/dev/shm/dogcam-outdoor")
    KEEP_S = 1800                               # 30 min (~150 MB): came-back posts need her last minutes outside
    proc = None

    @classmethod
    def run(cls):
        url = next((c["url"] for c in CFG["cameras"] if c.get("area") == "outdoor"), None)
        if not url:
            return
        cls.DIR.mkdir(parents=True, exist_ok=True)
        for f in cls.DIR.glob("seg_*.ts"):
            f.unlink(missing_ok=True)
        while True:
            try:
                cls.proc = subprocess.Popen(
                    [CFG["ffmpeg"], "-hide_banner", "-loglevel", "error", "-rtsp_transport", "tcp",
                     "-timeout", "10000000", "-i", url, "-an", "-c", "copy", "-f", "segment",
                     "-segment_time", "2", "-reset_timestamps", "1", "-strftime", "1",
                     str(cls.DIR / "seg_%Y%m%d-%H%M%S.ts")],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                log.info("outdoor buffer recording")
                while cls.proc.poll() is None:
                    time.sleep(15)
                    old = time.time() - cls.KEEP_S
                    for t0, f in cls.segments(include_open=True):
                        if t0 < old:
                            f.unlink(missing_ok=True)
                log.info("outdoor buffer stopped (exit %s), restarting in 10s", cls.proc.returncode)
            except Exception as e:
                log.warning("outdoor buffer failed: %s", e)
            time.sleep(10)

    @classmethod
    def segments(cls, include_open=False):
        out = []
        for f in cls.DIR.glob("seg_*.ts"):
            try:
                out.append((time.mktime(time.strptime(f.stem[4:], "%Y%m%d-%H%M%S")), f))
            except ValueError:
                pass
        out.sort()
        return out if include_open else out[:-1]      # the newest one is still being written

    @classmethod
    def cut(cls, t, before=1.5, length=4):
        """Concat-list input args covering t-before .. t-before+length, or None."""
        a = t - before
        b = a + length
        for _ in range(15):                          # the end may still be recording: wait up to ~30 s
            alls = cls.segments(include_open=True)   # done when the segment being written began after b
            if alls and alls[-1][0] >= b:
                break
            time.sleep(2)
        segs = cls.segments()
        if not segs or segs[0][0] > a:
            return None
        starts = [s for s, _ in segs]
        i = max(k for k, s in enumerate(starts) if s <= a)
        pick = [f for s, f in segs[i:] if s < b + 1]
        if not pick:
            return None
        lst = cls.DIR / "cut.txt"
        lst.write_text("".join(f"file '{f}'\n" for f in pick))
        return ["-f", "concat", "-safe", "0", "-i", str(lst), "-ss", f"{a - starts[i]:.2f}", "-t", str(length)]


def gif_times(cam, t0, t1, first=None, n=6):
    """When to cut GIFs from: the photo's own moment first, then the best other shots of her in the
    window (no person in frame), at least 8 s apart, newest buffer only."""
    lo = max(t0, time.time() - OutdoorBuffer.KEEP_S + 10)
    with cam.lock:
        shots = sorted(((e[1], e[2]) for e in cam.album if lo <= e[2] <= t1 and not e[5]), reverse=True)
    out = [first] if first and first >= lo else []
    for _, t in shots:
        if all(abs(t - u) >= 8 for u in out):
            out.append(t)
        if len(out) >= n:
            break
    return out


def spare_times(t0, t1, n=3):
    """Last-resort GIF moments when none of the shots of her works: evenly spread over the window
    (newest first). An empty outdoor is fine here; the person check still applies."""
    lo = max(t0, time.time() - OutdoorBuffer.KEEP_S + 10)
    hi = min(t1, time.time() - 6)
    if hi <= lo:
        return []
    return [hi - (hi - lo) * k / n for k in range(n)]


class PersonCheck:
    """Second opinion on outdoor "Person on camera" alerts from Claude Sonnet. YOLO often calls Dog's tail or back
    a person. The alert still goes out at once; Sonnet looks at the same photo (rules in
    CLAUDE.md, "Person-alert check") and, if it was Dog or nothing, a follow-up says so."""
    DIR = HERE / "person_checks"
    # Living room cam too, for a week only. After this date it is outdoor-only again.
    INDOOR_UNTIL = time.mktime((2026, 11, 20, 23, 59, 0, 0, 0, -1))

    @classmethod
    def wanted(cls, area):
        return "outdoor" in str(area).lower() or time.time() < cls.INDOOR_UNTIL
    CLAUDE = str(Path.home() / ".local" / "bin" / "claude")
    busy = threading.Lock()

    @classmethod
    def start(cls, cam_name, area, pic, t):
        if not cls.busy.acquire(blocking=False):
            log.info("person check: one already running, skipped")
            return
        try:
            cls.DIR.mkdir(exist_ok=True)
            path = cls.DIR / time.strftime("%Y%m%d-%H%M%S.jpg", time.localtime(t))
            cv2.imwrite(str(path), pic, [cv2.IMWRITE_JPEG_QUALITY, 90])
        except Exception as e:
            cls.busy.release()
            log.warning("person check: could not save photo: %s", e)
            return
        threading.Thread(target=cls._run, args=(cam_name, area, path, t), name="person-check", daemon=True).start()

    @classmethod
    def _run(cls, cam_name, area, path, t):
        verdict, reason = "unsure", ""
        try:
            prompt = (f"A DogCam 'Person on camera' alert just fired on the {cam_name} ({area}). "
                      f"Read the photo {path} and judge it using the 'Person-alert check' section of "
                      "CLAUDE.md. Reply with exactly one JSON line: "
                      '{"verdict": "person|dog|nothing|unsure", "reason": "<one short sentence>"}')
            r = subprocess.run([cls.CLAUDE, "-p", prompt, "--model", "sonnet", "--allowedTools", "Read",
                                "--output-format", "text"], cwd=str(HERE), capture_output=True,
                               text=True, timeout=240)
            line = next((l for l in reversed(r.stdout.strip().splitlines()) if l.strip().startswith("{")), "")
            out = json.loads(line) if line else {}
            if out.get("verdict") in ("person", "dog", "nothing", "unsure"):
                verdict, reason = out["verdict"], str(out.get("reason", ""))[:200]
            else:
                log.warning("person check: no verdict (exit %s): %s", r.returncode, (r.stdout or r.stderr)[-300:])
        except Exception as e:
            log.warning("person check failed: %s", e)
        finally:
            cls.busy.release()
        log.info("person check (Sonnet) %s: %s - %s", path.name, verdict, reason)
        try:
            with open(cls.DIR / "verdicts.jsonl", "a") as f:
                f.write(json.dumps({"t": t, "photo": path.name, "cam": cam_name, "area": area,
                                    "verdict": verdict, "reason": reason}) + "\n")
        except Exception as e:
            log.warning("person check: could not save verdict: %s", e)
        if verdict in ("dog", "nothing"):
            what = "it was just Dog" if verdict == "dog" else "nothing there"
            notify(f"False alarm: {what}", f"The {clock(t)} person alert {place(area)}: {reason}",
                   priority=2, tags="dog" if verdict == "dog" else "white_check_mark")


class PersonMute:
    """'That's me' button on person alerts: no person alerts from any cam for the next 2 hours."""
    until = 0.0
    HOURS = 2

    @classmethod
    def action(cls):
        return (f"http, That's me, https://ntfy.sh/{CFG['ntfy_topic']}-feedback, "
                f"method=POST, body=person me, clear=true")

    @classmethod
    def pause(cls):
        cls.until = time.time() + cls.HOURS * 3600
        log.info("person alerts paused for %dh ('That's me')", cls.HOURS)
        notify("Got it, that's you", f"No person alerts until {time.strftime('%I:%M %p', time.localtime(cls.until))}",
               priority=1, tags="ok_hand")


class Discord:
    """Outdoor in/out alerts (title + flex cam photo) to a Discord webhook, only during set hours, with an on/off toggle."""
    FILE = HERE / "discord.json"               # {"on": bool}
    WINDOWS = CFG.get("discord_hours", [[9, 12], [13, 17]])   # local-time hours it may post (off over lunch)

    @staticmethod
    def _h(h):
        return f"{h % 12 or 12}{'AM' if h < 12 or h == 24 else 'PM'}"

    @classmethod
    def hours_text(cls):
        return "any time, outdoor cam photos only"

    @classmethod
    def in_hours(cls):
        h = time.localtime().tm_hour
        return any(a <= h < b for a, b in cls.WINDOWS)

    @classmethod
    def on(cls):
        try:
            return bool(json.loads(cls.FILE.read_text()).get("on", True))
        except Exception:
            return True

    @classmethod
    def set(cls, on):
        cls.FILE.write_text(json.dumps({"on": on}))
        log.info("Discord posting turned %s", "ON" if on else "OFF")
        notify(f"Discord posting {'ON' if on else 'OFF'}",
               f"Outdoor in/out posts {cls.hours_text()}"
               if on else "No Discord posts until you turn it back on", priority=2, tags="speech_balloon",
               actions=cls.buttons())

    @classmethod
    def buttons(cls):
        topic = f"https://ntfy.sh/{CFG['ntfy_topic']}-feedback"
        return (f"http, Discord ON, {topic}, method=POST, body=discord on, clear=true; "
                f"http, Discord OFF, {topic}, method=POST, body=discord off, clear=true")

    _outdoor_ref = None

    @classmethod
    def on_outdoor_view(cls, frame):
        """True if this flex frame lines up with views/outdoor.jpg (within ~a tenth of the frame)."""
        import ptzctl
        try:
            if cls._outdoor_ref is None:
                cls._outdoor_ref = ptzctl.features(cv2.imread(str(HERE / "views" / "outdoor.jpg")))
            off = ptzctl.offset(ptzctl.features(frame), cls._outdoor_ref)
        except Exception as e:
            log.warning("outdoor view check failed: %s", e)
            return False
        ok = off is not None and abs(off[0]) < 60 and abs(off[1]) < 40
        log.info("lunch post check: offset %s -> %s", None if off is None else tuple(round(v) for v in off),
                 "on outdoor view" if ok else "not on view, skipped")
        return ok

    # Outside temperature for the post. City-level on purpose: the NWS
    # station at the OSU airport, the same one the Lights dashboard uses, so it says
    # "Your City" and nothing closer. Cached 10 min; any failure just leaves it out.
    _wx = (0.0, None)

    @classmethod
    def weather(cls):
        if time.time() - cls._wx[0] < 600:
            return cls._wx[1]
        text = None
        try:
            p = requests.get("https://api.weather.gov/stations/KJFK/observations/latest",
                             headers={"User-Agent": "dogcam-dog (home use)"}, timeout=8).json()["properties"]
            c = p["temperature"]["value"]
            age = time.time() - time.mktime(time.strptime(p["timestamp"][:19], "%Y-%m-%dT%H:%M:%S")) + time.timezone
            if c is not None and age < 3 * 3600:
                f = round(c * 9 / 5 + 32)
                feel = p.get("windChill", {}).get("value") or p.get("heatIndex", {}).get("value")
                feel = round(feel * 9 / 5 + 32) if feel is not None else None
                # Just the two temps: no conditions text. "Feels" only
                # when it differs by more than 2 degrees; otherwise just the temp.
                text = f"{f}\u00b0F" + (f" (feels {feel}\u00b0F)" if feel is not None and abs(feel - f) > 2 else "")
        except Exception as e:
            log.warning("weather lookup failed: %s", e)
        cls._wx = (time.time(), text)
        return text

    # GIFs: for "went out" posts, a fresh clip straight from the outdoor cam
    # (the in-memory frames are ~1 a second, too choppy). Every sampled frame gets the same
    # strict person check as the still, and she has to be in most of it; otherwise the still.
    # Quality: the cam
    # sends 2304x1296 at 15 fps; keep all 15 fps, 960 px wide, a full 256-colour palette from
    # the whole clip and smooth (sierra) dithering. Tested: looks like the source, ~5.5 MB for
    # 4 s. If a busy clip goes over 7.5 MB it is redone without dithering (~1.7 MB, a little
    # flatter); over Discord's limit even then, the still photo is used instead.
    GIF_SECONDS, GIF_FPS, GIF_WIDTH = 4, 15, 960

    @classmethod
    def clip_gif(cls, times=None, live=True, spare=()):
        """GIF for a post, which must always have one. Cut from the outdoor buffer at each of `times` until one shows her in most
        frames; then `spare` moments, then 4 s live. A clip with no person but little or none of
        her is kept as the fallback rather than posting no GIF. Never a person."""
        cls._fallback, cls._fallback_seen = None, -1
        data = cls._clip_gif(times, live, spare)
        if data:
            return data
        if cls._fallback:
            log.info("Discord GIF: none with her in most frames, using a person-free clip anyway")
        return cls._fallback

    _fallback = None

    @classmethod
    def _clip_gif(cls, times, live, spare):
        start = time.time()
        times = list(times or ())
        for t in times + list(spare or ()):
            if time.time() - start > 150 and (cls._fallback or t not in times):
                log.info("GIF: out of time looking for a better clip")
                break
            try:
                args = OutdoorBuffer.cut(t, length=cls.GIF_SECONDS)
            except Exception as e:
                log.warning("GIF: buffer cut failed (%s)", e)
                args = None
            if not args:
                log.info("GIF: %s is not in the outdoor buffer", time.strftime("%H:%M:%S", time.localtime(t)))
                continue
            data = cls._gif_from(args, "buffer " + time.strftime("%H:%M:%S", time.localtime(t)))
            if data:
                return data
        if not live:
            return None
        url = next(c["url"] for c in CFG["cameras"] if c.get("area") == "outdoor")
        src = HERE / "dog_post.mp4"
        try:
            subprocess.run([CFG["ffmpeg"], "-hide_banner", "-loglevel", "error", "-rtsp_transport", "tcp",
                            "-timeout", "10000000", "-t", str(cls.GIF_SECONDS), "-i", url,
                            "-an", "-c", "copy", "-y", str(src)], timeout=40, check=True)
            return cls._gif_from(["-i", str(src)], "live")
        except Exception as e:
            log.warning("Discord GIF failed (%s), using the photo", e)
            return None
        finally:
            src.unlink(missing_ok=True)

    @classmethod
    def _encode(cls, inp, out, trim=None):
        """Encode a GIF; lighter settings if it is too big for Discord. Returns bytes or None."""
        cut = f"trim=start_frame={trim[0]}:end_frame={trim[1]},setpts=PTS-STARTPTS," if trim else ""
        for dither, width in (("sierra2_4a", cls.GIF_WIDTH), ("none", cls.GIF_WIDTH), ("none", 720)):
            vf = (f"fps={cls.GIF_FPS},{cut}scale={width}:-2:flags=lanczos,split[a][b];"
                  "[a]palettegen=max_colors=256:stats_mode=full[p];"
                  f"[b][p]paletteuse=dither={dither}")
            subprocess.run([CFG["ffmpeg"], "-hide_banner", "-loglevel", "error", *inp,
                            "-vf", vf, "-loop", "0", "-y", str(out)], timeout=120, check=True)
            data = out.read_bytes()
            if len(data) <= 7_500_000:
                return data
            log.info("Discord GIF: %d KB (%s, %d px), trying lighter", len(data) // 1024, dither, width)
        return data if len(data) <= 9_500_000 else None

    @classmethod
    def _gif_from(cls, inp, label):
        """Every 3rd frame of the GIF gets the strict person check (5 a second). Frames near a
        hit are cut out and the longest clean stretch (at least 1.5 s) is kept, since the hit is
        usually her fluffy tail at the lens. She has to be in most of it to return the clip;
        a clean clip with less of her is kept in cls._fallback."""
        out = HERE / "dog_post.gif"
        try:
            data = cls._encode(inp, out)
            if not data:
                log.info("Discord GIF (%s): too big even at 720 px", label)
                return None
            for attempt in (1, 2):
                cap = cv2.VideoCapture(str(out))
                frames_ = []
                while True:
                    ok, f = cap.read()
                    if not ok:
                        break
                    frames_.append(f)
                cap.release()
                if len(frames_) < cls.GIF_FPS:
                    return None
                # every 3rd frame (5 a second; CPU-only YOLO here), the frames between take the
                # nearer checked frame's result, and a hit gets a wide margin below
                person, her = [], []
                for k, f in enumerate(frames_):
                    if k % 3 and k != len(frames_) - 1:
                        person.append(person[-1]); her.append(her[-1])
                        continue
                    with yolo_lock:
                        r = yolo(f, classes=[PERSON, CAT, DOG, SHEEP], conf=0.15, verbose=False)[0]
                    cc = list(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()))
                    person.append(any(int(c) == PERSON for c, _ in cc))
                    her.append(any(int(c) != PERSON and v >= 0.25 for c, v in cc))
                if not any(person):
                    break
                if attempt == 2:                     # still a hit after trimming: refuse
                    log.info("Discord GIF (%s): possible person in the clip", label)
                    return None
                bad = set()
                for i, p_ in enumerate(person):      # 3 frames of margin either side of a hit
                    if p_:
                        bad.update(range(i - 6, i + 7))
                best, run = (0, 0), None
                for i in range(len(frames_) + 1):
                    if i < len(frames_) and i not in bad:
                        run = i if run is None else run
                    elif run is not None:
                        if i - run > best[1] - best[0]:
                            best = (run, i)
                        run = None
                if best[1] - best[0] < int(cls.GIF_FPS * 1.5):
                    log.info("Discord GIF (%s): possible person in the clip, no clean 1.5 s", label)
                    return None
                log.info("Discord GIF (%s): person-like frames, keeping clean frames %d-%d of %d",
                         label, best[0], best[1], len(frames_))
                data = cls._encode(inp, out, trim=best)
                if not data:
                    return None
            seen = sum(her)
            if seen < len(her) // 2:
                log.info("Discord GIF (%s): she is in only %d of %d frames", label, seen, len(her))
                if cls._fallback is None or seen > getattr(cls, "_fallback_seen", -1):
                    cls._fallback, cls._fallback_seen = data, seen
                return None
            log.info("Discord GIF (%s): %d KB, she is in %d of %d frames", label, len(data) // 1024, seen, len(her))
            return data
        except Exception as e:
            log.warning("Discord GIF (%s) failed: %s", label, e)
            return None
        finally:
            out.unlink(missing_ok=True)

    @classmethod
    def post(cls, title, msg, frame, gif=False, clip=None):
        hook = CFG.get("discord_webhook")
        if not hook or not cls.on():
            return
        wx = cls.weather() or ""               # right after the status line
        if wx:
            wx = f" \u00b7 {wx}"
        # Outdoor cam photos only, any time of day; never an indoor shot.
        if CFG.get("flex_fixed_view") != "outdoor":
            log.info("Discord: skipped, flex cam is not pinned to the outdoor")
            return
        if gif and not clip:
            # Every post has a GIF.
            log.info("Discord: skipped, no person-free GIF could be made")
            return
        jpg = None
        if frame is None:
            # no new person-free shot this trip: words only, never a repeat of the last photo
            log.info("Discord: no new photo, posting the GIF only")
        else:
            # Dog only, never a person. The photo was already picked from
            # shots with no person anywhere in the frame; check the final picture once more,
            # stricter, and drop the post if anything person-like shows up.
            try:
                with yolo_lock:
                    r = yolo(frame, classes=[PERSON], conf=0.15, verbose=False)[0]
                found = r.boxes.conf.tolist()
            except Exception as e:
                log.warning("Discord: person check failed (%s) - not posting", e)
                return
            if found:
                log.info("Discord: skipped, possible person in the photo (conf %.2f)", max(found))
                return
            jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

        def send():
            try:
                gif_ = clip if (gif and clip) else (cls.clip_gif() if gif and jpg and clip is None else None)
                files = ({"file": ("dog.gif", gif_, "image/gif")} if gif_
                         else {"file": ("dog.jpg", jpg, "image/jpeg")} if jpg else None)
                r = requests.post(hook, data={"content": f"**{title}**{wx}\n{msg}"},
                                  files=files, timeout=60)
                log.info("Discord post: HTTP %s", r.status_code)
            except Exception as e:
                log.warning("Discord post failed: %s", e)
        threading.Thread(target=send, daemon=True).start()


def frames(url, fps):
    cmd = [CFG["ffmpeg"], "-hide_banner", "-loglevel", "error", "-rtsp_transport", "tcp",
           "-timeout", "10000000", "-hwaccel", "auto",
           "-i", url, "-vf", f"fps={fps},scale={W}:{H}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    size = W * H * 3
    last = [time.time()]

    def watchdog():                            # a camera can go quiet without closing the stream
        while p.poll() is None:
            if time.time() - last[0] > 30:
                log.warning("stream stalled for 30s - restarting it")
                p.kill()
            time.sleep(5)
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                return
            last[0] = time.time()
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    finally:
        p.kill()


def edges(frame):
    g = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(cv2.Canny(g, 60, 150), (9, 9), 0).astype(np.float32)


def iou_n(a, b):
    """IoU of two normalised xyxy boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def photo_quick(frame, box, conf):
    """Cheap per-frame score: big, sharp, confident, not cut off by the frame edge."""
    x1, y1, x2, y2 = box
    size = min((x2 - x1) * (y2 - y1) / 0.08, 1.0)
    cut = 0.6 if min(x1, y1) < 0.01 or max(x2, y2) > 0.99 else 1.0
    px = [int(v) for v in np.array(box) * [W, H, W, H]]
    crop = frame[px[1]:px[3], px[0]:px[2]]
    if crop.size == 0:
        return 0.0
    g = cv2.cvtColor(cv2.resize(crop, (160, 160)), cv2.COLOR_BGR2GRAY)
    sharp = min(cv2.Laplacian(g, cv2.CV_64F).var() / 250, 1.0)
    return (0.25 * conf + 0.3 * size + 0.45 * sharp) * cut


def frame_photo(frame, box):
    """Zoom in a little when she is small: a 16:9 crop around her, never smaller than half the frame."""
    x1, y1, x2, y2 = (np.array(box) * [W, H, W, H]).tolist()
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = min(max((x2 - x1) * 2.6, (y2 - y1) * 2.6 * 16 / 9, W / 2), W)
    h = w * 9 / 16
    left = int(min(max(cx - w / 2, 0), W - w))
    top = int(min(max(cy - h / 2, 0), H - h))
    out = frame[top:top + int(h), left:left + int(w)]
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_CUBIC) if out.shape[1] < W else out


def dog_crop(frame, box):
    """Just her, with a small margin."""
    x1, y1, x2, y2 = (np.array(box) * [W, H, W, H]).tolist()
    pw, ph = (x2 - x1) * 0.15, (y2 - y1) * 0.15
    return frame[int(max(0, y1 - ph)):int(min(H, y2 + ph)), int(max(0, x1 - pw)):int(min(W, x2 + pw))]


_looks = {}                                    # (cam, shot time) -> face score; shots don't change
_hashes = {}                                   # shot time -> dhash of photos already sent
DUP_BITS = 30                                  # dhash bits (of 256) that count as the same picture
RECENT_POSTS = deque(maxlen=6)                 # (kind, dhash) of the last Discord photos, for variety


def dhash(frame):
    g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (17, 16))
    return g[:, 1:] > g[:, :-1]


def best_photo(cams, t0, t1=None, no_people=False, used=None, min_face=0.0, variety=False):
    """Best shot of Dog from these cams between t0 and t1: her face (or her lying down with
    her head in view) matters most, then big and sharp. Clean frame (no boxes). None if none,
    or if min_face is set and no shot shows her face that well.
    no_people: only shots where YOLO saw no person at all in the whole frame (for Discord).
    used: times of shots already sent for this trip. Those exact shots are never sent again
    (so "came back inside" never repeats the "went out" photo); shots a minute or more away
    from them are preferred, but on a short trip a different shot from the same minute is
    still better than no photo. The pick is added to used."""
    t1 = t1 or time.time()
    shots = []
    for cam in cams:
        with cam.lock:
            shots += [(e[1], e[2], e[3], e[4], cam.name) for e in cam.album
                      if t0 <= e[2] <= t1 and not (no_people and e[5])
                      and not any(abs(e[2] - u) < 2 for u in (used or ()))]
    far = [s for s in shots if not any(abs(s[1] - u) < 60 for u in (used or ()))]
    shots = far or shots
    if not shots:
        return None
    n = len(shots)
    shots = sorted(shots, key=lambda e: e[0], reverse=True)[:20]   # face shots are often not the sharpest
    best, best_s, info, best_t = None, -1.0, None, None
    seen = [_hashes[u] for u in (used or ()) if u in _hashes]
    for q, t, jpg, box, name in shots:
        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        hsh = dhash(frame)
        if any(int((hsh != h).sum()) <= DUP_BITS for h in seen):
            continue                           # same pose as a photo already sent this trip
        look = _looks.get((name, t))
        if look is None:
            try:
                look = _looks[(name, t)] = MessWatch.photo_score(frame_photo(frame, box))
            except Exception as e:
                log.warning("photo score failed: %s", e)
                look = (0.0, "")
        face, kind = look
        score = 0.3 * q + 0.7 * face
        if variety and RECENT_POSTS and kind == RECENT_POSTS[-1][0]:
            score *= 0.75                      # same kind as the last post: a different kind wins if close
        if variety and any(int((hsh != h).sum()) <= DUP_BITS for _, h in RECENT_POSTS):
            score *= 0.4                       # same picture as one of the last few posts (she naps in
                                               # the same spot): only if nothing else is decent
        if score > best_s:
            best, best_s, best_t, best_h = (frame, box), score, t, hsh
            info = (name, time.strftime("%H:%M:%S", time.localtime(t)), q, face, kind)
    if len(_looks) > 2000:
        _looks.clear()
    if best is None:
        log.info("photo: only near-copies of photos already sent (%d shots)", n)
        return None
    if info[3] < min_face:
        log.info("photo: no face shot yet (best %.2f of %d)", info[3], n)
        return None
    log.info("photo: picked %s %s of %d (quick %.2f, face %.2f, %s)", info[0], info[1], n, info[2], info[3], info[4])
    if variety:
        RECENT_POSTS.append((info[4], best_h))
    if used is not None:
        used.append(best_t)
        _hashes[best_t] = best_h
        if len(_hashes) > 500:
            _hashes.clear()
    return frame_photo(*best)


class DogCheck:
    """Second opinion on a outdoor sighting. YOLO alone kept calling railing, shadows and the
    dark 'dog' (the photos it picked scored ~0% dog), which made in/out flap. CLIP looks at the
    crop and has to agree it is a white fluffy dog. Every verdict is saved for auditing."""
    DOG = ["a fluffy white dog", "a small white dog standing", "a white dog lying down",
           "a white dog seen at night in infrared", "a dog's head"]
    NOT = ["a white outdoor railing", "railing bars and sky", "trees and houses in the distance",
           "an empty outdoor floor", "a shadow on the ground", "a dark night photo with nothing in it",
           "a person", "a chair", "a plant pot", "a reflection of light", "the sun glare in the sky"]
    MIN = CFG.get("dog_check_p", 0.5)
    DIR = HERE / "sightings"
    text = None
    save_t = 0.0

    @classmethod
    def score(cls, frame, box):
        from PIL import Image
        x1, y1, x2, y2 = (np.array(box) * [W, H, W, H]).tolist()
        pw, ph = (x2 - x1) * 0.3, (y2 - y1) * 0.3
        crop = frame[int(max(0, y1 - ph)):int(min(H, y2 + ph)), int(max(0, x1 - pw)):int(min(W, x2 + pw))]
        if crop.size == 0:
            return 0.0
        MessWatch.warm()
        with MessWatch.clip_lock:
            model, pre, _, torch = MessWatch.clip
            if cls.text is None:
                import open_clip
                tok = open_clip.get_tokenizer("ViT-B-32")
                with torch.no_grad():
                    t = model.encode_text(tok(cls.DOG + cls.NOT).to(next(model.parameters()).device))
                cls.text = t / t.norm(dim=-1, keepdim=True)
            img = pre(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(next(model.parameters()).device)
            with torch.no_grad():
                f = model.encode_image(img)
                f /= f.norm(dim=-1, keepdim=True)
                probs = (100 * f @ cls.text.T).softmax(-1)[0].tolist()
        return sum(probs[:len(cls.DOG)])

    @classmethod
    def save(cls, frame, box, conf, p, ok, now):
        if now - cls.save_t < 10:
            return
        cls.save_t = now
        try:
            d = cls.DIR / time.strftime("%Y-%m-%d", time.localtime(now))
            d.mkdir(parents=True, exist_ok=True)
            x1, y1, x2, y2 = (int(v) for v in np.array(box) * [W, H, W, H])
            pic = cv2.rectangle(cv2.resize(frame, (W, H)).copy(), (x1, y1), (x2, y2),
                                (0, 200, 0) if ok else (0, 0, 255), 3)
            name = time.strftime("%H%M%S", time.localtime(now)) + f"_{'dog' if ok else 'reject'}_y{conf:.2f}_c{p:.2f}.jpg"
            cv2.imwrite(str(d / name), cv2.resize(pic, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 80])
            for old in cls.DIR.iterdir():          # keep 3 days
                if old.is_dir() and old.name < time.strftime("%Y-%m-%d", time.localtime(now - 3 * 86400)):
                    import shutil
                    shutil.rmtree(old, ignore_errors=True)
        except Exception as e:
            log.warning("sighting save failed: %s", e)


class Cam:
    """One RTSP stream: runs YOLO on every sampled frame and keeps what the tracker needs."""

    def __init__(self, c):
        self.name, self.url, self.fps = c["name"], c["url"], c.get("fps", 2)
        self.area = c.get("area", self.name)
        self.flap = c.get("flap")              # inside-door view: flap box + where the room side starts
        self.lock = threading.Lock()
        self.frame = None
        self.hits = deque(maxlen=4)
        self.seen_t = 0.0                      # last confirmed sighting (2 of last 4 frames)
        self.raw_t = 0.0                       # last single-frame sighting
        self.unseen_watch = 0.0                # seconds of live video since the last sighting (stream gaps don't count)
        self.person_t = 0.0
        self.person_hits = deque(maxlen=6)
        self.person_dogs = deque(maxlen=6)     # same 6 frames: CLIP dog score of the "person", None if none
        self.pscores = {}                      # this frame: box -> CLIP dog score
        self.person_alert_t = 0.0
        self.person_snap, self.person_snap_t, self.person_snap_p = None, 0.0, 0.0
        self.box = None                        # last confirmed box, normalised xyxy
        self.track = deque()                   # (t, cx, cy) confirmed sightings, for naps
        self.boxes = deque()                   # (t, box) raw sightings, for "was she on this spot"
        self.door_log = deque()                # (t, flap_motion, dog_room_side, dog_any, white)
        self.snap = None                       # last frame with her in it (annotated)
        self._prev_flap = None
        self.frame_t = 0.0
        self.spot = None                       # mapped spot the PTZ is parked at (ceiling cam)
        self.moving = False
        self.moved_t = 0.0
        self.clip_buf = None                   # deque of (t, frame): recent frames, for the door-trip photo
        self.album = deque()                   # [20 s slot, quick score, t, jpg, box, person]: best shot of her per 20 s, 3 h
        self.album_t = 0.0
        self.verdict = None                    # (t, box, ok): last CLIP check, reused for the same spot
        self.pverdict, self.pverdict_log = None, 0.0  # (t, box, dog score): last CLIP check of a "person"
        self.st = dict.fromkeys(["in", "done", "ms", "skipped", "guess", "ok", "rej"], 0)
        self.st_t = time.time()                # per-minute scan stats go to the log

    def frame_near(self, t):
        with self.lock:
            buf = list(self.clip_buf or [])
        return min(buf, key=lambda b: abs(b[0] - t))[1] if buf else self.frame

    def fresh_frame(self):
        t0 = time.time()
        while self.frame_t <= t0:
            if time.time() - t0 > 20:          # stream died mid-sweep: don't hang the patrol forever
                raise RuntimeError(f"{self.name}: no fresh frame for 20s")
            time.sleep(0.1)
        return self.frame

    def parked(self):
        return not self.moving and time.time() - self.moved_t > 4

    def run(self):
        """A reader thread keeps only the newest frame; the scanner always takes the latest.
        Scanning used to read the pipe directly, so when YOLO + CLIP fell behind, frames queued
        up, it scanned stale video and the camera's stream stalled and dropped."""
        while True:
            log.info("%s connecting", self.name)
            latest, done, ev = [None], [False], threading.Event()

            def reader():
                try:
                    for f in frames(self.url, self.fps):
                        self.st["in"] += 1
                        if latest[0] is not None:
                            self.st["skipped"] += 1
                        latest[0] = f
                        ev.set()
                finally:
                    done[0] = True
                    ev.set()
            threading.Thread(target=reader, name=self.name + " reader", daemon=True).start()
            while True:
                ev.wait(5)
                ev.clear()
                frame, latest[0] = latest[0], None
                if frame is None:
                    if done[0]:
                        break
                    continue
                t0 = time.time()
                try:
                    self.process(frame)
                except Exception:
                    log.exception("process")
                self.st["done"] += 1
                self.st["ms"] += (time.time() - t0) * 1000
                self._stats()
            log.info("%s stream dropped, retrying in 10s", self.name)
            time.sleep(10)

    def _stats(self):
        now = time.time()
        if now - self.st_t < 60:
            return
        st, self.st_t = self.st, now
        if st["done"]:
            log.info("%s scan: %d frames in, %d scanned (%.1f/s, %.0f ms each), %d skipped as stale; "
                     "animal guesses %d, verified Dog %d, rejected %d; unseen %s",
                     self.name, st["in"], st["done"], st["done"] / 60, st["ms"] / st["done"], st["skipped"],
                     st["guess"], st["ok"], st["rej"], dur(self.unseen_watch))
        self.st = dict.fromkeys(st, 0)

    def process(self, frame):
        now = time.time()
        gap = now - self.frame_t
        if 0 < gap < 3:                        # a dropped / unplugged stream is not "she's gone"
            self.unseen_watch += gap
        if self.clip_buf is not None:
            with self.lock:
                self.clip_buf.append((now, cv2.resize(frame, (960, 540))))
                while now - self.clip_buf[0][0] > 20:
                    self.clip_buf.popleft()
        with yolo_lock:
            r = yolo(frame, classes=[PERSON, CAT, DOG, SHEEP], conf=0.3, verbose=False)[0]
        cls, conf, xyxy = r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist()
        # Dog is a white fluffy dog; from above YOLO sometimes calls her cat or sheep
        dogs = [(p, b) for c, p, b in zip(cls, conf, xyxy)
                if (c == DOG and p >= CONF) or (c in (CAT, SHEEP) and p >= 0.6)]
        best = max(dogs, default=None)
        if "outdoor" in str(self.area).lower():
            loose = [(p, b) for c, p, b in zip(cls, conf, xyxy) if c in (DOG, CAT, SHEEP) and p >= 0.25]
            best = max(loose, default=None)
            if best:
                self.st["guess"] += 1
                best = self._verified(now, frame, best)
                self.st["ok" if best else "rej"] += 1
        dog_people = self._dog_people(now, frame, cls, conf, xyxy)
        if dog_people and best is None and "outdoor" in str(self.area).lower():
            best = max(dog_people)
            self.st["ok"] += 1
        with self.lock:
            self.hits.append(best is not None)
            self.frame, self.frame_t = frame, now
            if not self.parked():
                self.hits[-1] = False          # blurred / shifting view: don't count sightings
                return
            people = [(p, b) for c, p, b in zip(cls, conf, xyxy)
                      if c == PERSON and p >= 0.5 and (p, b) not in dog_people]
            if people:
                self.person_t = now
            strong = max((p for p, _ in people if p >= 0.6), default=0)
            self.person_hits.append(strong > 0)
            top = max((x for x in people if x[0] >= 0.6), key=lambda x: x[0], default=None)
            self.person_dogs.append(self.pscores.get(tuple(float(v) for v in top[1]), 0.0) if top else None)
            if strong and (now - self.person_snap_t > 15 or strong >= self.person_snap_p):
                # keep the clearest frame of them, so the alert photo actually shows the person
                pic = frame.copy()
                for _, b in people:
                    x1, y1, x2, y2 = (int(v) for v in np.array(b) * [W, H, W, H])
                    cv2.rectangle(pic, (x1, y1), (x2, y2), (0, 0, 255), 3)
                self.person_snap, self.person_snap_t, self.person_snap_p = pic, now, strong
            if (sum(self.person_hits) >= 3 and now - self.person_alert_t > 600
                    and self._person_dog_median() >= PERSON_IS_DOG_MEDIAN):
                self._save_tail(now)
                self.person_hits.clear()
                self.person_dogs.clear()
                self.person_snap_p = 0.0
            if sum(self.person_hits) >= 3 and now - self.person_alert_t > 600:
                self.person_alert_t = now
                self.person_dogs.clear()
                self.person_hits.clear()
                if now < PersonMute.until:
                    log.info("person seen on %s - not sent, 'That's me' pause active", self.name)
                else:
                    log.info("person seen on %s (best conf %.2f)", self.name, self.person_snap_p)
                    notify("Person on camera", f"{self.name}: someone is in view ({self.area})",
                           self.person_snap, priority=4, tags="bust_in_silhouette", actions=PersonMute.action())
                    if PersonCheck.wanted(self.area) and self.person_snap is not None:
                        PersonCheck.start(self.name, self.area, self.person_snap, now)
                self.person_snap_p = 0.0
            if best:
                self.raw_t = now
                self.unseen_watch = 0.0
                if now - self.album_t >= 0.5:
                    self.album_t = now
                    # any person guess at all, even weak: such shots are never used for Discord
                    anyone = any(c == PERSON and p >= 0.25 for c, p in zip(cls, conf))
                    self._album_add(now, frame, best, anyone)
                self.boxes.append((now, best[1], self.spot))
                x1, y1, x2, y2 = (int(v) for v in np.array(best[1]) * [W, H, W, H])
                self.snap = cv2.rectangle(frame.copy(), (x1, y1), (x2, y2), (0, 200, 255), 3)
                if sum(self.hits) >= 2:
                    self.seen_t, self.box = now, best[1]
                    self.track.append((now, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H))
            while self.track and now - self.track[0][0] > NAP_S + 120:
                self.track.popleft()
            while self.boxes and now - self.boxes[0][0] > 900:
                self.boxes.popleft()
            if self.flap:
                self._door_frame(now, frame, best)

    def _door_frame(self, now, frame, best):
        x1, y1, x2, y2 = self.flap["box"]
        roi = frame[int(y1 * H):int(y2 * H), int(x1 * W):int(x2 * W)]
        g = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (9, 9), 0)
        motion = 0.0 if self._prev_flap is None else float(cv2.absdiff(g, self._prev_flap).mean())
        self._prev_flap = g
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white = float(((hsv[..., 2] > 160) & (hsv[..., 1] < 60)).mean())   # her fur in the dark flap
        room = bool(best and (best[1][0] + best[1][2]) / 2 > self.flap["room_x"])
        self.door_log.append((now, motion, room, best is not None, white))
        while self.door_log and now - self.door_log[0][0] > 60:
            self.door_log.popleft()

    def _person_dog_median(self):
        scores = [d for d in self.person_dogs if d is not None]
        return float(np.median(scores)) if scores else 0.0

    def _save_tail(self, now):
        """Keep the photo of every alert this skips, so the rule can be audited."""
        med = self._person_dog_median()
        log.info("%s: person alert skipped, looks like Dog (median CLIP %.0f%% dog, %d frames)",
                 self.name, med * 100, sum(d is not None for d in self.person_dogs))
        try:
            d = HERE / "person_skipped"
            d.mkdir(exist_ok=True)
            cv2.imwrite(str(d / time.strftime(f"%Y%m%d-%H%M%S-{int(med * 100)}.jpg", time.localtime(now))),
                        self.person_snap)
        except Exception as e:
            log.warning("could not save skipped person photo: %s", e)

    def _dog_people(self, now, frame, cls, conf, xyxy):
        """YOLO 'person' boxes (>= 0.5) that CLIP is sure (>= 0.8) are really Dog."""
        out = []
        self.pscores = {}
        for c, p, b in zip(cls, conf, xyxy):
            if c != PERSON or p < 0.5:
                continue
            v = self.pverdict
            if v and now - v[0] < 6 and iou_n(v[1], b) > 0.5:
                dog = v[2]
            else:
                try:
                    dog = DogCheck.score(frame, b)
                except Exception as e:
                    log.warning("person dog check failed: %s", e)
                    continue                  # can't tell: treat it as a person
                self.pverdict = (now, b, dog)
                self.pscores[tuple(float(v) for v in b)] = dog
                if dog >= 0.8 and now - self.pverdict_log > 60:
                    self.pverdict_log = now
                    log.info("%s: YOLO person %.2f is Dog up close (CLIP %.0f%% dog) - no person alert",
                             self.name, p, dog * 100)
            self.pscores[tuple(float(v) for v in b)] = dog
            if dog >= 0.8:
                out.append((p, b))
        return out

    def _verified(self, now, frame, best):
        """Outdoor only: keep YOLO's sighting only if CLIP agrees it is her."""
        v = self.verdict
        if v and now - v[0] < 6 and iou_n(v[1], best[1]) > 0.5:
            return best if v[2] else None
        try:
            p = DogCheck.score(frame, best[1])
        except Exception as e:
            log.warning("dog check failed: %s", e)
            return best
        ok = p >= DogCheck.MIN
        self.verdict = (now, best[1], ok)
        DogCheck.save(frame, best[1], best[0], p, ok, now)
        if not ok:
            log.info("%s: YOLO dog %.2f at %s rejected - CLIP says %.0f%% dog", self.name, best[0],
                     [round(v, 2) for v in best[1]], p * 100)
        return best if ok else None

    def _album_add(self, now, frame, best, person=False):
        q = photo_quick(frame, best[1], best[0])
        key = int(now // 20)  # best shot per 20 s, so short trips still have a few to choose from
        if self.album and self.album[-1][0] == key:
            last = self.album[-1]
            # keep the minute's best shot, but a person-free one beats any shot with a person
            if (person, -q) >= (last[5], -last[1]):
                return
            self.album.pop()
        jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        self.album.append([key, q, now, jpg, best[1], person])
        while self.album and now - self.album[0][2] > 3 * 3600:
            self.album.popleft()

    def seen_recently(self, s):
        return time.time() - self.seen_t < s


class Tracker:
    """Turns sightings into a few human-level events."""

    def __init__(self, room, flex):
        self.room, self.flex = room, flex
        self.cams = [room, flex]
        self.views = {p.stem: edges(cv2.imread(str(p))) for p in (HERE / "views").glob("*.jpg")}
        import ptzctl
        self.view_feats = {p.stem: ptzctl.features(cv2.imread(str(p))) for p in (HERE / "views").glob("*.jpg")}
        self.flex_ptz, self.reaim_t = None, 0.0
        self.mode = None                       # flex placement: door_inside / outdoor / ...
        self.outside, self.out_t = False, 0.0
        self.sent = {"phone": [], "discord": []}  # shot times already sent this outdoor trip
        try:
            st = json.loads(STATE.read_text())
            if time.time() - st["out_t"] < 6 * 3600:
                self.outside, self.out_t = st["outside"], st["out_t"]
                self.sent = st.get("sent", self.sent)
                log.info("restored: outside=%s since %s", self.outside, time.strftime("%H:%M", time.localtime(self.out_t)))
        except Exception:
            pass
        self.pending_out = None                # time she seemed to go out, awaiting confirmation
        self.diag_t = 0.0
        self.door_done_t = 0.0
        self.last_door_t = 0.0
        self.nap = None                        # {"cam", "start", "pos"}
        self.wake = None                       # {"cam", "t", "dur"} awaiting where she went
        self.last_wake_t = 0.0
        self.view_check_t = 0.0
        self.view_cand, self.view_n = None, 0

    def run(self):
        while True:
            time.sleep(1)
            try:
                self.step()
            except Exception:
                log.exception("tracker")

    def step(self):
        now = time.time()
        if now - self.view_check_t > 30:
            self.view_check_t = now
            self.check_view()
        if self.mode == "door_inside":
            self.door_events(now)
        elif self.mode == "outdoor":
            self.outdoor_cam(now)
        self.confirm_out(now)
        self.back_in_without_door(now)
        self.naps(now)
        self.resolve_wake(now)

    # --- where is the flex cam pointed -------------------------------------------------
    def check_view(self):
        fixed = CFG.get("flex_fixed_view")   # user pinned the placement: never auto-switch or alert
        if fixed:
            if self.mode != fixed:
                log.info("flex view fixed -> %s (config flex_fixed_view)", fixed)
                self.flex.flap = CFG["views"].get(fixed, {}).get("flap")
                self.flex.area = CFG["views"].get(fixed, {}).get("area", "outdoor")
                self.mode = fixed
            self.hold_fixed(fixed)
            return
        with self.flex.lock:
            frame = self.flex.frame
        if frame is None:
            return
        cur = edges(frame)
        scores = {k: float(cv2.matchTemplate(cur, v, cv2.TM_CCOEFF_NORMED)[0, 0]) for k, v in self.views.items()}
        best = max(scores, key=scores.get, default=None)
        mode = best if best and scores[best] > 0.35 else "outdoor"
        # The cam gets switched off/on (privacy mode) and comes back aimed a bit differently:
        # find the reference view by features and shift the flap box to where the door is now.
        import ptzctl
        cur_f = ptzctl.features(frame)
        offs = {k: ptzctl.offset(cur_f, f) for k, f in self.view_feats.items()}
        offs = {k: o for k, o in offs.items() if o is not None}
        if offs:                               # any solid feature match = still that view, however re-aimed
            mode = min(offs, key=lambda k: abs(offs[k][0]))
            if abs(offs[mode][0]) < 280:
                self.adjust_flap(mode, offs[mode])
        elif best and scores[best] > 0.15:
            mode = self.mode or best           # weak/ambiguous evidence (lighting, glare, Dog close): keep current
        if self.mode and mode != self.mode:
            flap = any(r[0] > time.time() - 60 and r[1] > FLAP_MOTION for r in list(self.flex.door_log))
            dark = float(frame.mean()) < 25    # cam just switched on / IR / lens covered
            if self.flex.seen_recently(30) or flap or dark:
                self.view_cand = None          # she is blocking the lens / using the door, not a camera move
                return
            self.view_cand, self.view_n = mode, (self.view_n + 1 if self.view_cand == mode else 1)
            if self.view_n < 20:               # must look moved on 20 checks in a row (~10 min)
                return
        if mode != self.mode:
            log.info("flex view -> %s (scores %s)", mode, {k: round(v, 2) for k, v in scores.items()})
            self.flex.flap = self.flex.flap if mode in offs else CFG["views"].get(mode, {}).get("flap")
            self.flex.area = CFG["views"].get(mode, {}).get("area", "outdoor")
            if self.mode is not None:
                notify("Flex cam moved", f"Now treating it as: {self.flex.area}", priority=2, tags="camera")
            self.mode = mode

    def hold_fixed(self, mode):
        """Pinned view: if the cam has drifted off the saved photo, pan it back.
        Cautious on purpose (the old door re-aim chased noise): the drift must read the
        same on 3 checks in a row (~90 s), Dog must not be in view, and at most one
        correction per 30 min. No match at all = don't touch it."""
        ref = self.view_feats.get(mode)
        with self.flex.lock:
            frame = self.flex.frame
        if ref is None or frame is None or float(frame.mean()) < 25:
            return
        import ptzctl
        off = ptzctl.offset(ptzctl.features(frame), ref)
        hist = self.__dict__.setdefault("hold_hist", [])
        hist.append(None if off is None else off[0])
        del hist[:-3]
        if len(hist) < 3 or None in hist or max(hist) - min(hist) > 25:
            return
        dx = float(np.median(hist))
        now = time.time()
        if abs(dx) > 100 and now - self.reaim_t > 1800 and not self.flex.seen_recently(60):
            self.reaim_t = now
            hist.clear()
            log.info("flex cam reads %dpx off the %s view - not moving it", dx, mode)

    def adjust_flap(self, mode, off):
        base = CFG["views"].get(mode, {}).get("flap")
        if not base:
            return
        dx, dy = off[0] / 640, off[1] / 360         # view centre now sits this far from the reference's
        x1, y1, x2, y2 = base["box"]
        box = [min(max(v, 0.0), 1.0) for v in (x1 - dx, y1 - dy, x2 - dx, y2 - dy)]
        if box[2] - box[0] < 0.1 or box[3] - box[1] < 0.1:
            box = base["box"]
        self.flex.flap = {"box": box, "room_x": min(max(base["room_x"] - dx, 0.3), 0.95)}
        self.flex._prev_flap = None
        now = time.time()
        if False and abs(off[0]) > 120 and now - self.reaim_t > 120 and not self.flex.seen_recently(60):
            self.reaim_t = now
            self.reaim(mode, off[0])

    def reaim(self, mode, dx):
        """Nudge the flex cam back toward its reference view (dog door + living room) in small steps.
        Only ever moves toward that view; a nudge that makes things worse or loses the view is undone."""
        import ptzctl
        try:
            if self.flex_ptz is None:
                self.flex_ptz = ptzctl.Ptz(self.flex.url, self.flex.fresh_frame)
            ref = self.view_feats[mode]
            log.info("flex cam %dpx off the %s view - nudging back", dx, mode)
            for _ in range(4):
                d = -np.sign(dx)
                s = min(0.25, abs(dx) / 800)     # ~0.2 s turns this cam ~160 px; stay well short
                self.flex_ptz.move(d, 0, s)
                new = ptzctl.offset(ptzctl.features(self.flex.fresh_frame()), ref)
                if new is None or abs(new[0]) >= abs(dx):
                    self.flex_ptz.move(-d, 0, s)  # worse or lost: put it back and stop
                    log.info("flex nudge did not help (%s) - undone", None if new is None else int(new[0]))
                    return
                dx = new[0]
                if abs(dx) < 60:
                    break
            log.info("flex cam now %dpx off the door view", dx)
        except Exception as e:
            log.warning("flex re-aim failed: %s", e)

    # --- outdoor ---------------------------------------------------------------------
    def door_events(self, now):
        """Flex cam inside by the dog door: read direction from flap motion vs room-side sightings."""
        with self.flex.lock:
            log_ = [r for r in self.flex.door_log if r[0] > self.door_done_t]
        if not log_:
            return
        flap_t = [r[0] for r in log_ if r[1] > FLAP_MOTION]
        if not flap_t or now - flap_t[-1] < 8:  # wait until the flap has settled
            return
        base = float(np.median([r[4] for r in self.flex.door_log]))
        dog_at_flap = [r[0] for r in log_ if (r[3] or r[4] - base > 0.15) and abs(r[0] - np.mean(flap_t)) < 6]
        self.door_done_t = flap_t[-1]
        if not dog_at_flap:
            log.info("flap moved without Dog (max motion %.1f) - ignored", max(r[1] for r in log_))
            return
        room_t = [r[0] for r in log_ if r[2]]
        since = flap_t[0] - self.last_door_t
        if len(flap_t) < 5 or (not room_t and since < 45):
            log.info("flap swing (%d frames, %.0fs after last trip) - not a new trip", len(flap_t), since)
            return
        self.last_door_t = flap_t[-1]
        if room_t:
            direction = "out" if np.mean(room_t) < np.mean(flap_t) else "in"
        else:
            direction = "in" if self.outside else "out"
        log.info("door event: %s (flap %d frames, room-side %d)", direction, len(flap_t), len(room_t))
        self.went(direction, flap_t[0], self.flex.snap, self.flex.frame_near(float(np.median(flap_t))))

    def outdoor_cam(self, now):
        """Flex cam on the outdoor facing the door: seeing her there means she is out."""
        if not self.outside and self.pending_out is None and self.flex.seen_recently(5):
            self.went("out", self.flex.seen_t, self.flex.snap, self.flex.snap)
        if not self.outside:
            return
        last = max(self.flex.raw_t, self.out_t)
        # Came in = the inside cam saw her after her last outdoor sighting, or the outdoor cam
        # has watched IN_GONE_S of live video without a single glimpse of her. Lying still or
        # half out of frame used to read as "came inside" after 5 min and then "went out" again.
        with self.room.lock:
            inside = sum(1 for p in self.room.track if p[0] > last + 5)
        if inside >= 3:                            # a few confirmed frames, not one stray "dog"
            log.info("in: the living room cam saw her")
            self.went("in", last, None, self.flex.snap)
        elif self.flex.unseen_watch > IN_GONE_S:
            log.info("in: outdoor cam watched %s without seeing her", dur(self.flex.unseen_watch))
            self.went("in", last, None, self.flex.snap)
        elif now - self.diag_t > 300:
            self.diag_t = now
            log.info("outdoor: still out, last glimpse %s ago, %s of live video since",
                     dur(now - self.flex.raw_t) if self.flex.raw_t else "never (restart)",
                     dur(self.flex.unseen_watch))

    def save(self):
        try:
            STATE.write_text(json.dumps({"outside": self.outside, "out_t": self.out_t, "sent": self.sent}))
        except Exception as e:
            log.warning("state save failed: %s", e)

    def went(self, direction, t, snap, pic=None):
        """pic = flex cam photo of the trip, for Discord (None when only the room cam saw it)."""
        if direction == "out" and not self.outside:
            self.pending_out = (t, snap, pic)
        elif direction == "in" and self.outside:
            self.outside = False
            msg = (f"Out on the outdoor for {for_how_long(max(0, t - self.out_t))}, "
                   f"last seen outside at {clock(t)}")
            photo = best_photo([self.flex], self.out_t - 10, t + 5,
                               used=self.sent["phone"]) if self.mode == "outdoor" else None
            phone = photo if photo is not None else (self.room.snap if self.room.seen_recently(30) else None)
            if self.mode != "outdoor":
                notify(with_wx("Dog came back inside"), msg, phone, tags="dog,house")
            else:
                used_d = self.sent["discord"]
                post_pic = best_photo([self.flex], self.out_t - 10, t + 5, no_people=True,
                                      used=used_d, min_face=POST_MIN_FACE, variety=True)
                first = used_d[-1] if post_pic is not None and used_d else None
                win = (self.out_t - 10, t + 5)
                # GIF on "came back" posts too, from the last 10 min of buffer.
                def send_both():
                    clip = None
                    try:
                        clip = Discord.clip_gif(gif_times(self.flex, *win, first), live=True,
                                                spare=spare_times(*win))
                    except Exception as e:
                        log.warning("GIF for alerts failed: %s", e)
                    notify(with_wx("Dog came back inside"), msg, phone, tags="dog,house", gif=clip)
                    Discord.post("Dog came back inside", msg, post_pic, gif=True, clip=clip or b"")
                threading.Thread(target=send_both, daemon=True).start()
            self.sent = {"phone": [], "discord": []}
            self.save()
        elif direction == "in" and self.pending_out:
            log.info("quick peek outside - not reported")
            self.pending_out = None

    def confirm_out(self, now):
        if not self.pending_out or now - self.pending_out[0] < OUT_CONFIRM_S:
            return
        t, snap, pic = self.pending_out
        if self.room.seen_t > t + 3:
            self.pending_out = None
            log.info("out event cancelled - seen inside afterwards")
            return
        if self.mode == "outdoor" and self.flex.raw_t < t + 10:
            self.pending_out = None
            log.info("out event cancelled - only a brief visit")
            return
        sent = {"phone": [], "discord": []}
        photo = None
        if self.mode == "outdoor":
            # She usually walks out back-first; hold the alert a little for a shot of her face.
            late = now - t >= OUT_CONFIRM_S + OUT_PHOTO_WAIT_S
            if not late and now - getattr(self, "photo_try_t", 0) < 15:
                return
            self.photo_try_t = now
            photo = best_photo([self.flex], t - 10, now, used=sent["phone"], min_face=0 if late else GOOD_FACE)
            if photo is None and not late:
                return
        self.pending_out = None
        self.outside, self.out_t = True, t
        self.sent = sent
        self.save()
        if self.wake and t - self.wake["t"] < 300:
            title, msg = "Dog woke up and went out", f"Onto the outdoor after a {dur(self.wake['dur'])} nap"
            self.wake = None
        else:
            title, msg = "Dog went out on the outdoor", f"At {clock(t)}"
        phone = photo if photo is not None else snap
        if self.mode != "outdoor":
            notify(with_wx(title), msg, phone, tags="dog,sunny")
            self.save()
            return
        post_pic = best_photo([self.flex], t - 10, now, no_people=True,
                              used=self.sent["discord"], min_face=POST_MIN_FACE, variety=True)
        # The phone gets the same GIF and temperature as the Discord post.
        # One 4 s recording serves both, so the phone alert waits for it (~10-20 s); if the GIF
        # fails or is refused, the phone gets the photo as before.
        def send_both():
            clip = None
            try:
                first = self.sent["discord"][-1] if post_pic is not None and self.sent["discord"] else None
                clip = Discord.clip_gif(gif_times(self.flex, t - 10, time.time(), first), live=True,
                                        spare=spare_times(t - 10, time.time()))
            except Exception as e:
                log.warning("GIF for alerts failed: %s", e)
            notify(with_wx(title), msg, phone, tags="dog,sunny", gif=clip)
            Discord.post(title, msg, gif=True, frame=post_pic, clip=clip or b"")
        threading.Thread(target=send_both, daemon=True).start()
        self.save()

    def back_in_without_door(self, now):
        if self.outside and self.mode != "outdoor" and self.room.seen_t > self.out_t + OUT_CONFIRM_S + 5:
            self.went("in", self.room.seen_t, None)

    # --- naps ------------------------------------------------------------------------
    def naps(self, now):
        if self.nap is None:
            if now - self.last_wake_t < 600:
                return
            for cam in self.cams:
                if cam is self.flex and self.mode == "outdoor":
                    continue
                with cam.lock:
                    pts = [p for p in cam.track if now - p[0] <= NAP_S]
                if len(pts) < 0.4 * NAP_S * cam.fps or now - pts[0][0] < NAP_S - 60:
                    continue
                xy = np.array([p[1:] for p in pts])
                pos = np.median(xy, axis=0)
                if np.percentile(np.linalg.norm(xy - pos, axis=1), 90) > 0.06:
                    continue
                self.nap = {"cam": cam, "start": pts[0][0], "pos": pos}
                photo = best_photo([cam], pts[0][0], now)
                notify("Dog is napping", f"{place(cam.area).capitalize()} since {clock(pts[0][0])}",
                       photo if photo is not None else cam.snap, priority=2,
                       tags="dog,zzz", cam=cam)
                return
        else:
            cam = self.nap["cam"]
            with cam.lock:
                recent = [p[1:] for p in cam.track if now - p[0] <= 30]
            moved = len(recent) >= 5 and np.linalg.norm(np.median(recent, axis=0) - self.nap["pos"]) > 0.12
            gone = now - cam.seen_t > 300      # curled up so YOLO lost her doesn't count until 5 min
            if moved or gone or (cam is self.room and (self.pending_out or self.outside)):
                t = now if moved else cam.seen_t
                self.wake = {"cam": cam, "t": t, "dur": t - self.nap["start"]}
                self.nap, self.last_wake_t = None, now

    def resolve_wake(self, now):
        """Wait a bit after she wakes so one message can say where she went."""
        if not self.wake or now - self.wake["t"] < 120 or self.pending_out:
            return
        w, self.wake = self.wake, None
        nap = f"after a {dur(w['dur'])} nap"
        here = [c for c in self.cams if c.seen_recently(30)]
        if w["cam"] in here:
            photo = best_photo([w["cam"]], w["t"] - 60, now)
            notify("Dog woke up", f"{nap.capitalize()}, still {place(w['cam'].area)}",
                   photo if photo is not None else w["cam"].snap, tags="dog", cam=w["cam"])
        elif here:
            photo = best_photo([here[0]], w["t"] - 60, now)
            notify("Dog woke up", f"{nap.capitalize()}, now {place(here[0].area)}",
                   photo if photo is not None else here[0].snap, tags="dog", cam=here[0])
        else:
            notify("Dog woke up and wandered off", f"{nap.capitalize()}, no longer {place(w['cam'].area)}",
                   tags="dog", cam=w["cam"])


class MessWatch:
    """New, persistent spot on the floor where Dog just was -> CLIP check -> urgent alert."""
    MESS = ["dog vomit on the floor", "yellow foamy bile on the floor", "a puddle of puke on the floor",
            "dog poop on the floor", "dog diarrhea on the floor"]
    OTHER = ["a clean floor", "a rug", "a dog toy", "a shoe", "a sock", "clothes on the floor",
             "a piece of paper", "a shadow on the floor", "sunlight on the floor", "a dog bowl",
             "a robot vacuum", "a bag", "a cable", "a white dog lying down", "dog hair", "a towel",
             "a tuft of white dog fur", "a clump of fluffy dog hair", "a dust bunny", "lint on the floor",
             "a white fluffy dog toy"]
    clip = None
    clip_lock = threading.Lock()
    last_alert = 0.0                           # one puke alert per 2 h across both cams

    def __init__(self, cam):
        self.cam = cam
        self.ref = None
        self.clean = None                      # full-res frame from before anything new appeared
        self.cands = []                        # {"box", "first", "n", "dog_was_here"}
        self.spot = None                       # PTZ spot the above belong to
        self.by_spot = {}

    @classmethod
    def load_clip(cls):
        import open_clip, torch
        model, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
        tok = open_clip.get_tokenizer("ViT-B-32")
        with torch.no_grad():
            text = model.encode_text(tok(cls.MESS + cls.OTHER).to(next(model.parameters()).device))
            text /= text.norm(dim=-1, keepdim=True)
        cls.clip = (model.eval(), pre, text, torch)
        log.info("CLIP loaded")

    GOOD = ["a cute photo of a fluffy white dog's face looking at the camera",
            "a white dog standing, looking away into the distance, side view of its head",
            "a white dog lying down asleep on the floor"]
    KINDS = ["face", "looking out", "sleeping"]
    BAD = ["a close-up of the back and tail of a fluffy white dog, no face visible",
           "a blurry photo", "a dog mostly cut off by the edge of the photo, only part of its body visible",
           "an empty outdoor railing", "a dark underexposed photo"]
    photo_text = None

    @classmethod
    def photo_score(cls, img_bgr):
        """0..1: how much this looks like a nice, clear photo of her (face / lying down)."""
        from PIL import Image
        cls.warm()
        with cls.clip_lock:
            model, pre, _, torch = cls.clip
            if cls.photo_text is None:
                import open_clip
                tok = open_clip.get_tokenizer("ViT-B-32")
                with torch.no_grad():
                    t = model.encode_text(tok(cls.GOOD + cls.BAD).to(next(model.parameters()).device))
                cls.photo_text = t / t.norm(dim=-1, keepdim=True)
            img = pre(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(next(model.parameters()).device)
            with torch.no_grad():
                f = model.encode_image(img)
                f /= f.norm(dim=-1, keepdim=True)
                probs = (100 * f @ cls.photo_text.T).softmax(-1)[0].tolist()
        good = probs[:len(cls.GOOD)]
        return sum(good), cls.KINDS[good.index(max(good))]

    @classmethod
    def warm(cls):
        with cls.clip_lock:
            if cls.clip is None:
                cls.load_clip()

    @classmethod
    def mess_score(cls, crop_bgr):
        from PIL import Image
        cls.warm()
        with cls.clip_lock:
            model, pre, text, torch = cls.clip
            img = pre(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(next(model.parameters()).device)
            with torch.no_grad():
                f = model.encode_image(img)
                f /= f.norm(dim=-1, keepdim=True)
                probs = (100 * f @ text.T).softmax(-1)[0].tolist()
        labels = cls.MESS + cls.OTHER
        top = sorted(zip(probs, labels), reverse=True)[:3]
        return sum(probs[:len(cls.MESS)]), top, f[0].cpu().numpy()

    def run(self):
        while True:
            time.sleep(5)
            try:
                self.check()
            except Exception:
                log.exception("mess check")

    def check(self):
        cam, now = self.cam, time.time()
        with cam.lock:
            frame = cam.frame
            if frame is None or not cam.parked() or now - cam.raw_t < 15 or now - cam.person_t < 15:
                return                         # moving, or someone in view: things are moving / covered
            history = [(t, b) for t, b, s in cam.boxes if s == cam.spot]
            spot = cam.spot
        if "outdoor" in str(cam.area).lower():
            self.ref, self.clean, self.cands = None, None, []
            return
        if spot != self.spot:                  # PTZ parked somewhere else: swap in that spot's floor memory
            self.by_spot[self.spot] = (self.ref, self.clean, self.cands)
            self.ref, self.clean, self.cands = self.by_spot.get(spot, (None, None, []))
            self.spot = spot
        lab = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2LAB), (7, 7), 0)
        lab = lab.astype(np.float32)
        if self.ref is None:
            self.ref, self.clean = lab, frame
            return
        # cancel global light / colour shifts (smart lights) before differencing
        lab += np.median(self.ref.reshape(-1, 3), 0) - np.median(lab.reshape(-1, 3), 0)
        mask = (np.linalg.norm(lab - self.ref, axis=2) > 22).astype(np.uint8)
        if mask.mean() > 0.25:                 # big lighting change or the camera moved
            self.ref, self.clean, self.cands = lab, frame, []
            return
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        area = 640 * 360
        blobs = [tuple(int(v) for v in s[:4]) for s in stats[1:] if 0.0004 * area <= s[4] <= 0.03 * area]

        kept = []
        for b in blobs:
            c = next((c for c in self.cands if iou(c["box"], b) > 0.3), None)
            if c:
                c["box"], c["n"] = b, c["n"] + 1
            else:
                c = {"box": b, "first": now, "n": 1, "dog_was_here": dog_was_here(b, history, now)}
            kept.append(c)
        self.cands = kept

        for c in [c for c in self.cands if c["n"] >= 12]:  # ~60 s unchanged with nobody around
            self.cands.remove(c)
            x, y, w, h = c["box"]
            self.ref[y:y + h, x:x + w] = lab[y:y + h, x:x + w]   # absorb so it is judged once
            if not c["dog_was_here"]:
                log.info("%s: new object %s where Dog wasn't - ignored", cam.name, c["box"])
                continue
            box = [int(v) for v in np.array(c["box"]) * [W / 640, H / 360, W / 640, H / 360]]
            sat, val = self.blob_colour(frame, c["box"], mask)
            if sat < 25 and val > 200:         # bright white: a tuft of her fur or lint (puke is duller)
                log.info("%s: spot %s is bright white (S%d V%d) - fur or lint, ignored", cam.name, c["box"], sat, val)
                continue
            if c["box"][2] * c["box"][3] < 0.0025 * area:   # smaller than a puddle could be (~24x24px)
                log.info("%s: spot %s too small for puke - ignored", cam.name, c["box"])
                continue
            p, top, sig = self.spot_score(frame, box)
            before = self.spot_score(self.clean, box)[0] if self.clean is not None else 0.0
            log.info("%s: spot %s mess_p=%.2f (before %.2f) top=%s", cam.name, c["box"], p, before,
                     [(l, round(q, 2)) for q, l in top])
            if top[0][1] not in self.MESS:
                log.info("%s: spot %s best match is %r, not a mess - ignored", cam.name, c["box"], top[0][1])
                continue
            if p >= MESS_P and p - before >= 0.3:
                if now - MessWatch.last_alert < 2 * 3600:
                    log.info("%s: spot %s would alert, but one was sent <2 h ago", cam.name, c["box"])
                    continue
                sim = FalseAlarms.similarity(sig)
                if sim > FalseAlarms.MATCH:
                    log.info("%s: spot %s looks like a past false alarm (%.2f) - ignored", cam.name, c["box"], sim)
                    continue
                X, Y, BW, BH = box
                shot = cv2.rectangle(frame.copy(), (X - 20, Y - 20), (X + BW + 20, Y + BH + 20), (0, 0, 255), 4)
                aid = FalseAlarms.remember(sig, frame[max(0, Y - 40):Y + BH + 40, max(0, X - 40):X + BW + 40])
                MessWatch.last_alert = now
                notify("Possible puke on the floor!", f"{cam.area}: looks like {top[0][1]} ({p:.0%})",
                       shot, priority=5, tags="warning,dog", actions=FalseAlarms.action(aid), cam=cam)

        # slowly follow sunlight etc., but never inside a changed area
        still = cv2.dilate(mask, np.ones((15, 15), np.uint8)) == 0
        self.ref[still] = 0.95 * self.ref[still] + 0.05 * lab[still]
        if not self.cands and mask.mean() < 0.01:
            self.clean = frame                 # last view of the floor with nothing new on it

    @staticmethod
    def blob_colour(frame, b, mask):
        x, y, w, h = b
        hsv = cv2.cvtColor(cv2.resize(frame, (640, 360))[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
        m = mask[y:y + h, x:x + w] > 0
        px = hsv[m] if m.sum() >= 10 else hsv.reshape(-1, 3)
        return float(np.median(px[:, 1])), float(np.median(px[:, 2]))

    def spot_score(self, img, box):
        """CLIP is touchy about framing, so average a few crop sizes / offsets."""
        x, y, w, h = box
        ps, tops, sig = [], [], None
        for f in (0.25, 0.45, 0.7):
            for dx, dy in ((0, 0), (8, -6), (-8, 6)):
                pad = int(max(w, h) * f)
                crop = img[max(0, y - pad + dy):min(H, y + h + pad + dy), max(0, x - pad + dx):min(W, x + w + pad + dx)]
                p, top, feat = self.mess_score(crop)
                ps.append(p)
                tops.append(top)
                if f == 0.45 and dx == 0:
                    sig = feat                 # what this spot "looks like", for false-alarm memory
        return float(np.mean(ps)), tops[int(np.argmax(ps))], sig


class FalseAlarms:
    """'False alarm' button on puke alerts: the spot's CLIP look is saved and similar spots are skipped later."""
    DIR = HERE / "false_alarms"
    MATCH = CFG.get("false_alarm_match", 0.9)
    TOPIC = CFG["ntfy_topic"] + "-feedback"
    negs, lock = [], threading.Lock()

    @classmethod
    def load(cls):
        cls.DIR.mkdir(exist_ok=True)
        cls.negs = [np.load(p) for p in cls.DIR.glob("*.npy")]
        log.info("false alarms remembered: %d", len(cls.negs))

    @classmethod
    def similarity(cls, sig):
        with cls.lock:
            return max((float(sig @ n) for n in cls.negs), default=0.0) if sig is not None else 0.0

    @classmethod
    def remember(cls, sig, crop):
        aid = time.strftime("%Y%m%d-%H%M%S")
        if sig is not None:                    # on disk too, so a tap still works after a restart
            (cls.DIR / "pending").mkdir(parents=True, exist_ok=True)
            np.save(cls.DIR / "pending" / f"{aid}.npy", sig)
            if crop.size:
                cv2.imwrite(str(cls.DIR / "pending" / f"{aid}.jpg"), crop)
        return aid

    @classmethod
    def action(cls, aid):
        return f"http, False alarm, https://ntfy.sh/{cls.TOPIC}, method=POST, body={aid}, clear=true"

    @classmethod
    def listen(cls):
        while True:
            try:
                with requests.get(f"https://ntfy.sh/{cls.TOPIC}/json", stream=True, timeout=(10, 600)) as r:
                    for line in r.iter_lines():
                        ev = json.loads(line) if line else {}
                        if ev.get("event") == "message":
                            m = ev.get("message", "").strip()
                            if m.lower() in ("discord on", "discord off"):
                                Discord.set(m.lower().endswith("on"))
                            elif m.lower() == "person me":
                                PersonMute.pause()
                            else:
                                cls.mark(m)
            except Exception as e:
                log.info("feedback listener reconnecting: %s", e)
            time.sleep(10)

    @classmethod
    def mark(cls, aid):
        src = cls.DIR / "pending" / f"{aid}.npy"
        if not aid.replace("-", "").isdigit() or not src.exists():
            log.info("false-alarm tap for unknown alert %r", aid)
            return
        with cls.lock:
            src.replace(cls.DIR / f"{aid}.npy")
            jpg = src.with_suffix(".jpg")
            if jpg.exists():
                jpg.replace(cls.DIR / f"{aid}.jpg")
            cls.negs.append(np.load(cls.DIR / f"{aid}.npy"))
        log.info("marked %s as a false alarm (%d remembered)", aid, len(cls.negs))


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter)


def dog_was_here(b, history, now):
    """Did Dog stand over this spot in the last 10 minutes? (puke shows up where she was)"""
    x, y, w, h = b
    cx, cy = (x + w / 2) / 640, (y + h / 2) / 360
    for t, (x1, y1, x2, y2) in history:
        mx, my = (x2 - x1) * 0.3, (y2 - y1) * 0.3
        if now - t < 600 and x1 - mx <= cx <= x2 + mx and y1 - my <= cy <= y2 + my:
            return True
    return False


def ptzctl_step():
    import ptzctl
    return ptzctl.STEP_S


class Patrol:
    """Ceiling cam: whenever no camera sees Dog, sweep the whole pan range slowly - step, settle,
    look - on the near row one way and the far row back, and stop on her when she turns up."""
    AFTER = CFG.get("patrol_after_min", 1) * 60
    EVERY = CFG.get("patrol_every_min", 2) * 60     # rest between sweeps that found nothing
    ROWS = sorted({s["tilt"] for s in CFG["spots"]})
    MAX_STEPS = 24                                   # safety; the pan stop normally ends a row first
    DWELL = CFG.get("patrol_dwell_s", 8)
    HOLD = CFG.get("patrol_found_hold_s", 120)       # stay on a patrol hit so the scanner can confirm her

    def __init__(self, cam, flex, tracker):
        import ptzctl
        self.cam, self.flex, self.tracker = cam, flex, tracker
        self.spots = sorted(CFG["spots"], key=lambda s: (s["tilt"], s["steps"]))   # fewest re-homes
        self.home = CFG.get("home_spot", self.spots[0]["name"])
        self.ptz = ptzctl.Ptz(cam.url, cam.fresh_frame)
        self.refs = {s["name"]: ptzctl.features(cv2.imread(str(HERE / "spots" / (s["name"] + ".jpg"))))
                     for s in self.spots}
        self.identify = ptzctl.identify
        self.last = 0.0

    def go(self, name):
        s = next(s for s in self.spots if s["name"] == name)
        cam = self.cam
        with cam.lock:
            cam.moving = True
            cam.track.clear()                  # positions from the old view mean nothing now
        seen = name
        try:
            self.ptz.goto(s["tilt"], s["steps"], self.refs[name])
            for _ in range(3):                 # step counts drift; steer by what the camera actually sees
                seen = self.identify(cam.fresh_frame(), self.refs)
                if seen == name:
                    break
                other = next((o for o in self.spots if o["name"] == seen), None)
                log.info("patrol: aimed at %s, view looks like %s", name, seen)
                if other and other["tilt"] == s["tilt"]:
                    n = s["steps"] - other["steps"]
                    for _ in range(abs(n)):
                        self.ptz.move(np.sign(n) * 1.0, 0, ptzctl_step())
                    self.ptz.goto(s["tilt"], self.ptz.at[1], self.refs[name])   # fine-align only
                else:
                    self.ptz.at = None             # lost: re-home and try again
                    self.ptz.goto(s["tilt"], s["steps"], self.refs[name])
        except Exception:
            self.ptz.at = None                     # a move failed mid-way: position unknown, re-home next time
            raise
        finally:
            seen = seen or name                    # a failed move must not leave the place unnamed
            with cam.lock:
                cam.spot, cam.area = seen, seen
                cam.moving, cam.moved_t = False, time.time()

    def run(self):
        self.go(self.home)
        while True:
            time.sleep(5)
            try:
                self.maybe_patrol()
            except Exception:
                log.exception("patrol")

    @staticmethod
    def on_hold():
        try:
            return time.time() < float((HERE / "ptz-hold-until").read_text().strip())
        except (OSError, ValueError):
            return False

    def maybe_patrol(self):
        now = time.time()
        # Another tool (the Lights light-mapping probe) is driving the camera: leave it alone until the
        # time in ptz-hold-until, then re-home, since we no longer know where it points.
        if self.on_hold():
            if not getattr(self, "held", False):
                log.info("patrol: camera on hold for another tool (ptz-hold-until)")
            self.held = True
            return
        if getattr(self, "held", False):
            self.held = False
            self.ptz.at = None
            log.info("patrol: hold over - re-homing the camera")
            self.go(self.home)
            self.last = time.time()
            return
        unseen = now - max(self.cam.seen_t, self.flex.seen_t, self.flex.raw_t)
        t = self.tracker
        # While she's out, look indoors once the outdoor cam has had 2 min of live video without
        # her: finding her inside ends the trip right away instead of after IN_GONE_S.
        if t.pending_out or (t.outside and self.flex.unseen_watch < 120):
            return
        if unseen < self.AFTER or now - self.last < getattr(self, "wait", self.EVERY):
            return
        if now - self.cam.frame_t > 10:
            return                                   # ceiling cam is off / not streaming
        log.info("patrol: nobody has seen her for %s - sweeping", dur(unseen) if unseen < 86400 else "a while")
        found = self.sweep()
        self.last = time.time()
        if found:
            self.wait = self.HOLD
            return
        self.wait = self.EVERY
        log.info("patrol: swept everything, not found (bedroom / bathroom?) - next sweep in %s", dur(self.EVERY))
        if self.EVERY:                               # non-stop search: the next sweep homes itself
            self.go(self.home)

    def look(self):
        """Fresh frame after the camera settled: is she in it? (indoor thresholds)"""
        frame = self.cam.fresh_frame()
        with yolo_lock:
            r = yolo(frame, classes=[CAT, DOG, SHEEP], conf=0.3, verbose=False)[0]
        hits = [(p, b) for c, p, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist())
                if (c == DOG and p >= CONF) or (c in (CAT, SHEEP) and p >= 0.5)]
        return frame, max(hits, default=None)

    def sweep(self):
        import ptzctl
        cam, t = self.cam, self.tracker
        with cam.lock:
            cam.moving = True
            cam.track.clear()
        win = cv2.createHanningWindow((640, 360), cv2.CV_32F)
        gray = lambda f: cv2.cvtColor(cv2.resize(f, (640, 360)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        found = None
        try:
            self.ptz.home()                          # pan stop + floor-side tilt: a known start
            tilt_at = 0.0
            for row, tilt in enumerate(self.ROWS):
                if tilt > tilt_at:
                    self.ptz.move(0, -ptzctl.FLOOR, tilt - tilt_at)
                    tilt_at = tilt
                direction = 1.0 if row % 2 == 0 else -1.0
                frame, hit = self.look()
                for step in range(self.MAX_STEPS):
                    if hit:
                        found = (frame, hit)
                        break
                    if self.on_hold():
                        log.info("patrol: sweep stopped - camera wanted by another tool")
                        return False
                    if self.flex.seen_recently(30) or t.pending_out:
                        log.info("patrol: she turned up on the outdoor cam - sweep stopped")
                        return True
                    before = gray(frame)
                    self.ptz.move(direction, 0, ptzctl.STEP_S)
                    frame, hit = self.look()
                    (dx, dy), _ = cv2.phaseCorrelate(before, gray(frame), win)
                    if np.hypot(dx, dy) < 4 and not hit:
                        break                        # hit the pan stop: end of this row
                if found:
                    break
        except Exception:
            self.ptz.at = None
            raise
        finally:
            self.ptz.at = None                       # off the mapped grid now; go() re-homes
            if found:
                where = self.identify(found[0], self.refs) or "the apartment"
                log.info("patrol: found her (%.2f) - %s", found[1][0], where)
                with cam.lock:
                    cam.spot, cam.area = where, where
            with cam.lock:
                cam.moving, cam.moved_t = False, time.time()
        return found is not None


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable(open(HERE / "crash.log", "a"), all_threads=True)   # native crashes leave a trace
    log.info("starting")
    room, flex = Cam(CFG["cameras"][0]), Cam(CFG["cameras"][1])
    if CFG.get("flex_fixed_view") == "outdoor":
        flex.fps = CFG.get("outdoor_fps", 1)   # she takes seconds to leave; 1/s is plenty and frees CPU
    flex.clip_buf = deque()
    for cam in (room, flex):
        threading.Thread(target=cam.run, name=cam.name, daemon=True).start()
        threading.Thread(target=MessWatch(cam).run, name=cam.name + " mess", daemon=True).start()
    threading.Thread(target=MessWatch.warm, name="clip", daemon=True).start()
    if CFG.get("flex_fixed_view") == "outdoor":
        threading.Thread(target=OutdoorBuffer.run, name="outdoor buffer", daemon=True).start()
    FalseAlarms.load()
    threading.Thread(target=FalseAlarms.listen, name="feedback", daemon=True).start()
    tracker = Tracker(room, flex)
    if CFG.get("spots"):
        def start_patrol():
            # The ceiling cam is often switched off while the user is home; its ONVIF
            # connect used to crash the whole program, taking the outdoor cam down too.
            while True:
                try:
                    Patrol(room, flex, tracker).run()
                    return
                except Exception as e:
                    log.warning("patrol unavailable (%s) - retrying in 5 min", str(e)[:80])
                    time.sleep(300)
        threading.Thread(target=start_patrol, name="patrol", daemon=True).start()
    tracker.run()
