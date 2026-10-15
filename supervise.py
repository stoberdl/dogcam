"""Keeps dogcam.py running: Task Scheduler starts this at logon; it relaunches DogCam whenever it exits."""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
PY = HERE / "venv" / "Scripts" / "python.exe"
LOG = HERE / "supervise.log"

while True:
    start = time.time()
    with open(HERE / "crash.log", "a") as err:
        code = subprocess.call([str(PY), str(HERE / "dogcam.py")], cwd=HERE, stdout=subprocess.DEVNULL, stderr=err,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} dogcam.py exited with {code} after {time.time() - start:.0f}s"
                " - restarting in 15s\n")
    time.sleep(15)
