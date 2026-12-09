"""Persist original Walk samples and run one photo generation at a time."""

from collections import deque
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import time
import uuid

import bpy
import numpy as np

from .capture import save_json
from .scene import CV_TO_BLENDER


FPS = 25
RUNNER = Path(__file__).with_name("generate_photo.py")


class WalkSession:
    def __init__(self, scene, folder, shot):
        self.scene = scene
        self.folder = folder
        self.started = time.monotonic()
        self.poses = []
        self.times = []
        self.marks = []
        self.header = {key: shot[key] for key in ("K", "width", "height", "camera_convention")}
        self.raw = (folder / "walk_samples.jsonl").open("x", encoding="utf-8", buffering=1)
        self.trajectory = (folder / "trajectory.jsonl").open("x", encoding="utf-8", buffering=1)
        self.write(self.raw, {"type": "capture", **self.header})
        self.write(self.trajectory, {"type": "trajectory", "source": "walk_samples", "fps": FPS, **self.header})

    @staticmethod
    def write(stream, row):
        stream.write(json.dumps(row, allow_nan=False) + "\n")

    def sample(self, pose=None):
        if pose is None:
            pose = [list(row) for row in self.scene.pw_camera.matrix_world @ CV_TO_BLENDER]
        seconds = time.monotonic() - self.started if self.times else 0.0
        index = len(self.poses)
        self.times.append(seconds)
        self.poses.append(pose)
        sample = {"time_s": seconds, "camera_to_world": pose}
        self.write(self.raw, {"type": "sample", **sample})
        self.write(self.trajectory, {"type": "frame", "index": index, **sample})
        return index

    def add_mark(self, shot):
        self.marks.append(shot)
        save_json(self.folder / "markers.json", {"schema_version": 1, **self.header, "keyframes": self.marks})

    def finish(self):
        self.raw.close()
        self.trajectory.close()
        np.savez_compressed(
            self.folder / "camera_samples.npz", camera_to_world=np.asarray(self.poses),
            model_time_s=np.asarray(self.times), fps=FPS, **self.header,
            marker_frames=np.array([mark["walk_sample_index"] for mark in self.marks], dtype=int),
        )


def start(scene, shot):
    if scene.pw_output:
        output = Path(bpy.path.abspath(scene.pw_output))
    elif bpy.data.filepath:
        output = Path(bpy.data.filepath).parent / "photowalk_sessions"
    else:
        output = Path.home() / "PhotoWalk" / "photowalk_sessions"
    folder = output.resolve() / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    return WalkSession(scene, folder, shot)


class PhotoQueue:
    def __init__(self):
        self.pending = deque()
        self.current = None

    def schedule(self, folder, config):
        if folder in self.pending_folders():
            return
        self.pending.append((folder, config))

    def pending_folders(self):
        folders = {item[0] for item in self.pending}
        if self.current is not None:
            folders.add(self.current[0])
        return folders

    def advance(self):
        if self.current is not None:
            folder, process, log = self.current
            if process.poll() is None:
                return
            log.close()
            self.current = None
            if not (folder / "photo_run.json").exists():
                self.failure(folder, f"Photo worker exited {process.returncode}. See worker.log.")
        if self.pending:
            folder, config = self.pending.popleft()
            python = shutil.which("python3") or shutil.which("python")
            log = (folder / "worker.log").open("w", encoding="utf-8")
            try:
                if python is None:
                    raise FileNotFoundError("Python 3 is needed to launch the photo worker.")
                command = [python, str(RUNNER), str(folder), "--config", str(config)]
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                self.current = folder, process, log
            except OSError as error:
                log.close()
                self.failure(folder, str(error), model_calls=0)

    @staticmethod
    def failure(folder, error, model_calls=None):
        save_json(folder / "photo_run.json", {
            "run_id": folder.parent.name + "/" + folder.name, "actor": "local_photo_worker",
            "status": "failed", "error": error, "model_calls": model_calls, "wall_seconds": None,
            "model": "black-forest-labs/FLUX.2-klein-4B", "service": "local stable-diffusion.cpp",
            "api_cost": 0, "compute_cost": None, "currency": "USD",
            "cost_basis": "Local worker with no billed API. Device usage is unavailable.",
        })
