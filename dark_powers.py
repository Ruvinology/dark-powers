"""Dark sorcerer powers for your webcam.

Setup:  pip install ultralytics mediapipe sounddevice imageio-ffmpeg
Run:    python dark_powers.py

CHARGE  bend your elbow with your hand up and OPEN
BLAST   push your open hand out until your arm is straight
VANISH  make a FIST: the energy is pulled into your hand and disappears
SHIELD  cross your forearms in front of your chest
STORM   raise both arms high; two fists end it

Keys    1 green, 2 red, 3 purple, 4 blue, q quit
        r starts a recording after 3 seconds, r again stops and saves it
        (clips go to Videos/Dark powers)
        m turns the sound on or off, f switches full screen

Stand back so the camera sees both shoulders, elbows and hands.
Warning: this shows flickering light.
"""
import argparse
import math
import random
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    import mediapipe as mp
except ImportError:
    mp = None   # the powers still work, but without finger tracking
try:
    import sounddevice
except (ImportError, OSError):
    sounddevice = None   # the powers still work, but silently
try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None   # clips are still saved, but sound goes in its own file

MODEL = "yolov8n-pose.pt"   # finds body joints; downloads on the first run
GPU = torch.cuda.is_available()      # an NVIDIA card lets the AI look more often
AI_SIZE = 480 if GPU else 320        # smaller = faster, bigger = more accurate
AI_PER_SECOND = 30 if GPU else 15    # lower = less work for your computer
HANDS_PER_SECOND = 15       # finger tracking runs on the processor; lower = lighter
HAND_MODEL = Path(__file__).parent / "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
FIST, OPEN = 0.35, 0.7      # 0 = all fingers closed, 1 = all fingers open
AI_THREADS = 2              # processor threads the AI may use
JOINT_CONFIDENCE = 0.5      # how sure the model must be about each joint
CHARGE_SECONDS = 2.0        # time to charge fully
BLAST_SECONDS = 0.9
VANISH_SECONDS = 0.35       # how fast a fist makes the energy disappear
MIN_CHARGE_TO_FIRE = 0.5
VOLUME = 0.6                # 0 = silent, 1 = loudest
SHIELD_VOLUME = 1.0         # only the shield; 0 = silent
SHIELD_FILE = Path(__file__).parent / "force_field.wav"
RATE = 44100                # sound samples per second
CLIP_FOLDER = Path.home() / "Videos" / "Dark powers"
CLIP_FPS = 30
CLIP_MAX_SECONDS = 120      # stops by itself, so it cannot fill your disk
COUNTDOWN = 3               # seconds to get into position
COLORS = {"1": (70, 255, 30), "2": (25, 30, 255),   # blue, green, red order
          "3": (255, 40, 130), "4": (255, 120, 20)}
ARMS = {"left": (5, 7, 9), "right": (6, 8, 10)}  # shoulder, elbow, wrist


def elbow_angle(shoulder, elbow, wrist):
    """180 = straight arm, 90 = bent at a right angle."""
    a, b = shoulder - elbow, wrist - elbow
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
    return math.degrees(math.acos(np.clip(cos, -1, 1)))


def find_arms(frame, model):
    """Joints of both arms of the biggest person: {"left": (3 points), ...}"""
    result = model.predict(frame, imgsz=AI_SIZE, verbose=False)[0]
    if len(result.boxes) == 0:
        return {}
    sizes = result.boxes.xywh[:, 2] * result.boxes.xywh[:, 3]
    joints = result.keypoints.data[int(sizes.argmax())].cpu().numpy()
    return {side: joints[list(ids), :2] for side, ids in ARMS.items()
            if joints[list(ids), 2].min() > JOINT_CONFIDENCE}


class Tracker(threading.Thread):
    """Finds the arms in the background, so the video never waits for the AI."""

    def __init__(self, model):
        super().__init__(daemon=True)
        self.model = model
        self.frame = None      # newest (picture, time) waiting to be checked
        self.found = {}        # newest answer
        self.count = 0         # pictures checked so far
        self.running = True

    def run(self):
        while self.running:
            job, self.frame = self.frame, None
            if job is None:
                time.sleep(0.002)
                continue
            started = time.monotonic()
            self.found = {**find_arms(job[0], self.model), "time": job[1]}
            self.count += 1
            # set after each check, because the AI library resets it on its first one
            torch.set_num_threads(AI_THREADS)
            time.sleep(max(0, 1 / AI_PER_SECOND - (time.monotonic() - started)))


def open_hand_model():
    """Load Google's hand model, downloading it (about 8 MB) the first time."""
    if mp is None:
        print("Finger tracking is off. To turn it on: pip install mediapipe")
        return None
    try:
        if not HAND_MODEL.exists():
            print("Downloading the hand model...")
            part = HAND_MODEL.with_suffix(".part")
            urllib.request.urlretrieve(HAND_MODEL_URL, part)
            if part.stat().st_size < 1_000_000:   # an error page, not the model
                raise OSError("the hand model did not download properly")
            part.replace(HAND_MODEL)   # only keep a complete download
        vision = mp.tasks.vision
        base = mp.tasks.BaseOptions(model_asset_buffer=HAND_MODEL.read_bytes())
        return vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(base_options=base, num_hands=1))
    except Exception as problem:   # no internet, broken file, unsupported computer...
        print(f"Finger tracking is off: {problem}")
        return None


def arm_axes(joints):
    """Start, direction, side and length used to describe places near the hand."""
    shoulder, elbow, wrist = joints
    forearm = wrist - elbow
    size = np.linalg.norm(forearm) + 1e-6
    along = forearm / size
    # an arm pointing at the camera looks short, so also compare the upper arm
    size = max(size, 0.6 * np.linalg.norm(elbow - shoulder), 1.0)
    return wrist, along, np.array([-along[1], along[0]]), size


def read_hand(frame, joints, model):
    """Zoom in on one hand and find its palm, fingertips and how open it is."""
    wrist, along, side, size = arm_axes(joints)
    middle, wide = wrist + along * size * 0.3, max(80.0, size * 1.7)
    zoom = 256 / wide
    move = np.float32([[zoom, 0, 128 - middle[0] * zoom], [0, zoom, 128 - middle[1] * zoom]])
    crop = cv2.warpAffine(frame, move, (256, 256))
    picture = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    result = model.detect(picture)
    if not result.hand_landmarks:
        return None
    flat = np.array([(p.x, p.y) for p in result.hand_landmarks[0]])
    flat = middle + (flat - 0.5) * wide   # back to places in the whole picture
    if np.linalg.norm(flat[0] - wrist) > wide * 0.4:
        return None   # this hand belongs to another arm
    # the 3D points tell bent fingers from fingers that point at the camera
    solid = np.array([(p.x, p.y, p.z) for p in result.hand_world_landmarks[0]])
    reach = np.linalg.norm(solid - solid[0], axis=1)
    is_open = np.mean([reach[tip] > reach[tip - 2] * 1.12 for tip in (8, 12, 16, 20)])

    def near_arm(p):   # describe places relative to the arm, so they move with it
        away = np.asarray(p) - wrist
        return np.stack([away @ along, away @ side], -1) / size

    palm = flat[[0, 5, 9, 13, 17]].mean(0)
    return {"palm": near_arm(palm), "tips": near_arm(flat[[4, 8, 12, 16, 20]]),
            "knuckle": near_arm(flat[9]), "wrist": near_arm(flat[0]), "open": float(is_open)}


class HandTracker(threading.Thread):
    """Reads the fingers in the background."""

    def __init__(self, model):
        super().__init__(daemon=True)
        self.model = model
        self.job = None        # newest (picture, {side: joints}, time)
        self.found = {}        # newest reading for each side
        self.running = True

    def run(self):
        while self.running:
            job, self.job = self.job, None
            if job is None:
                time.sleep(0.004)
                continue
            started = time.monotonic()
            frame, arms, when = job
            found = dict(self.found)
            for side, joints in arms.items():
                reading = read_hand(frame, joints, self.model)
                if reading:
                    found[side] = {**reading, "time": when}
            self.found = found
            time.sleep(max(0, 1 / HANDS_PER_SECOND - (time.monotonic() - started)))


class Spring:
    """A value with weight: it lags behind its target, overshoots and settles."""

    def __init__(self, speed, damping):
        self.speed, self.damping = speed, damping
        self.value = self.rate = None

    def follow(self, target, dt):
        target = np.asarray(target, float)
        if self.value is None:
            self.value, self.rate = target.copy(), np.zeros_like(target)
        steps = max(1, math.ceil(dt * 120))   # small steps keep it stable
        for _ in range(steps):
            pull = self.speed ** 2 * (target - self.value)
            self.rate += (pull - 2 * self.damping * self.speed * self.rate) * dt / steps
            self.value += self.rate * dt / steps
        return self.value


def ease(x):
    """Slow start and slow finish instead of a constant speed."""
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def point(p):
    return int(p[0]), int(p[1])


def make_noise(seed, power=1.7, size=256):
    """Cloud-like texture, 0 to 1, that repeats without a visible seam."""
    white = np.random.default_rng(seed).standard_normal((size, size))
    f = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.fftfreq(size)[None])
    f[0, 0] = 1
    cloud = np.fft.ifft2(np.fft.fft2(white) / f ** power).real
    low, high = np.percentile(cloud, (1, 99))
    return ((cloud - low) / (high - low)).clip(0, 1).astype(np.float32)


def sample(texture, shape, zoom, dx, dy):
    """Cut a scrolled and zoomed piece out of a repeating texture."""
    size = texture.shape[0]
    move = np.float32([[zoom, 0, dx % size], [0, zoom, dy % size]])
    return cv2.warpAffine(texture, move, (shape[1], shape[0]),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_WRAP)


def add_patch(layer, patch, center):
    """Add a small picture onto a layer, cut off at the borders."""
    h, w = patch.shape
    x, y = int(center[0] - w / 2), int(center[1] - h / 2)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(layer.shape[1], x + w), min(layer.shape[0], y + h)
    if x2 > x1 and y2 > y1:
        layer[y1:y2, x1:x2] += patch[y1 - y:y2 - y, x1 - x:x2 - x]


def lightning(start, end, rough=0.16, branches=4):
    """Branching lightning: [(points, brightness), ...]"""
    line = np.array([start, end], float)
    swing = np.linalg.norm(end - start) * rough
    for _ in range(6):   # split every piece in half and push the middle sideways
        a, b = line[:-1], line[1:]
        side = np.stack([a[:, 1] - b[:, 1], b[:, 0] - a[:, 0]], 1)
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-6
        middle = (a + b) / 2 + side * np.random.normal(0, swing * 0.5, (len(a), 1))
        joined = np.empty((len(line) * 2 - 1, 2))
        joined[::2], joined[1::2] = line, middle
        line, swing = joined, swing * 0.52
    parts = [(line, 1.0)]
    for _ in range(branches):
        at = random.randint(6, 50)
        ahead = (end - start) * random.uniform(0.15, 0.4)
        turn = random.choice((-1, 1)) * random.uniform(0.3, 0.9)
        c, s = math.cos(turn), math.sin(turn)
        tip = line[at] + (ahead[0] * c - ahead[1] * s, ahead[0] * s + ahead[1] * c)
        parts += [(p, 0.45) for p, _ in lightning(line[at], tip, rough, 0)]
    return parts


class Strikes:
    """Lightning that flashes, fades and strikes again at uneven times.

    Every strike stays attached to its two end points while they move.
    """

    def __init__(self):
        self.live = []   # [shape from (0, 0) to (1, 0), which pair, age, lifetime]
        self.wait = 0.0

    def update(self, dt, pairs, gap, rough=0.16, branches=4):
        self.pairs = pairs
        self.live = [[p, i, age + dt, life] for p, i, age, life in self.live
                     if age + dt < life]
        self.wait -= dt
        if self.wait <= 0:
            shape = lightning(np.zeros(2), np.array([1.0, 0.0]), rough, branches)
            self.live.append([shape, random.randrange(len(pairs)), 0.0,
                              random.uniform(0.12, 0.28)])
            self.wait = random.uniform(0.4, 1.6) * gap

    def draw(self, scene, strength, width=2):
        for parts, which, age, life in self.live:
            start, end = self.pairs[which % len(self.pairs)]
            ahead = end - start
            side = np.array([-ahead[1], ahead[0]])
            bright = strength * (1 - age / life) ** 0.7
            for shape, share in parts:
                line = start + shape[:, :1] * ahead + shape[:, 1:] * side
                level = bright * share
                cv2.polylines(scene.sharp, [line.astype(np.int32)], False,
                              int(255 * min(1, level)), width if share == 1 else 1,
                              cv2.LINE_AA)
                cv2.polylines(scene.energy, [(line / 2).astype(np.int32)], False,
                              0.9 * level, 2 if share == 1 else 1, cv2.LINE_AA)


class Arm:
    """Follows one arm smoothly, and remembers its charge and blast."""

    def __init__(self):
        self.joints = None     # where the arm is now (best guess)
        self.speed = None      # how fast each joint moves, pixels per second
        self.seen = None       # last answer from the AI
        self.place = None      # filtered joints at the time of that answer
        self.seen_time = 0.0
        self.missing = 0.0
        self.charge = 0.0
        self.blast = 0.0       # seconds of blast left
        self.tendrils = Strikes()
        self.reading = None    # newest finger reading
        self.grip = 0.5        # 0 = fist, 1 = open hand
        self.palm = np.array([0.3, 0.0])   # where the palm is, relative to the arm
        self.fresh = False     # were the fingers seen just now?
        self.charging = False
        self.vanish = 0.0      # seconds left of the energy being pulled in
        self.reset_energy()

    def reset_energy(self):
        self.orb = Spring(24, 0.55)    # the energy in the hand has weight
        self.aim = Spring(26, 0.75)    # the beam swings slightly behind the arm
        self.old_orb = None

    def track(self, joints, seen_time, now, dt):
        """Filter the AI's answers, and guess the movement since the last one."""
        if joints is None:
            self.missing += dt
            if self.missing > 0.4:   # ignore short tracking gaps
                self.joints = self.place = self.seen = None
                self.reset_energy()
        else:
            self.missing = 0.0
            if joints is not self.seen:
                gap = max(0.01, seen_time - self.seen_time)
                if self.place is None or gap > 0.5:
                    self.place, self.speed = joints.astype(float), np.zeros((3, 2))
                else:
                    guess = self.place + self.speed * gap
                    miss = joints - guess
                    size = np.linalg.norm(joints[2] - joints[1]) + 1e-6
                    # small wobbles are smoothed away, real movements followed quickly
                    trust = np.clip(0.35 + 2.2 * np.linalg.norm(miss, axis=1) / size,
                                    0, 0.9)[:, None]
                    self.place = guess + miss * trust
                    self.speed = self.speed * 0.92 + miss * (0.55 * trust / gap)
                self.seen, self.seen_time = joints, seen_time
        if self.place is None:
            return
        # the AI's answer is already old, so move ahead by the time that passed
        ahead = min(0.15, max(0.0, now - self.seen_time)) + 0.02
        target = self.place + self.speed * ahead * 0.85
        if self.joints is None:
            self.joints = target.copy()
        self.joints = self.joints + (target - self.joints) * (1 - math.exp(-dt * 38))

    def feel(self, reading, now, dt):
        """Take in the newest finger reading."""
        if reading and reading is not self.reading:
            if self.reading is None or now - self.reading["time"] > 1:
                self.grip = reading["open"]
            self.reading = reading
            self.grip += (reading["open"] - self.grip) * 0.6
            self.palm = self.palm + (np.clip(reading["palm"], -1, 1) - self.palm) * 0.5
        self.fresh = self.reading is not None and now - self.reading["time"] < 0.5
        if not self.fresh:   # hand not seen: slowly go back to the usual place
            self.palm = self.palm + (np.array([0.3, 0.0]) - self.palm) * (1 - math.exp(-dt * 3))

    def state(self):
        if not self.fresh:
            return "?"
        return "fist" if self.grip < FIST else "open" if self.grip > OPEN else "half"

    def update(self, joints, seen_time, now, dt, busy=False, reading=None, fingers=False):
        """fingers: is finger tracking on? If not, only the arm pose is used."""
        self.track(joints, seen_time, now, dt)
        self.feel(reading, now, dt)
        charging = False
        if self.joints is not None:
            shoulder, elbow, wrist = self.joints
            angle = elbow_angle(shoulder, elbow, wrist)
            charging = (angle < 120 and wrist[1] < elbow[1] and self.blast <= 0
                        and not busy)
            fire = angle > 150
            if fingers:
                hand = self.state()
                # an open hand starts the charge; it goes on until you make a fist
                charging = charging and (hand == "open" or self.charging and hand != "fist")
                lowered = (wrist - elbow)[1] > 0.6 * np.linalg.norm(wrist - elbow)
                fire = fire and hand != "fist" and not lowered
                if hand == "fist" and (self.charge > 0.02 or self.blast > 0):
                    self.vanish = VANISH_SECONDS
                    self.blast = min(self.blast, 0.2)   # cut a running blast short
            if (fire and self.charge >= MIN_CHARGE_TO_FIRE
                    and self.blast <= 0 and not busy):
                self.blast, charging = BLAST_SECONDS, False
            self.swing(dt)
        self.charging = charging
        if self.blast > 0:
            self.blast = max(0.0, self.blast - dt)
            self.charge = max(0.0, self.charge - dt / BLAST_SECONDS)
        elif self.vanish > 0:
            self.charge = max(0.0, self.charge - dt / VANISH_SECONDS)
        elif charging:
            self.charge = min(1.0, self.charge + dt / CHARGE_SECONDS)
        else:
            self.charge = max(0.0, self.charge - dt / 4)
        self.vanish = max(0.0, self.vanish - dt)

    def swing(self, dt):
        """Let the energy in the hand drag behind, but never fall out of it."""
        wrist, along, side, self.length = arm_axes(self.joints)

        def place_of(p):   # from "relative to the arm" back to the picture
            p = np.asarray(p)
            return wrist + (p[..., :1] * along + p[..., 1:] * side) * self.length

        self.hand = place_of(self.palm)
        self.tips = place_of(self.reading["tips"]) if self.fresh else None
        ahead = along
        if self.fresh:   # aim where the hand points, not only the forearm
            points = place_of(self.reading["knuckle"]) - place_of(self.reading["wrist"])
            ahead = along + points / (np.linalg.norm(points) + 1e-6)
            if np.linalg.norm(ahead) < 0.5:
                ahead = along
        self.old_orb = None if self.orb.value is None else self.orb.value.copy()
        place = self.orb.follow(self.hand, dt)
        away = place - self.hand
        far = np.linalg.norm(away)
        if far > self.length * 0.45:
            self.orb.value = self.hand + away * (self.length * 0.45 / far)
        if self.old_orb is None:
            self.old_orb = self.orb.value.copy()
        aim = self.aim.follow(ahead / np.linalg.norm(ahead), dt)
        self.direction = aim / (np.linalg.norm(aim) + 1e-6)


class Scene:
    """Draws everything as brightness first, then colours it and lights the room.

    energy: half-size brightness layer      sharp: full-size layer for thin lines
    fire, smoke: half-size layers that keep flowing from picture to picture
    """

    def __init__(self, height, width):
        self.height, self.width = height, width
        h, w = self.half = height // 2, width // 2
        self.fire = np.zeros((h, w), np.float32)
        self.smoke = np.zeros((h, w), np.float32)
        self.light = np.zeros((height // 8, width // 8), np.float32)
        self.grid = np.dstack(np.meshgrid(np.arange(w, dtype=np.float32),
                                          np.arange(h, dtype=np.float32)))
        self.noise, self.fine = make_noise(1), make_noise(2, 1.25)
        swirl = make_noise(3, 2.0)   # turn a texture into swirling movement
        self.flow = np.dstack([np.roll(swirl, -1, 0) - np.roll(swirl, 1, 0),
                               np.roll(swirl, 1, 1) - np.roll(swirl, -1, 1)])
        self.flow /= self.flow.std()
        y, x = np.mgrid[-1:1:1j * (height // 8), -1:1:1j * (width // 8)]
        self.vignette = (1 - 0.35 * np.clip(x * x + y * y - 0.4, 0, 1)).astype(np.float32)
        y, x = np.mgrid[-1:1:160j, -1:1:160j].astype(np.float32)
        self.ball_r = np.hypot(x, y)
        self.runes = self.make_runes()
        self.embers = np.zeros((0, 6))   # x, y, speed x, speed y, life, weight
        self.wind = np.zeros((h // 8, w // 8, 2), np.float32)   # air pushed by the arms
        self.palettes = {}

    @staticmethod
    def make_runes(size=320):
        """A ring of invented symbols, drawn once and then rotated."""
        rng = random.Random(7)
        ring = np.zeros((size, size), np.float32)
        middle = size / 2
        for radius in (0.56, 0.76):
            cv2.circle(ring, (size // 2, size // 2), int(middle * radius), 0.6, 1, cv2.LINE_AA)
        spots = [(x, y) for x in (-1, 0, 1) for y in (-1.4, 0, 1.4)]
        for i in range(18):
            turn = i * 2 * math.pi / 18
            out = np.array([math.cos(turn), math.sin(turn)])
            strokes = np.array(rng.sample(spots, 4), float) * middle * 0.045
            line = (middle + out * middle * 0.66 + strokes[:, :1] * (-out[1], out[0])
                    + strokes[:, 1:] * out)
            cv2.polylines(ring, [line.astype(np.int32)], False, 1.0, 2, cv2.LINE_AA)
        return cv2.GaussianBlur(ring, (0, 0), 0.8)

    def palette(self, color):
        """Brightness to colour: black, deep colour, full colour, white-hot."""
        if color not in self.palettes:
            t = np.linspace(0, 1, 256)[:, None]
            base = np.array(color)[None] / 255
            deep = base ** (1 + 1.2 * (1 - t))   # darker parts are richer
            hot = np.clip((t - 0.70) / 0.30, 0, 1) ** 1.8
            table = np.clip(t * 1.45, 0, 1) * deep * (1 - hot) + hot
            self.palettes[color] = (table * 255).clip(0, 255).astype(np.uint8)[:, None]
        return self.palettes[color]

    # ---- moving fire and smoke -------------------------------------------

    def begin(self, now, dt, pull=()):
        """Let the old fire and smoke drift, swirl and fade.

        pull: hands that suck everything in, when the powers vanish.
        """
        self.energy = np.zeros(self.half, np.float32)
        self.sharp = np.zeros((self.height, self.width), np.uint8)
        self.feed = np.zeros(self.half, np.float32)
        self.now, self.dt = now, dt
        if self.fire.max() > 0.01 or self.smoke.max() > 0.01:
            flow = sample(self.flow, self.half, 0.9, now * 25, now * 40)
            air = cv2.resize(self.wind, self.half[::-1], interpolation=cv2.INTER_LINEAR)
            suck = np.float32(0)
            for hand in pull:
                suck = suck + (self.grid - np.float32(hand / 2)) * np.float32(7 * dt / len(pull))
            back = self.grid + suck - flow * (30 * dt) - air * dt + np.float32([0, 62 * dt])
            self.fire = cv2.remap(self.fire, back, None, cv2.INTER_LINEAR)
            self.fire *= math.exp(-dt / (0.10 if pull else 0.30))
            back = self.grid + suck - flow * (20 * dt) - air * (0.7 * dt) + np.float32([0, 34 * dt])
            self.smoke = cv2.remap(self.smoke, back, None, cv2.INTER_LINEAR)
            self.smoke *= math.exp(-dt / (0.12 if pull else 1.3))
        self.wind = cv2.GaussianBlur(self.wind, (0, 0), 0.8) * math.exp(-dt / 0.35)
        live = self.embers
        if len(live):
            live[:, 2:4] *= math.exp(-dt * 2.2)
            live[:, 3] += live[:, 5] * dt   # light embers rise, heavy sparks fall
            live[:, 2:4] += np.random.normal(0, 260 * dt, (len(live), 2))
            live[:, :2] += live[:, 2:4] * dt
            if pull:   # sparks fly back to the nearest hand
                hands = np.array(pull)
                gap = hands[None] - live[:, None, :2]
                nearest = np.linalg.norm(gap, axis=2).argmin(1)
                live[:, 2:4] = gap[np.arange(len(live)), nearest] * 9
                live[:, 4] = np.minimum(live[:, 4], 0.25)
            live[:, 4] -= dt
            self.embers = live[live[:, 4] > 0][-140:]

    def burn(self, start, end, width, strength):
        """Feed the fire along a line."""
        cv2.line(self.feed, point(start / 2), point(end / 2), strength,
                 max(1, int(width / 2)), cv2.LINE_AA)

    def push_air(self, place, speed, radius):
        """A moving arm drags the air, which carries the fire and smoke along."""
        h, w = self.wind.shape[:2]
        y, x = np.ogrid[:h, :w]
        x0, y0 = place / 16
        near = np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * (radius / 16) ** 2 + 0.5))
        near = (near * min(1, self.dt * 14)).astype(np.float32)[:, :, None]
        self.wind += (np.float32(speed / 2 * 0.6) - self.wind) * near

    def add_embers(self, place, push, spread, count, weight=-70):
        new = np.empty((count, 6))
        new[:, 5] = weight
        new[:, :2] = place + np.random.normal(0, spread * 0.12, (count, 2))
        new[:, 2:4] = push + np.random.normal(0, spread, (count, 2))
        new[:, 4] = np.random.uniform(0.4, 1.3, count)
        self.embers = np.concatenate([self.embers, new])

    # ---- shapes made of energy -------------------------------------------

    def ball(self, center, radius, strength, speed=(0.0, 0.0)):
        """Boiling plasma: a hot middle with moving threads around it.

        A fast ball is stretched along its path, like motion blur on film.
        """
        fast = math.hypot(*speed)
        long = 1 + min(0.9, fast / (radius * 22 + 1e-6))
        size = max(8, int(radius * 2.6 * long))
        shape = (160, 160)
        a = sample(self.noise, shape, 0.8, self.now * 60, self.now * 35)
        b = sample(self.noise, shape, 0.9, -self.now * 50, self.now * 70 + 90)
        threads = np.clip(1 - np.abs(a - b) * 5, 0, 1) ** 3
        r = self.ball_r * (1 + 0.35 * (a - 0.5))
        fade = np.clip(1 - r, 0, 1) ** 1.6
        patch = (1.5 * np.exp(-(r * 4.6) ** 2) + 1.7 * threads * fade + 0.16 * fade) * strength
        c, sn = (speed[0] / fast, speed[1] / fast) if fast > 1 else (1.0, 0.0)
        a, b = radius * 2.6 * long / 160, radius * 2.6 / math.sqrt(long) / 160
        move = np.float32([[c * a, -sn * b, 0], [sn * a, c * b, 0]])
        move[:, 2] = size / 2 - move[:, :2] @ np.float32([80, 80])
        add_patch(self.energy, cv2.warpAffine(patch, move, (size, size)), center / 2)

    def beam(self, start, direction, length, width, strength):
        """A stream of plasma, rushing away from the hand."""
        long, tall = 320, 64
        v = np.linspace(-1, 1, tall, dtype=np.float32)[:, None]
        u = np.linspace(0, 1, long, dtype=np.float32)[None]
        n = sample(self.fine, (tall, long), 0.7, -self.now * 900, 0)
        m = sample(self.noise, (tall, long), 0.6, -self.now * 520, 80)
        v = v + (m - 0.5) * 0.35 * np.clip(u * 6, 0, 1)
        streaks = np.clip(1 - np.abs(n - m) * 4, 0, 1) ** 2
        body = 2.6 * np.exp(-(v / 0.10) ** 2) * (0.6 + 0.6 * n) \
            + np.exp(-(v / 0.40) ** 2) * (0.12 + 1.3 * streaks)
        body *= np.clip(u * 40, 0, 1) * np.clip((1 - u) * 12, 0, 1) * strength
        x, y = direction
        sx, sy = length / 2 / long, width / tall   # half-size layer
        sx0, sy0 = start / 2
        move = np.float32([[x * sx, -y * sy, sx0 + y * sy * tall / 2],
                           [y * sx, x * sy, sy0 - x * sy * tall / 2]])
        self.energy += cv2.warpAffine(body, move, self.half[::-1])

    def shield(self, frame, center, radius, strength):
        """A bubble of force that bends the picture behind it."""
        x1, y1 = np.maximum(center - radius, 0).astype(int)
        x2, y2 = np.minimum(center + radius, (self.width, self.height)).astype(int)
        if x2 - x1 > 8 and y2 - y1 > 8:
            gx, gy = np.meshgrid(np.arange(x1, x2, dtype=np.float32),
                                 np.arange(y1, y2, dtype=np.float32))
            dx, dy = gx - np.float32(center[0]), gy - np.float32(center[1])
            r = np.sqrt(dx * dx + dy * dy) / np.float32(radius)
            pull = np.where(r < 1, r ** 6, 0) * np.float32(-0.28 * strength)
            frame[y1:y2, x1:x2] = cv2.remap(frame, gx + dx * pull, gy + dy * pull,
                                            cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_REFLECT)
        shape = (160, 160)
        r = self.ball_r * 1.08
        inside = np.clip((1 - r) * 30, 0, 1)
        a = sample(self.noise, shape, 0.7, self.now * 18, self.now * 30)
        b = sample(self.noise, shape, 0.7, -self.now * 22, self.now * 12 + 70)
        veins = np.clip(1 - np.abs(a - b) * 7, 0, 1) ** 3
        rim = 1.5 * np.exp(-((r - 0.96) / 0.022) ** 2) * (0.5 + a)
        patch = rim + inside * (0.65 * np.minimum(r, 1) ** 5 + 0.28 * veins * r + 0.03)
        size = int(radius * 1.08)
        add_patch(self.energy, cv2.resize(patch * strength, (size, size)), center / 2)
        big = int(radius * 2)
        spin = cv2.getRotationMatrix2D((160, 160), self.now * 14, big / 320)
        spin[:, 2] += big / 2 - 160
        ring = cv2.warpAffine(self.runes, spin, (big, big))
        layer = np.zeros((self.height, self.width), np.float32)
        add_patch(layer, ring * (130 * strength), center)
        self.sharp = cv2.max(self.sharp, cv2.convertScaleAbs(layer))

    # ---- put it all together ---------------------------------------------

    def finish(self, frame, color, power, fog_power, shake):
        now = self.now
        # flames: the feed is broken up by noise, so it burns unevenly
        rough = sample(self.fine, self.half, 1.1, 0, now * 170)
        self.fire = np.maximum(self.fire, self.feed * (0.05 + 1.25 * rough))
        self.smoke += self.fire * (0.9 * self.dt)
        self.energy += self.fire * (0.12 + 1.15 * rough ** 1.5)
        for x, y, vx, vy, life, _ in self.embers:
            cv2.line(self.sharp, point((x, y)), point((x - vx * 0.022, y - vy * 0.022)),
                     int(230 * min(1, life * 1.6)), 1, cv2.LINE_AA)

        glow = 1 - cv2.exp(self.energy * -0.95)   # bright parts roll off softly
        w8, h8 = self.width // 8, self.height // 8
        near = cv2.resize(glow, (self.width // 4, self.height // 4), interpolation=cv2.INTER_AREA)
        far = cv2.resize(near, (w8, h8), interpolation=cv2.INTER_AREA)
        near = cv2.GaussianBlur(near, (0, 0), 2.5)
        wide = cv2.GaussianBlur(far, (0, 0), 7) + 0.8 * cv2.GaussianBlur(far, (0, 0), 20)
        # the light on the room changes smoothly, which also softens the flicker
        self.light += (wide - self.light) * min(1, self.dt * 9)

        # mist: two cloud layers sliding over each other, lit by the energy
        a = sample(self.noise, (h8, w8), 2.0, now * 7, now * 3)
        b = sample(self.noise, (h8, w8), 2.9, -now * 9, now * 5 + 60)
        height = np.linspace(0, 1, h8, dtype=np.float32)[:, None]
        thick = 0.25 + 0.9 * height ** 2 + 0.8 * fog_power * (1 - height) ** 2
        mist = np.clip(a * b * 2.4 - 0.35, 0, 1) * thick * (0.10 + 1.1 * self.light) * power
        soft = cv2.resize(mist + 0.26 * wide, self.half[::-1], interpolation=cv2.INTER_CUBIC)
        soft += 0.16 * cv2.resize(near, self.half[::-1]) + 0.22 * self.smoke
        total = cv2.resize(cv2.convertScaleAbs(np.maximum(glow + soft, 0), alpha=255),
                           (self.width, self.height))
        total = cv2.add(total, self.sharp)

        # relight the room: darker overall, coloured light near the energy
        ambient = 1 - 0.62 * power
        tint = np.array(color, np.float32) / 255 * 0.85 + 0.15
        gain = (ambient * (1 - power + power * self.vignette))[:, :, None] \
            + self.light[:, :, None] * (2.3 * tint)
        gain = cv2.resize(cv2.convertScaleAbs(gain, alpha=85), (self.width, self.height),
                          interpolation=cv2.INTER_LINEAR)
        frame = cv2.multiply(frame, gain, scale=1 / 85)
        light = cv2.applyColorMap(total, self.palette(color))
        frame = cv2.bitwise_not(cv2.multiply(cv2.bitwise_not(frame),
                                             cv2.bitwise_not(light), scale=1 / 255))
        if np.abs(shake).max() > 0.3:   # shake is how far to move the camera: (x, y)
            move = np.float32([[1, 0, shake[0]], [0, 1, shake[1]]])
            frame = cv2.warpAffine(frame, move, (self.width, self.height),
                                   borderMode=cv2.BORDER_REFLECT)
        return frame


class Magic:
    """The two powers that need both arms: shield and storm."""

    def __init__(self):
        self.shield = self.storm = 0.0   # strength, 0 to 1
        self.center, self.size = np.zeros(2), 1.0
        self.hands = None
        self.strikes = Strikes()
        self.scene = None
        self.bubble = Spring(15, 0.45)     # shield size: pops open and settles
        self.middle = Spring(17, 0.7)      # shield position

    def pose(self, arms):
        """Which two-arm pose is this: "shield", "storm" or None?"""
        left, right = arms["left"].joints, arms["right"].joints
        if left is None or right is None:
            return None
        wide = np.linalg.norm(left[0] - right[0]) + 1e-6
        self.center, self.size = (left[0] + right[0]) / 2 + (0, wide * 0.45), wide
        self.hands = [a[2] + (a[2] - a[1]) * 0.3 for a in (left, right)]
        if all(a[2][1] < a[0][1] - wide * 0.5 and elbow_angle(*a) > 120
               for a in (left, right)):
            return "storm"
        # crossed: the left hand is on the right hand's side, and close to it
        crossed = (left[0][0] - right[0][0]) * (left[2][0] - right[2][0]) < 0
        if crossed and np.linalg.norm(left[2] - right[2]) < wide * 1.2:
            return "shield"
        return None

    def update(self, arms, dt):
        pose = self.pose(arms)
        # two fists end the storm; the shield does not care about fists
        if pose == "storm" and all(arm.state() == "fist" for arm in arms.values()):
            if self.storm > 0.02:
                for arm in arms.values():
                    arm.vanish = VANISH_SECONDS
            pose = None
        for name in ("shield", "storm"):
            step = dt / 0.5 if pose == name else -dt / (0.25 if name == "storm" else 0.6)
            setattr(self, name, min(1.0, max(0.0, getattr(self, name) + step)))
        if self.shield <= 0:   # start again from small, in the right place
            self.bubble.value, self.middle.value = None, None
        else:
            if self.bubble.value is None:
                self.bubble.follow(0.3, 0)
            self.bubble.follow(1.0 if pose == "shield" else 0.75, dt)
            self.middle.follow(self.center, dt)
        return pose


def stir(scene, arm):
    """Let the whole forearm push the air around it."""
    if arm.joints is None:
        return
    _, elbow, wrist = arm.joints
    for share in (0.3, 0.65, 1.0):
        speed = arm.speed[1] * (1 - share) + arm.speed[2] * share
        scene.push_air(elbow + (arm.hand - elbow) * share, speed, arm.length * 0.45)


def draw_arm(scene, arm, now, dt):
    """Charging energy, or the blast, for one arm. Returns the camera kick."""
    if arm.joints is None or arm.charge <= 0.02 and arm.blast <= 0:
        return np.zeros(2)
    shoulder, elbow, wrist = arm.joints
    length, hand, direction = arm.length, arm.hand, arm.direction
    forearm, orb, moving = wrist - elbow, arm.orb.value, arm.orb.rate
    power = max(ease(arm.charge), 0.7 if arm.blast > 0 else 0)
    done = 1 - arm.blast / BLAST_SECONDS if arm.blast > 0 else 0.0
    scene.burn(elbow + forearm * (1 - power) * 0.6, hand, length * 0.24 * power, 0.75 * power)
    if power > 0.6:
        scene.burn(shoulder, elbow, length * 0.12 * power, 0.35 * power)
    # fire along the path the energy took, so fast swings leave a ribbon
    scene.burn(arm.old_orb, orb, length * 0.26 * power,
               power * min(1, np.linalg.norm(moving) / (length * 4)))
    pulse = 1 + 0.06 * math.sin(now * 11) + 0.04 * math.sin(now * 27)
    if arm.blast > 0:   # squeezed just before the shot, swollen just after it
        pulse *= 1 - 0.45 * ease(done / 0.1) + 0.75 * ease((done - 0.1) / 0.08) * (1 - done)
    scene.ball(orb, length * (0.25 + 0.42 * power) * pulse, power, moving)
    turn = now * 6 + 2 * math.sin(now * 2.3)
    loose = np.array([math.cos(turn), math.sin(turn)]) * length * 0.5 * power
    ends = [(elbow, orb), (orb, orb + loose)]
    if arm.tips is not None and arm.grip > 0.5:   # sparks jump to open fingers
        ends = ends[:1] + [(orb, tip) for tip in arm.tips]
    arm.tendrils.update(dt, ends, 0.13 / (0.4 + power), 0.2, 2)
    arm.tendrils.draw(scene, 0.35 + 0.6 * power, 1)
    if random.random() < dt * (40 * power + np.linalg.norm(moving) / length * 5):
        scene.add_embers(orb, moving * 0.7, length * 0.9, 2)
    if arm.blast <= 0 or done < 0.1:
        return np.zeros(2)
    fired = (done - 0.1) / 0.9
    strength = min(1, fired * 14) * (1 - ease((fired - 0.6) / 0.4))
    reach = 2 * (scene.width + scene.height) * min(1, 0.1 + fired * 6)
    leave = ease((fired - 0.6) / 0.4) ** 2   # the tail of the beam flies off
    start = hand + direction * (leave * scene.width * 0.8)
    thick = length * 0.95 * (0.35 + 0.65 * strength) * (1 + 0.6 * math.exp(-fired * 14))
    scene.beam(start, direction, reach, thick, strength)
    scene.burn(start, start + direction * length * 2.5, length * 0.25, 0.5 * strength)
    scene.push_air(hand + direction * length, direction * length * 14 * strength, length * 0.8)
    if strength > 0.3:
        scene.add_embers(hand, direction * length * 6, length * 2.2, 3)
        scene.add_embers(hand, direction * length * 4, length * 2.6, 2, weight=650)
    # the shot pushes the camera back, then it trembles
    tremble = np.array([math.sin(now * 61) + math.sin(now * 43 + 1),
                        math.sin(now * 53 + 2) + math.sin(now * 71)])
    return -direction * 14 * math.exp(-fired * 11) + tremble * 2.2 * strength * (1 - fired)


def render(frame, arms, magic, found, color, now, dt, hands=None):
    """Update all the powers and add their light to the picture."""
    height, width = frame.shape[:2]
    if magic.scene is None:
        magic.scene = Scene(height, width)
    scene = magic.scene
    busy = magic.shield > 0.1 or magic.storm > 0.1
    for side, arm in arms.items():
        arm.update(found.get(side), found.get("time", now), now, dt, busy,
                   (hands or {}).get(side), hands is not None)
    magic.update(arms, dt)
    storm, shield = ease(magic.storm), ease(magic.shield)
    power = max([storm, shield * 0.75]
                + [max(ease(a.charge), 0.85 if a.blast > 0 else 0) for a in arms.values()])
    if power > 0.02 or scene.fire.max() > 0.02 or scene.light.max() > 0.02:
        # pull everything in only when no other power is still running
        active = [a for a in arms.values() if a.joints is not None]
        alone = all(a.vanish > 0 or a.charge < 0.02 and a.blast <= 0 for a in active)
        scene.begin(now, dt, [a.hand for a in active if a.vanish > 0] if alone else ())
        for arm in arms.values():
            stir(scene, arm)
        shake = sum(draw_arm(scene, arm, now, dt) for arm in arms.values())
        seen = [arm for arm in arms.values() if arm.joints is not None]
        if storm > 0.02 and len(seen) == 2:
            orbs = [arm.orb.value for arm in seen]
            pairs = [(np.array([orb[0] + magic.size * (1.1 * math.sin(now * speed + i * 2)
                                                       + 0.5 * math.sin(now * 2.9 + i)),
                                -20.0]), orb)
                     for i, (orb, speed) in enumerate(zip(orbs * 2, (0.9, 1.1, 1.4, 0.7)))]
            magic.strikes.update(dt, pairs + [tuple(orbs)], 0.07)
            magic.strikes.draw(scene, storm ** 2)
            for arm in seen:
                orb = arm.orb.value
                if arm.tips is not None and arm.grip > 0.5:
                    arm.tendrils.update(dt, [(orb, tip) for tip in arm.tips], 0.08, 0.2, 1)
                    arm.tendrils.draw(scene, 0.8 * storm, 1)
                scene.ball(orb, magic.size * 0.42 * storm, storm, arm.orb.rate)
                scene.burn(arm.joints[1], orb, magic.size * 0.12, 0.45 * storm)
                scene.burn(arm.old_orb, orb, magic.size * 0.16, 0.6 * storm)
                if random.random() < dt * 25:
                    scene.add_embers(orb, arm.orb.rate * 0.7, magic.size, 2)
            shake = shake + storm * np.array([math.sin(now * 31), math.sin(now * 37 + 1)])
        if shield > 0.02:
            scene.shield(frame, magic.middle.value,
                         max(12, magic.size * 1.75 * float(magic.bubble.value)), shield)
        frame = scene.finish(frame, color, power, storm, shake)
    return frame


def draw_bar(frame, arms, color):
    height = frame.shape[0]
    charge = max(a.charge for a in arms.values())
    if charge > 0.02:   # thin charge bar; the mark shows when you can fire
        x, y = 20, height - 20
        cv2.line(frame, (x, y), (x + 160, y), (70, 70, 70), 2)
        cv2.line(frame, (x, y), (x + int(160 * charge), y), color, 2)
        cv2.line(frame, (x + 80, y - 5), (x + 80, y + 5), (220, 220, 220), 1)


# ---- sound ---------------------------------------------------------------

def load_sound(path):
    """Read a 16-bit WAV file. If it is missing, that sound is just silent."""
    try:
        with wave.open(str(path), "rb") as file:
            if file.getsampwidth() != 2 or file.getframerate() != RATE:
                raise ValueError(f"it must be 16-bit and {RATE} Hz")
            data = np.frombuffer(file.readframes(file.getnframes()), "<i2")
            data = data.reshape(-1, file.getnchannels()).mean(1) / 32768
        if len(data) == 0:
            raise ValueError("it is empty")
        return data.astype(np.float32)
    except (OSError, EOFError, ValueError, wave.Error) as problem:
        print(f"No shield sound: put {path.name} next to this script ({problem})")
        return np.zeros(RATE, np.float32)


def make_sounds():
    """Build every sound from sine waves and filtered noise."""
    rng = np.random.default_rng(11)

    def seconds(length):
        return np.arange(int(RATE * length)) / RATE

    def noise(length, low, high):
        """Noise that only keeps pitches between low and high. Loops cleanly."""
        n = int(RATE * length)
        wave_ = np.fft.rfft(rng.standard_normal(n))
        pitch = np.fft.rfftfreq(n, 1 / RATE)
        wave_ *= 1 / (1 + (low / np.maximum(pitch, 1)) ** 4) / (1 + (pitch / high) ** 4)
        out = np.fft.irfft(wave_, n)
        return out / np.abs(out).max()

    def slide(t, start, end, speed):
        """A tone whose pitch falls (or rises) from start to end."""
        pitch = end + (start - end) * np.exp(-t * speed)
        return np.sin(2 * np.pi * np.cumsum(pitch) / RATE)

    def finish(x, level=1.0):
        x = x / (np.abs(x).max() + 1e-9) * level
        fade = min(len(x), int(RATE * 0.02))
        x[-fade:] *= np.linspace(1, 0, fade)   # no click at the end
        return x.astype(np.float32)

    sounds = {}
    # loops: whole numbers of waves fit in 4 seconds, so there is no jump
    t = seconds(4)
    hum = sum(a * np.sin(2 * np.pi * f * t + p) for f, a, p in
              ((55, 1, 0), (55.5, 0.8, 1), (110, 0.5, 2), (165.25, 0.3, 0), (220.5, 0.16, 1)))
    hum = np.tanh(hum * 1.2) * (1 + 0.25 * np.sin(2 * np.pi * 7 * t))
    sounds["hum"] = (hum / np.abs(hum).max() + 0.25 * noise(4, 200, 900)).astype(np.float32)
    sparks = np.zeros(len(t))
    spots = rng.integers(0, len(t), 150)
    sparks[spots] = rng.uniform(0.2, 1, 150) ** 2 * rng.choice([-1, 1], 150)
    tail = np.exp(-t * 260) * rng.standard_normal(len(t))
    crackle = np.fft.irfft(np.fft.rfft(sparks) * np.fft.rfft(tail), len(t))
    sounds["crackle"] = (crackle / np.abs(crackle).max()).astype(np.float32)
    sounds["wind"] = noise(4, 250, 1100).astype(np.float32)
    rumble = noise(4, 25, 130) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.5 * t))
    sounds["rumble"] = rumble.astype(np.float32)

    # blast: a short breath in (the energy squeezes), then the boom and the roar
    t = seconds(1.8)
    boom = slide(t, 170, 34, 9) * np.exp(-t * 3.2)
    crack = noise(1.8, 900, 9000) * np.exp(-t * 28)
    roar = noise(1.8, 90, 1500) * np.exp(-t * 2.6) * np.minimum(1, t * 30)
    hit = np.tanh(2.2 * boom + 1.3 * crack + 1.1 * roar)
    breath = noise(0.09, 500, 4000) * np.linspace(0, 0.35, int(RATE * 0.09)) ** 1.5
    sounds["blast"] = finish(np.concatenate([breath, hit]))
    # thunder: a sharp crack, then uneven rolling; three versions
    for i in range(3):
        t = seconds(2.8)
        rolls = np.zeros(len(t))
        for at in np.concatenate([[0.03], rng.uniform(0.15, 1.5, 5)]):
            rolls += rng.uniform(0.4, 1) * np.where(t > at, np.exp(-(t - at) * 3.0), 0) \
                * np.clip((t - at) * 25, 0, 1)
        crack = noise(2.8, 700, 8000) * np.exp(-t * rng.uniform(14, 24))
        sounds[f"thunder{i}"] = finish(np.tanh(1.6 * crack + 1.8 * noise(2.8, 28, 260) * rolls), 0.9)
    sounds["field"] = load_sound(SHIELD_FILE)
    return sounds


class Sounds:
    """Mixes all the sounds and follows what the powers are doing."""

    LOOPS = ("hum", "crackle", "wind", "rumble", "field")

    def __init__(self):
        self.bank = make_sounds()
        self.level = {name: 0.0 for name in self.LOOPS}     # how loud now
        self.wanted = {name: 0.0 for name in self.LOOPS}    # how loud it should become
        self.place = {name: 0.0 for name in self.LOOPS}
        self.speed, self.pan = 1.0, 0.5   # pitch of the hum; 0 = left, 1 = right
        self.playing = []                 # [sound, position, loudness, pan, fade]
        self.starting = queue.SimpleQueue()
        self.hush = False                 # a fist cuts off booms and thunder
        self.muted = False
        self.taping, self.tape = False, []
        self.before = {}
        self.next_thunder = 0.0
        self.stream = None

    def open(self):
        """Start the speakers. Returns False if there is no working sound."""
        if sounddevice is None:
            print("Sound is off. To turn it on: pip install sounddevice")
            return False
        try:
            self.stream = sounddevice.OutputStream(
                samplerate=RATE, channels=2, dtype="float32", latency="low",
                callback=lambda out, count, *_: out.__setitem__(slice(None), self.mix(count)))
            self.stream.start()
            return True
        except Exception as problem:   # no speakers, or in use by another program
            print(f"Sound is off: {problem}")
            self.stream = None
            return False

    def close(self):
        if self.stream:
            self.stream.close()

    def mix(self, count):
        """Called by the sound card whenever it needs the next few milliseconds."""
        out = np.zeros((count, 2), np.float32)

        def add(piece, loud, pan):
            # equal-power panning: the same loudness wherever the hand is
            out[:len(piece), 0] += piece * loud * math.cos(pan * math.pi / 2)
            out[:len(piece), 1] += piece * loud * math.sin(pan * math.pi / 2)

        for name in self.LOOPS:
            old, new = self.level[name], self.wanted[name]
            new = old + (new - old) * min(1.0, count / RATE * 14)
            self.level[name] = new
            if max(old, new) < 0.001:
                continue
            sound = self.bank[name]
            step = self.speed if name in ("hum", "wind") else 1.0
            spots = self.place[name] + np.arange(count) * step
            self.place[name] = float((spots[-1] + step) % len(sound))
            low = spots.astype(np.int64)
            part = (spots - low).astype(np.float32)
            piece = sound[low % len(sound)] * (1 - part) + sound[(low + 1) % len(sound)] * part
            pan = 0.5 if name in ("rumble", "field") else self.pan
            add(piece * np.linspace(old, new, count, dtype=np.float32), 1.0, pan)
        while not self.starting.empty():
            self.playing.append(self.starting.get())
        if self.hush:
            self.hush = False
            for voice in self.playing:
                voice[4] = True
        still = []
        for voice in self.playing:
            sound, at, loud, pan, fading = voice
            piece = sound[at:at + count]
            if fading:   # die away within this short piece
                piece = piece * np.linspace(1, 0, count, dtype=np.float32)[:len(piece)]
            add(piece, loud, pan)
            voice[1] = at + count
            if voice[1] < len(sound) and not fading:
                still.append(voice)
        self.playing = still
        out = np.tanh(out * 1.1) * (0.0 if self.muted else VOLUME)   # never harsh or too loud
        if self.taping:
            self.tape.append(out.copy())
        return out

    def play(self, name, loud=1.0, pan=0.5):
        self.starting.put([self.bank[name], 0, loud, pan, False])

    def follow(self, arms, magic, now, width):
        """Look at the powers and decide what should be heard."""
        wanted = dict.fromkeys(self.LOOPS, 0.0)
        speed, pans, vanished = 1.0, [], False
        for side, arm in arms.items():
            before = self.before.get(side, (0.0, 0.0))
            pan = 0.5
            if arm.joints is not None:
                pan = min(0.9, max(0.1, float(arm.hand[0]) / width))
            if arm.blast > 0 and before[0] <= 0:
                self.play("blast", 1.0, 0.5 + (pan - 0.5) * 0.6)
            vanished |= arm.vanish > 0 and before[1] <= 0
            self.before[side] = (arm.blast, arm.vanish)
            power = ease(arm.charge) if arm.joints is not None else 0.0
            if power > 0.02:
                fast = np.linalg.norm(arm.orb.rate) / (arm.length * 12)
                wanted["hum"] = max(wanted["hum"], 0.12 + 0.34 * power)
                wanted["crackle"] = max(wanted["crackle"], 0.30 * power)
                wanted["wind"] = max(wanted["wind"], min(0.6, float(fast) * 0.7) * power)
                speed = max(speed, 0.85 + 0.75 * power)
                pans.append(pan)
        shield, storm = ease(magic.shield), ease(magic.storm)
        if shield > 0.02:   # heard exactly as long as the shield can be seen
            wanted["field"] = SHIELD_VOLUME * min(1.0, shield * 1.5)
            if self.before.get("shield", 0) <= 0.02:
                self.place["field"] = 0.0   # start from the beginning each time
        if storm > 0.02:
            wanted["rumble"] = 0.55 * storm
            wanted["crackle"] = max(wanted["crackle"], 0.40 * storm)
            wanted["wind"] = max(wanted["wind"], 0.16 * storm)
            if storm > 0.3 and now >= self.next_thunder:
                self.play(f"thunder{random.randrange(3)}", 0.75 * storm, random.uniform(0.25, 0.75))
                self.next_thunder = now + random.uniform(0.6, 1.7)
        self.before["shield"] = shield
        if vanished:
            self.hush = True
        if any(arm.vanish > 0 for arm in arms.values()) and not pans:
            wanted = dict.fromkeys(self.LOOPS, 0.0)
        self.wanted, self.speed = wanted, self.speed + (speed - self.speed) * 0.2
        self.pan += ((sum(pans) / len(pans) if pans else 0.5) - self.pan) * 0.2

    def start_tape(self):
        self.tape, self.taping = [], self.stream is not None

    def stop_tape(self):
        """Returns the recorded sound, or None."""
        self.taping = False
        return np.concatenate(self.tape) if self.tape else None


# ---- recording -----------------------------------------------------------

def find_ffmpeg():
    if imageio_ffmpeg:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except RuntimeError:
            pass
    return shutil.which("ffmpeg")


class Clip(threading.Thread):
    """Saves one video in the background, so recording does not slow the effect."""

    def __init__(self, size, now):
        super().__init__()   # not a daemon: the file must be finished properly
        CLIP_FOLDER.mkdir(parents=True, exist_ok=True)
        self.path = CLIP_FOLDER / time.strftime("powers %Y-%m-%d %H-%M-%S.mp4")
        self.start_time, self.written = now, 0
        self.sound = None
        self.waiting = queue.Queue(maxsize=90)
        self.writer = self.open_writer(size)

    def open_writer(self, size):
        """H.264 plays almost everywhere, so try it first; mp4v is the backup."""
        choices = [(cv2.CAP_ANY, "mp4v")]
        if sys.platform == "win32":
            choices.insert(0, (cv2.CAP_MSMF, "H264"))
        for system, code in choices:
            writer = cv2.VideoWriter(str(self.path), system,
                                     cv2.VideoWriter_fourcc(*code), CLIP_FPS, size)
            if writer.isOpened():
                return writer
        raise OSError(f"Could not create a video in {CLIP_FOLDER}")

    def add(self, frame, now):
        """Repeat or skip pictures so the clip plays at real speed."""
        due = int((now - self.start_time) * CLIP_FPS) + 1
        copies = due - self.written
        if copies > 0:
            try:
                self.waiting.put_nowait((frame.copy(), copies))
                self.written = due
            except queue.Full:
                pass   # the disk is slow: the next picture fills the gap

    def run(self):
        while True:
            job = self.waiting.get()
            if job is None:
                break
            for _ in range(job[1]):
                self.writer.write(job[0])
        self.writer.release()
        if self.sound is not None:
            self.add_sound()
        print(f"Saved: {self.path}")

    def add_sound(self):
        """Join the picture and the sound into one file that phones can play."""
        wav = self.path.with_suffix(".wav")
        with wave.open(str(wav), "wb") as file:
            file.setnchannels(2)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes((self.sound * 32000).astype("<i2").tobytes())
        ffmpeg = find_ffmpeg()
        if ffmpeg is None:
            print("The sound is in its own .wav file. To get it inside the video: "
                  "pip install imageio-ffmpeg")
            return
        joined = self.path.with_name(self.path.stem + " joined.mp4")
        done = subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(self.path), "-i", str(wav),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(joined)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if done.returncode == 0:
            joined.replace(self.path)
            wav.unlink()
        else:   # keep both files, so nothing is lost
            joined.unlink(missing_ok=True)
            print("Could not join the sound; it is in its own .wav file.", done.stderr[-300:])

    def stop(self, sound=None):
        """Finish in the background; the powers keep running meanwhile."""
        self.sound = sound
        self.waiting.put(None)


class Recorder:
    """The r key: countdown, record, stop."""

    def __init__(self, sounds):
        self.sounds = sounds
        self.clip = None
        self.saving = None     # the clip that is being finished
        self.begin_at = None   # when the countdown ends
        self.note, self.note_until = "", 0.0

    def press(self, now):
        if self.clip:
            self.stop()
        elif self.begin_at:
            self.begin_at = None   # pressed again during the countdown: cancel
        elif self.saving is None:
            self.begin_at = now + COUNTDOWN

    def stop(self):
        if self.clip:
            self.clip.stop(self.sounds.stop_tape())
            self.saving, self.clip = self.clip, None

    def close(self):
        """Before the program ends: finish the clip that is still open."""
        self.stop()
        if self.saving:
            print("Saving your clip...")
            self.saving.join()

    def add(self, frame, now):
        if self.saving and not self.saving.is_alive():
            self.saving = None
            self.note, self.note_until = "Saved in Videos / Dark powers", now + 4
        if self.begin_at and now >= self.begin_at:
            self.begin_at = None
            try:
                self.clip = Clip((frame.shape[1], frame.shape[0]), now)
                self.clip.start()
                self.sounds.start_tape()
            except OSError as problem:
                print(problem)
                self.note, self.note_until = "Could not record: see the terminal", now + 6
        if self.clip:
            self.clip.add(frame, now)
            if now - self.clip.start_time >= CLIP_MAX_SECONDS:
                self.stop()

    def draw(self, frame, now):
        """Shown on your screen only, never in the saved clip."""
        height, width = frame.shape[:2]
        note = "Saving..." if self.saving else self.note if now < self.note_until else ""
        if self.begin_at:
            number = str(math.ceil(self.begin_at - now))
            cv2.putText(frame, number, (width // 2 - 45, height // 2 + 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 5, (255, 255, 255), 10, cv2.LINE_AA)
        elif self.clip:
            seconds = int(now - self.clip.start_time)
            cv2.circle(frame, (width - 95, 18), 7, (40, 40, 255), -1, cv2.LINE_AA)
            cv2.putText(frame, f"{seconds // 60}:{seconds % 60:02d}", (width - 80, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        elif note:
            cv2.putText(frame, note, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)


WINDOW = "Dark Powers"


def open_window():
    """A window you can resize, brought to the front."""
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
                    | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 720)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 0)   # to the front, but not stuck there


def window_closed():
    """Was the X of the window clicked?"""
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:   # some versions complain when the window is already gone
        return True


def main():
    global VOLUME, SHIELD_VOLUME
    parser = argparse.ArgumentParser(description="Dark sorcerer powers.")
    parser.add_argument("--camera", type=int, default=0,
                        help="camera number; try 1 if 0 does not work")
    parser.add_argument("--color", choices=list(COLORS), default="1",
                        help="1 green, 2 red, 3 purple, 4 blue")
    parser.add_argument("--volume", type=float, default=VOLUME, help="0 to 1")
    parser.add_argument("--shield-volume", type=float, default=SHIELD_VOLUME, help="0 to 2")
    parser.add_argument("--hide-status", action="store_true",
                        help="hide the speed and hand text in the corner")
    args = parser.parse_args()
    VOLUME = min(1.0, max(0.0, args.volume))
    SHIELD_VOLUME = min(2.0, max(0.0, args.shield_volume))
    model = YOLO(MODEL)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit("Could not open the webcam. Close other apps using it, "
                         "or choose another camera number.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always show the newest picture
    tracker = Tracker(model)
    tracker.start()
    hand_model = open_hand_model()
    fingers = HandTracker(hand_model) if hand_model else None
    if fingers:
        fingers.start()
    arms = {side: Arm() for side in ARMS}
    sounds = Sounds()
    sounds.open()
    magic, recorder = Magic(), Recorder(sounds)
    color, last = COLORS[args.color], time.monotonic()
    frames, checked, since, speed = 0, 0, last, ""
    full_screen = False
    open_window()
    print("READY", flush=True)   # the app waits for this word
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("The webcam stopped sending pictures.")
                break
            frame = cv2.flip(frame, 1)  # like a mirror
            now = time.monotonic()
            dt, last = min(now - last, 0.2), now
            clean = frame
            tracker.frame = (clean, now)
            frame = render(frame.copy(), arms, magic, tracker.found, color, now, dt,
                           fingers.found if fingers else None)
            sounds.follow(arms, magic, now, frame.shape[1])
            if fingers:   # joints now fit this picture, so use both together
                fingers.job = (clean, {side: arm.joints.copy() for side, arm in arms.items()
                                       if arm.joints is not None}, now)
            recorder.add(frame, now)   # before the text and bar are drawn
            draw_bar(frame, arms, color)
            recorder.draw(frame, now)
            frames += 1
            if now - since >= 1:
                speed = (f"video {frames / (now - since):.0f}/s  "
                         f"AI {(tracker.count - checked) / (now - since):.0f}/s")
                frames, checked, since = 0, tracker.count, now
            state = "  hands: " + ", ".join(a.state() for a in arms.values()) if fingers else ""
            if not args.hide_status:
                cv2.putText(frame, speed + state, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, frame)
            key = chr(cv2.waitKey(1) & 0xFF)
            if key == "q" or window_closed():
                break   # q, or the X of the window
            if key == "f":
                full_screen = not full_screen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if full_screen
                                      else cv2.WINDOW_NORMAL)
            if key == "m":
                sounds.muted = not sounds.muted
            if key == "r":
                recorder.press(now)
            color = COLORS.get(key, color)
    finally:
        recorder.close()
        sounds.close()
        tracker.running = False
        tracker.join(timeout=2)
        if fingers:
            fingers.running = False
            fingers.join(timeout=2)
            hand_model.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()