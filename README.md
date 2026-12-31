# Dark Powers ⚡

Turn your webcam into a source of dark sorcery. Dark Powers tracks your arms and fingers and draws fire, smoke, lightning, and shields live, on an ordinary laptop.

> ⚠️ **Warning: flashing lights.** Do not use this around anyone who is sensitive to them.

<!-- Add a short GIF or screenshot here -->

## Moves

| Power | What to do |
|---|---|
| Charge | Bend your elbow with your hand up and open |
| Blast | Push your open hand out until your arm is straight |
| Vanish | Make a fist (two fists end the storm) |
| Shield | Cross your forearms in front of your chest |
| Storm | Raise both arms high |

Stand back so the camera sees both shoulders, elbows, and hands.

## Setup

You need Python and a webcam.

```
pip install -r requirements.txt
```

Keep `dark_powers_app.py`, `dark_powers.py`, `force_field.wav`, and `dark_powers.ico` in the same folder. The AI models download on the first run, so you need internet that time.

### Using an NVIDIA GPU (optional)

The app uses an NVIDIA GPU if PyTorch can see one, and the CPU otherwise. To check:

```
python -c "import torch; print(torch.cuda.is_available())"
```

If this prints `False` and you have an NVIDIA card, install a CUDA build using the selector at [pytorch.org](https://pytorch.org/get-started/locally/).

## Run

With the app window:

```
python dark_powers_app.py
```

Or directly:

```
python dark_powers.py --color 3 --volume 0.6
```

| Option | Meaning |
|---|---|
| `--camera` | Camera number; try 1 if 0 does not work |
| `--color` | 1 green, 2 red, 3 purple, 4 blue |
| `--volume` | 0 to 1 |
| `--shield-volume` | 0 to 2 |
| `--hide-status` | Hide the speed and hand text in the corner |

## Keys

| Key | Action |
|---|---|
| `1` to `4` | Change color |
| `r` | Record after a 3-second countdown; press again to stop and save |
| `m` | Sound on or off |
| `f` | Full screen |
| `q` | Quit |

Clips are saved in `Videos/Dark powers` in your home folder.

## How it works

- **YOLOv8 pose** finds the shoulders, elbows, and wrists.
- **MediaPipe** reads the fingers to tell a fist from an open hand.
- **OpenCV and NumPy** draw every effect live.
- **Sounds** are all synthesized from sine waves and noise. The shield sound is stored in `force_field.wav`; the rest are made when the app starts.

## How it stays light

- It uses the smallest YOLOv8 pose model, on the GPU when there is one.
- Body tracking is capped at 30 checks a second on a GPU and 15 on a CPU. Finger tracking is capped at 15.
- Tracking runs in background threads, so the video does not wait for the AI.
- Arm movement is predicted between AI results, which hides the delay.
- Fire, smoke, and glow are drawn at a lower resolution, then scaled up.
