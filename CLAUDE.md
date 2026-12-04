# CLAUDE.md

Guidance for Claude Code when working in this repository. The README is the full reference
for the GNU/Linux setup and for every control of the interface. This file covers what you
need to run and change the code safely.

## What this is

PoseFly is a webcam inference demo based on the PoseFly research paper (the PDF in the
repository root), which is about optical camera communication between drones. The demo
detects a drone in the camera image and then estimates its angle, distance, LED ID and speed
with YOLO models (Ultralytics).

One Python backend in `PoseFly Desktop App/PoseFly.WinForms/PyBackend/` has two front ends:

- `posefly_gui.py`, the Python/Tk desktop interface. This is the one used on GNU/Linux.
- A C# WinForms app (`net8.0-windows`), which starts `posefly_server.py` and talks to it over
  a local TCP socket on port 8765. It is Windows-only.

## Commands

Run everything from the repository root. Python 3.10 or newer is required.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r \
  "PoseFly Desktop App/PoseFly.WinForms/PyBackend/requirements-lock.txt"
./"PoseFly Desktop App/PoseFly.WinForms/PyBackend/RUN_POSEFLY_LINUX.sh"   # opens the Tk app
cc -O2 -Wall -Wextra -Werror linux/launcher.c -o PoseFly    # rebuilds the clickable launcher
```

- `requirements-lock.txt` was made with `pip freeze` on Linux x86_64 with Python 3.14 and
  PyTorch 2.12.0 built for CUDA 13.0. On another system, install the `requirements.txt` next
  to it instead. It asks for Ultralytics 8.4.56 or newer, which the YOLO26 checkpoints need.
- Tkinter comes from the operating system, not from pip (the README lists the packages).
- `RUN_POSEFLY_LINUX.sh` picks its Python in this order: `POSEFLY_PYTHON`, an activated
  virtual environment, `.venv` in the repository root, then `python3`. It needs a graphical
  session (`DISPLAY`).
- There are no automated tests and no CI. The README says test folders are left out.
- The repository documents no build command for the WinForms app. Its solution file is
  `PoseFly Desktop App/PoseFly.WinForms.slnx`.

## Where things are

- `PoseFly Desktop App/PoseFly.WinForms/`: the C# form, `Program.cs`, the icons in `assets/`,
  and `PyBackend/`.
- `PyBackend/backend.py`: `PipelineBackend`, used by both front ends.
- `PyBackend/camera/`: capture, Linux camera discovery and controls, and the recorder.
- `PyBackend/machinelearning/`: one `main_*_detector.py` per model, the feature checkpoint
  table (`model_profiles.py`), confidence and box-limit defaults, and `models/`.
- `PyBackend/videoprocessing/`: the pipeline (`computer_vision.py`), the overlay drawing and
  the trajectory tool.
- `linux/`: `launcher.c` (source of the `PoseFly` executable) and `install_desktop.py`
  (registers the hidden desktop entry for the taskbar icon).
- `Machine Learning/`: two training notebooks and four dataset archives in `Datasets/`.
- `Arduino/PoseFly_OOK_Control.ino`: the sketch for the identification and quick-link LEDs.

## Things to know before changing code

- **Leave no `__pycache__` behind.** `RUN_POSEFLY_LINUX.sh` exports
  `PYTHONDONTWRITEBYTECODE=1`. Set the same variable when you run backend Python by hand.
- **Model weights and datasets are committed as ordinary git files.** There are 15 `.pt`
  checkpoints of 44 to 52 MB each, four dataset archives of 8 to 79 MB and a 12 MB PDF,
  about 900 MB in all. Do not add, replace or delete any of them without being asked.
- **Only some checkpoints are loaded.** `DRONE_MODELS` in `videoprocessing/computer_vision.py`
  names the two drone models (Indoor is the default). `machinelearning/model_profiles.py`
  names the four feature models with their training ISO and shutter values. The README says
  the original checkpoint files are preserved, so the unused ones stay.
- **Custom layers are registered before a checkpoint loads.** Each detector module adds
  `models/OutdoorModels/Modules` to `sys.path` and registers the `LSA` and `SE` layer classes
  from it on `ultralytics.nn.tasks`. A new detector must do the same.
- **`PoseFly` in the repository root is a compiled x86-64 Linux executable.** Do not edit it.
  Change `linux/launcher.c` and rebuild with the `cc` command above.
- **Windows-only parts.** The WinForms project targets `net8.0-windows`, and the DirectShow
  camera path (`use_dshow` in `camera/camera.py`) is used on Windows only. The form runs
  `python posefly_server.py` through `cmd.exe` in the `PyBackend` folder that the build
  copies next to the executable, so `python` must be on `PATH` there.
- **The notebooks were written for Google Colab with a GPU.** They mount Google Drive, use
  `/content/` paths and download their datasets from Roboflow, which needs an API key. Never
  write a key value into a notebook, a script or a commit.
- **Recordings and logs are not project files.** On Linux they default to
  `${XDG_DATA_HOME:-$HOME/.local/share}/posefly/results/`. `PyBackend/results/` is ignored.

## Writing style

The README is written in plain, complete sentences, with the names of controls in bold.
Recent commit subjects are in the imperative and sentence case with no prefix, for example
"Add live per-model maximum bounding-box settings". Older commits used a dated prefix
("<DKA - February 25th 2026> PoseFly is now available in Linux."). Use the newer form.
