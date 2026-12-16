# Installing PFE025

Everything the project needs, and how to get it on a new Windows PC. One script does the work once;
a check script says at any time what is there and what is missing.

## 1. Install these yourself first

The setup script checks for them and stops with a message if one is missing.

| Program | Why | Where |
|---|---|---|
| Windows 10/11, 64-bit | everything is built and tested on Windows | – |
| NVIDIA GPU, 16 GB recommended, driver **570 or newer** | the depth and pose models run on the GPU (CUDA 12.8) | https://www.nvidia.com/drivers |
| Git | downloads the model and TMIV code | https://git-scm.com/download/win |
| Python **3.14** (with the `py` launcher) | runs the app | https://www.python.org/downloads/windows/ |
| Miniconda | gives each model environment its exact Python version | https://docs.anaconda.com/miniconda/ |
| Visual Studio 2022, workload "Desktop development with C++" | builds TMIV once (not needed if you copy a built TMIV) | https://visualstudio.microsoft.com/downloads/ |
| About **40 GB** free disk | environments ~20 GB, weights 12 GB, TMIV ~2 GB | – |
| Network access to github.com, gitlab.com, huggingface.co, pypi.org, download.pytorch.org | downloads | – |

For the lab itself (not needed to install): the cameras on the lab network (Insta360 Pro2 over RTSP,
Ottica 4K over NDI); the NDI runtime comes with the `ndi-python` package, nothing else to install.

## 2. Run the setup (once)

From the `PFE025` folder:

```powershell
powershell -ExecutionPolicy Bypass -File install\setup.ps1
```

It takes 1–2 hours, mostly downloads and the TMIV build. It can be stopped and run again: finished
steps are skipped and downloads resume. Options: `-SkipTmiv`, `-SkipWeights`, `-SkipModels`.

What it installs (the full list with versions is `install/manifest.json`):

| Piece | Goes to | Notes |
|---|---|---|
| App environment (PyQt5, OpenCV, PyAV, ndi-python, …) | `.venv` | pinned in `Synchronisation/requirements.txt` |
| DAP code + weights (depth, Insta360) | `external/DAP`, `external/weights/dap` | 1.5 GB, licence CC BY-NC 4.0 |
| Video-Depth-Anything code + weights (depth, Ottica) | `external/Video-Depth-Anything`, `external/weights/vda` | 1.5 GB, weights CC BY-NC 4.0 |
| PanoVGGT code + weights (pose calibration, Insta360) | `external/PanoVGGT`, `external/weights/panovggt` | 3.9 GB; our fp16 patch and `panovggt_api` are added |
| VGGT weights (pose calibration, Ottica) | `model_runners/vggt/weights` | 5.0 GB, non-commercial; the code is in the repo |
| One Python environment per model | `external/envs/{dap,vda,panovggt,vggt}` | pinned in `install/requirements/` |
| TMIV 24 (encoder, decoder, renderer, VVenC) | `external/tmiv` | built from source + one compiler fix (`install/patches`) |

Nothing under `external/`, `.venv/` or the weights folders goes into git.

## 3. Check

```powershell
.venv\Scripts\python.exe install\check_install.py --deep
```

One line per piece (`OK`, `MISSING` with what to do, or `WARNING`), then `READY` or `NOT READY`.
`--deep` also starts each model environment to check PyTorch sees the GPU (about a minute).

## 4. Use

**Start the app by double-clicking `run_app.bat`** (in `PFE025`). It always uses the project's own Python (`PFE025\.venv`) and says so if the install has not been run.

Do not start it with plain `python main.py`: `python` is whichever Python the PC finds first, not the project's. It does not have the packages the install set up (errors such as "No module named numpy"), or it picks up old packages from a personal folder (`%APPDATA%\Python\PythonXY\site-packages`). If the install has not been run, run it first (section 2).

Other commands, from `PFE025\Synchronisation`:

| What | Command |
|---|---|
| The app (cameras, recording, calibration) | `..\run_app.bat` (or `..\.venv\Scripts\python.exe main.py`) |
| Depth + TMIV export, encoding, validation on the newest recording | `..\.venv\Scripts\python.exe run_tmiv_end_to_end.py` |
| Moving-camera preview of an existing export | `..\.venv\Scripts\python.exe run_tmiv_end_to_end.py --skip-depth --skip-export --skip-encode --preview` |
| Tests | `..\.venv\Scripts\python.exe -m pytest -q tests` |

What to run to confirm a version still works: `docs/acceptance_tests.md`.

## Already have some of it elsewhere?

`config.json` reads every model and TMIV path relative to `PFE025` (`external/...`). To reuse an
existing environment, model folder or TMIV build instead of downloading it again, make a folder link
(a junction, no copy) at the place the config expects, e.g.:

```powershell
New-Item -ItemType Junction -Path external\tmiv -Target C:\path\to\existing\tmiv
```

To remove a junction, use `cmd /c rmdir external\tmiv`: it removes only the link. Deleting it from
Explorer or with `Remove-Item -Recurse` may delete the target's files.

## Lab data in git

Kept: calibration sessions (`Synchronisation/pose_calibration_sessions`: session, estimate and
alignment results with `rig.json`) and lens profiles (`Synchronisation/lens_profiles/*.json`).
Not kept: recordings, TMIV exports, calibration pictures, point clouds and model scratch files.
