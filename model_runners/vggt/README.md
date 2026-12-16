# VGGT test folder

This folder is self-contained. Copy it anywhere and run the files in order. Everything installs inside the folder, in `.venv`; to uninstall, delete the folder.

## Quick start (Windows + NVIDIA)
1. **`install_windows.bat`** creates `.venv` and installs PyTorch with the CUDA build that matches your driver, plus the 5 pinned packages in `requirements.txt`. It finishes with a checklist.
   - Needs Python 3.10 to 3.13. 3.12 is recommended. Get it from python.org and tick "Add python.exe to PATH".
2. **`download_weights.bat`** downloads `weights/model.pt` (about 5 GB) once, then verifies it. It resumes if interrupted.
   - Or download https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt in a browser and put it in `weights/`.
3. **`check_install.bat`**: every line should say PASS. It does one small real run on 2 images.
4. **`run_synthetic_tests.bat`** renders the test room, then runs VGGT on 5, 3 and 2 cameras and grades each result.
5. **`run_otika.bat`** runs VGGT on your two Otika photos.
6. **`run_folder.bat "C:\my\images"`** runs VGGT on any folder of images. You can also drag a folder onto the file.

## What each step does

| Step | Script | What it does |
|---|---|---|
| Scene | `tools/make_scene.py` | Ray-traces a room 8 × 3 × 6 m with one colour per wall, a 1 m cube on the floor and a 0.3 × 0.3 × 1 m prism on top. It uses 5 perspective cameras at 1280×720 with a 90° view (focal 640 px), like the Otikas, and saves the true answer (`ground_truth.json`, `ground_truth_scene.ply`). |
| Run | `tools/run_vggt.py` | Loads the model from `weights/model.pt` (never downloads it). Resizes the images to 518 px wide, as VGGT expects, and predicts each camera's pose and focal length, a depth map per image, and confidences. |
| Grade | `tools/evaluate.py` | Brings VGGT's answer into the true frame (scale from depth, then camera 0 placed on the truth) and reports errors in cm and degrees. |
| Self-test | `tools/selftest_evaluate.py` | Proves the grading is correct without the model. It feeds the grader the true cameras with known mistakes added (3 cm, 0.5°, focal +2%) and checks that those exact mistakes come back. |
| Otika prep | `tools/prepare_otika.py` | Crops 60 px off the top and bottom (1280×720 → 1280×600). This removes the timestamp and keeps the image centre in place. VGGT has no mask input, and a black box would look like a real object to it. |

## Reading the results (`outputs/<run>/`)
- **`cameras.json`** holds each camera's centre, rotation, focal length in your image's pixels, and field of view.
  - The world frame is the first image's camera (images are taken in alphabetical order).
  - Units are arbitrary. VGGT does not know metres.
- **`pointcloud.ply`** holds the 50% most confident points plus each camera as axes: red = right, green = up, blue = viewing direction. Open it in CloudCompare.
- **`aligned_to_truth.ply`** (synthetic runs only) is already moved into the true frame. Open it together with `data/synthetic/ground_truth_scene.ply`; if VGGT is right, they overlap. Predicted cameras are drawn with coloured axes, true cameras with white axes.
- **`evaluation.json`** (synthetic runs only) contains:
  - Per camera: position error (cm), rotation error (degrees), and focal length (true value is 640 px).
  - Per pair of cameras: relative rotation error and translation direction error. These need no alignment at all.
  - Points: distance to the true surfaces (cm).
  - Camera 0 always shows 0 error, because it is the anchor.
- **`prediction.npz`** holds everything as arrays, for your own scripts:
  - `extrinsic`: world → camera, OpenCV convention.
  - `intrinsic`: in original pixels.
  - `depth`, `depth_conf`: depth maps and their confidences.
  - `world_points`: VGGT's second, direct 3D head.
  - `images`: the 518-px copies the model saw.

## When something fails
- **Run `check_install.bat` first.** Each line says what failed and what to do about it.
- **"GPU ran out of memory":** close other GPU programs or use fewer images. `--device cpu` always works but is slow.
- **Force a PyTorch build:** `.venv\Scripts\python.exe tools\setup_env.py --torch cu126` (choices: `cu128`, `cu126`, `cu118`, `cpu`).

## Versions and licence
- **VGGT code:** `vendor/vggt`, frozen at commit a288dd0 (2026-05-18). See `vendor/VGGT_VERSION.txt`.
- **PyTorch:** 2.7.1.
- **Licence:** the VGGT code is under Meta's VGGT licence (`vendor/VGGT_LICENSE.txt`), which allows commercial use except military applications. The `VGGT-1B` weights used here are non-commercial only. For commercial use, request `facebook/VGGT-1B-Commercial` on HuggingFace; according to VGGT's README it performs about the same.
