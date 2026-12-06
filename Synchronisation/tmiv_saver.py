"""
tmiv_saver.py – Génération des fichiers de métadonnées TMIV et encodage.

Expose :
  - write_tmiv_metadata() : génère tmiv_metadata.json + sequences/T01.json
    après chaque session d'enregistrement (appelée par RecordingWorker).
  - TmivEncodeWorker (QThread) : lance le pipeline complet d'encodage TMIV
    (TmivEncoder → VVenC par atlas → TmivMultiplexer) depuis l'interface,
    avec signaux de progression pour la barre de progression PyQt5.

Format cible : TMIV v4 / ISO-IEC 23090-12
Les champs Position / Rotation / Focal / Principle_point sont des
placeholders (0) ; les remplacer par les résultats de calibration.
"""

import json
import math
import os
import re
import subprocess

from PyQt5.QtCore import QThread, pyqtSignal


def write_tmiv_metadata(
    out_dir: str,
    cameras: list,
    rec_paths: dict,
    frame_sizes: dict,
    n_frames: int,
    fps: float = 30.0,
) -> None:
    """Écrit sequences/T01.json dans out_dir.

    Args:
        out_dir:     Dossier de l'enregistrement (chemin absolu).
        cameras:     Liste d'objets caméra (attributs .camera_id et .name).
        rec_paths:   Non utilisé, conservé pour compatibilité de signature.
        frame_sizes: Dict camera_id → (width, height).
        n_frames:    Nombre de frames enregistrées.
        fps:         Fréquence d'images de la séquence.
    """
    _write_sequence_config(out_dir, cameras, frame_sizes, n_frames, fps)


def _write_sequence_config(
    out_dir: str,
    cameras: list,
    frame_sizes: dict,
    n_frames: int,
    fps: float,
) -> None:
    """Écrit sequences/T01.json (séquence TMIV v4 pour TmivEncoder).

    Le champ Name de chaque caméra correspond au safe_name utilisé pour
    nommer les fichiers YUV (espaces → _, / → _, # → N), de sorte que
    inputTexturePathFmt = "{3}.yuv" résolve directement le bon fichier.
    """
    seq_dir  = os.path.join(out_dir, "sequences")
    seq_path = os.path.join(seq_dir, "T01.json")
    try:
        os.makedirs(seq_dir, exist_ok=True)
        source_names = []
        seq_cameras  = []
        for cam in cameras:
            cid       = cam.camera_id
            w, h      = frame_sizes.get(cid, (0, 0))
            if w == 0 or h == 0:
                continue
            safe_name = (cam.name
                         .replace(" ", "_")
                         .replace("/", "_")
                         .replace("#", "N"))
            source_names.append(safe_name)
            # Focal estimée pour ~60° FoV horizontal (1 / tan(30°) × w/2).
            # Remplacer par les valeurs réelles issues de Calibration/.
            focal_est = round(w / (2.0 * math.tan(math.radians(30.0))), 1)
            seq_cameras.append({
                "Background":      1,
                "BitDepthColor":   8,
                "BitDepthDepth":   16,
                "ColorSpace":      "YUV420",
                "DepthColorSpace": "YUV420",
                "Depth_range":     [0.1, 100.0],
                "Depthmap":        0,
                "Focal":           [focal_est, focal_est],
                "HasInvalidDepth": False,
                "Name":            safe_name,
                "Position":        [0.0, 0.0, 0.0],
                "Principle_point": [round(w / 2.0, 1), round(h / 2.0, 1)],
                "Projection":      "Perspective",
                "Resolution":      [w, h],
                "Rotation":        [0.0, 0.0, 0.0],
            })
        seq_meta = {
            "BoundingBox_center": [0.0, 0.0, 0.0],
            "Content_name":       os.path.basename(out_dir),
            "Fps":                fps,
            "Frames_number":      n_frames,
            "Version":            "4.0",
            "cameras":            seq_cameras,
            "lengthsInMeters":    True,
            "sourceCameraNames":  source_names,
        }
        with open(seq_path, 'w', encoding='utf-8') as f:
            json.dump(seq_meta, f, indent=4)
        print(f"[TMIV] sequence config → {seq_path}", flush=True)
    except Exception as e:
        print(f"[TMIV] Erreur écriture sequence config : {e}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TMIV ENCODE WORKER
# ══════════════════════════════════════════════════════════════════════════════

# Progress budget per pipeline stage (must sum to 100)
_BUDGET_ENCODER = 40   # TmivEncoder   :  0 – 40 %
_BUDGET_VVENC   = 50   # VVenC (total) : 40 – 90 %
_BUDGET_MUX     = 10   # TmivMux       : 90 – 100 %

_RE_ENC_FRAME = re.compile(r"Loading multiview frame\s+(\d+)")
_RE_POC       = re.compile(r"\bPOC\s+(\d+)")


class TmivEncodeWorker(QThread):
    """Lance le pipeline TMIV complet depuis un thread séparé.

    Signaux :
        progress(int)        : avancement global 0-100.
        status(str)          : ligne de statut courte pour l'UI.
        finished(bool, str)  : (succès, message final).
    """

    progress = pyqtSignal(int)
    status   = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(
        self,
        record_dir:   str,
        encoder_exe:  str,
        vvenc_exe:    str,
        mux_exe:      str,
        encode_cfg:   str,
        mux_cfg:      str,
        recordings_dir: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._record_dir    = os.path.abspath(record_dir)
        self._encoder_exe   = encoder_exe
        self._vvenc_exe     = vvenc_exe
        self._mux_exe       = mux_exe
        self._encode_cfg    = encode_cfg
        self._mux_cfg       = mux_cfg
        self._recordings_dir = recordings_dir
        self._abort         = False

    def abort(self) -> None:
        self._abort = True

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _run_proc(self, cmd: list[str], cwd: str):
        """Lance un sous-processus et renvoie un itérateur de lignes stdout."""
        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
        )

    def _emit(self, pct: int, msg: str) -> None:
        self.progress.emit(max(0, min(100, pct)))
        self.status.emit(msg)

    # ── Pipeline ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        try:
            self._pipeline()
        except Exception as exc:
            self.finished.emit(False, f"Erreur inattendue : {exc}")

    def _pipeline(self) -> None:
        seq_path = os.path.join(self._record_dir, "sequences", "T01.json")
        if not os.path.exists(seq_path):
            self.finished.emit(False, f"sequences/T01.json introuvable dans {self._record_dir}")
            return

        with open(seq_path, encoding="utf-8") as f:
            seq = json.load(f)
        n_frames   = int(seq.get("Frames_number", 0))
        rec_name   = os.path.basename(self._record_dir)

        if n_frames == 0:
            self.finished.emit(False, "Frames_number = 0 dans sequences/T01.json")
            return

        # ── Étape 1 : TmivEncoder ─────────────────────────────────────────
        self._emit(0, "TmivEncoder : chargement des frames…")
        ok = self._run_tmiv_encoder(rec_name, n_frames)
        if not ok:
            return

        # ── Étape 2 : VVenC par atlas ────────────────────────────────────
        atlas_dir = os.path.join(self._record_dir, "tmiv_output", "output", "T01")
        atlases = sorted(
            f for f in os.listdir(atlas_dir)
            if f.endswith(".yuv") and "_tex_c" in f
        ) if os.path.isdir(atlas_dir) else []

        if not atlases:
            self.finished.emit(False, "Aucun atlas YUV trouvé après TmivEncoder.")
            return

        ok = self._run_vvenc(atlas_dir, atlases, n_frames)
        if not ok:
            return

        # ── Étape 3 : TmivMultiplexer ────────────────────────────────────
        self._emit(90, "TmivMultiplexer : assemblage du bitstream…")
        ok = self._run_mux(rec_name, n_frames)
        if not ok:
            return

        self._emit(100, "Encodage TMIV terminé.")
        bitstream = os.path.join(
            self._record_dir, "tmiv_output", "output", "T01", "RP0",
            "TMIV_T01_RP0.bit")
        self.finished.emit(True, f"Bitstream → {bitstream}")

    # ── TmivEncoder ──────────────────────────────────────────────────────────

    def _run_tmiv_encoder(self, rec_name: str, n_frames: int) -> bool:
        rec_rel = os.path.join(".", rec_name)
        cmd = [
            self._encoder_exe,
            "-s", "T01",
            "-n", str(n_frames),
            "-f", "0",
            "-c", self._encode_cfg,
            "-p", "inputDirectory",  f"{rec_rel}{os.sep}",
            "-p", "outputDirectory", f"{rec_rel}{os.sep}tmiv_output",
        ]
        proc = self._run_proc(cmd, self._recordings_dir)
        for line in proc.stdout:
            if self._abort:
                proc.kill()
                self.finished.emit(False, "Annulé.")
                return False
            m = _RE_ENC_FRAME.search(line)
            if m:
                frame = int(m.group(1))
                pct = int(_BUDGET_ENCODER * frame / max(n_frames - 1, 1))
                self._emit(pct, f"TmivEncoder : frame {frame}/{n_frames - 1}")
            if "error" in line.lower():
                print(f"[TmivEncoder] {line.rstrip()}", flush=True)
        proc.wait()
        if proc.returncode != 0:
            self.finished.emit(False, f"TmivEncoder a échoué (code {proc.returncode}).")
            return False
        self._emit(_BUDGET_ENCODER, "TmivEncoder : terminé.")
        return True

    # ── VVenC ────────────────────────────────────────────────────────────────

    def _run_vvenc(self, atlas_dir: str, atlases: list[str], n_frames: int) -> bool:
        rp0_dir = os.path.join(atlas_dir, "RP0")
        os.makedirs(rp0_dir, exist_ok=True)
        n_atlases = len(atlases)

        for atlas_idx, yuv_name in enumerate(atlases):
            if self._abort:
                self.finished.emit(False, "Annulé.")
                return False

            # Extraire résolution depuis le nom (ex: TMIV_T01_tex_c00_1280x720_yuv420p.yuv)
            m = re.search(r"_(\d+)x(\d+)_", yuv_name)
            if not m:
                self.finished.emit(False, f"Impossible de lire la résolution depuis {yuv_name}")
                return False
            w, h = m.group(1), m.group(2)

            # Extraire l'index d'atlas (c00, c01, …)
            cm = re.search(r"_tex_(c\d+)_", yuv_name)
            atlas_id = cm.group(1) if cm else f"c{atlas_idx:02d}"

            bit_out  = os.path.join(rp0_dir, f"TMIV_T01_RP0_tex_{atlas_id}.bit")
            yuv_path = os.path.join(atlas_dir, yuv_name)

            base_pct  = _BUDGET_ENCODER + int(_BUDGET_VVENC * atlas_idx / n_atlases)
            atlas_bud = int(_BUDGET_VVENC / n_atlases)

            self._emit(base_pct, f"VVenC : atlas {atlas_id}  ({w}×{h})…")

            cmd = [
                self._vvenc_exe,
                "--input",     yuv_path,
                "--size",      f"{w}x{h}",
                "--framerate", "30",
                "--frames",    str(n_frames),
                "--preset",    "medium",
                "--qp",        "22",
                "--output",    bit_out,
            ]
            proc = self._run_proc(cmd, atlas_dir)
            poc_count = 0
            for line in proc.stdout:
                if self._abort:
                    proc.kill()
                    self.finished.emit(False, "Annulé.")
                    return False
                if _RE_POC.search(line):
                    poc_count += 1
                    sub_pct = int(atlas_bud * poc_count / max(n_frames, 1))
                    self._emit(base_pct + sub_pct,
                               f"VVenC : atlas {atlas_id}  frame {poc_count}/{n_frames}")
            proc.wait()
            if proc.returncode != 0:
                self.finished.emit(False, f"VVenC a échoué sur {yuv_name} (code {proc.returncode}).")
                return False
            self._emit(base_pct + atlas_bud, f"VVenC : atlas {atlas_id}  terminé.")

        return True

    # ── TmivMultiplexer ──────────────────────────────────────────────────────

    def _run_mux(self, rec_name: str, n_frames: int) -> bool:
        rec_rel = os.path.join(".", rec_name)
        cmd = [
            self._mux_exe,
            "-s", "T01",
            "-n", str(n_frames),
            "-r", "RP0",
            "-c", self._mux_cfg,
            "-p", "inputDirectory",  f"{rec_rel}{os.sep}tmiv_output{os.sep}",
            "-p", "outputDirectory", f"{rec_rel}{os.sep}tmiv_output{os.sep}",
        ]
        proc = self._run_proc(cmd, self._recordings_dir)
        for line in proc.stdout:
            if self._abort:
                proc.kill()
                self.finished.emit(False, "Annulé.")
                return False
            if "error" in line.lower():
                print(f"[TmivMux] {line.rstrip()}", flush=True)
        proc.wait()
        if proc.returncode != 0:
            self.finished.emit(False, f"TmivMultiplexer a échoué (code {proc.returncode}).")
            return False
        return True

