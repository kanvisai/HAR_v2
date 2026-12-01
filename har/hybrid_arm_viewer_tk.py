#!/usr/bin/env python3
"""
Visor híbrido: mp4 o carpeta sesión (chunk_*/frames + poses_full).

  cd har && .venv/bin/python3 hybrid_arm_viewer_tk.py
  cd har && .venv/bin/python3 hybrid_arm_viewer_tk.py /ruta/clip_buffer.mp4
  cd har && .venv/bin/python3 hybrid_arm_viewer_tk.py /ruta/carpeta_sesion/
"""
from __future__ import annotations

import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
FRAMES = ROOT.parent / "har_frames"
for p in (ROOT, FRAMES):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from har_actions.pose import format_time
from hybrid_arm_signals import (
    ARM_ES,
    BODY_CONFIRM_DWELL_S,
    HybridTrack,
    confirmed_body_spans,
    torso_box,
    wrist_pixel,
    zone_label_es,
)
from har_v3_export import format_har_v3_reports
from hybrid_sync_log import print_frame_sync_line, print_htb_sync_report
from hybrid_chunk_loader import (
    HybridChunkSession,
    MultipleSessionsError,
    discover_chunk_dirs,
    resolve_session_root,
)
from overlay import draw_skeleton

DEFAULT_BROWSE = Path("/home/debian/Documentos/Kanvis/videos30noviembre")
DEFAULT_POSE_POLICY = os.environ.get("HAR_POSE_POLICY", "chunk_only")


class HybridArmViewer:
    def __init__(self, master: tk.Tk, path: Path | None) -> None:
        self.master = master
        master.title(f"Mano al cuerpo ≥{BODY_CONFIRM_DWELL_S:g} s")
        master.geometry("1280x820")
        master.minsize(900, 600)

        self._mode: str = "none"
        self._track: HybridTrack | None = None
        self._session: HybridChunkSession | None = None
        self._cap: cv2.VideoCapture | None = None
        self._play_fps = 12.0
        self._coord_mode = "video"
        self._inference_imgsz = 640
        self._index = 0
        self._playing = False
        self._after_id: str | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self.status_var = tk.StringVar(value="Abre mp4 o carpeta sesión Kanvis (chunks).")

        self.show_skeleton = tk.BooleanVar(value=True)
        self.show_torso_roi = tk.BooleanVar(value=False)

        self._build_menu()
        self._build_layout()
        master.bind("<space>", lambda _e: self.toggle_play())
        master.bind("<Left>", lambda _e: self.step(-1))
        master.bind("<Right>", lambda _e: self.step(1))
        master.bind("<Control-o>", lambda _e: self.open_video())
        master.bind("<Control-Shift-O>", lambda _e: self.open_session_folder())
        master.bind("q", lambda _e: self._on_close())
        master.bind("Q", lambda _e: self._on_close())
        master.bind("i", lambda _e: self._log_frame_sync())
        master.bind("I", lambda _e: self._log_frame_sync())
        master.protocol("WM_DELETE_WINDOW", self._on_close)

        if path is not None:
            self._open_path(path)

    def _open_path(self, path: Path) -> None:
        if path.is_dir() and discover_chunk_dirs(path):
            self.load_session_folder(path)
            return
        if path.is_dir():
            try:
                resolve_session_root(path)
                self.load_session_folder(path)
            except (FileNotFoundError, MultipleSessionsError):
                pass
        elif path.is_file() and path.suffix.lower() == ".mp4":
            self.load_video(path)
        elif path.is_dir():
            mp4 = path / "clip_buffer.mp4"
            if mp4.is_file():
                self.load_video(mp4)

    def _build_menu(self) -> None:
        mb = tk.Menu(self.master)
        self.master.config(menu=mb)
        f = tk.Menu(mb, tearoff=0)
        mb.add_cascade(label="Archivo", menu=f)
        f.add_command(label="Abrir vídeo (mp4)…", command=self.open_video, accelerator="Ctrl+O")
        f.add_command(
            label="Abrir carpeta sesión (chunks)…",
            command=self.open_session_folder,
            accelerator="Ctrl+Shift+O",
        )
        f.add_separator()
        f.add_command(label="Salir", command=self._on_close)
        v = tk.Menu(mb, tearoff=0)
        mb.add_cascade(label="Ver", menu=v)
        v.add_checkbutton(
            label="Esqueleto (depuración)",
            variable=self.show_skeleton,
            command=self.draw,
        )
        v.add_checkbutton(
            label="ROI torso (depuración)",
            variable=self.show_torso_roi,
            command=self.draw,
        )

    def _build_layout(self) -> None:
        top = ttk.Frame(self.master, padding=6)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Abrir mp4…", command=self.open_video).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Abrir carpeta…", command=self.open_session_folder).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Play/Pausa", command=self.toggle_play).pack(side=tk.LEFT, padx=4)
        ttk.Label(top, textvariable=self.status_var).pack(side=tk.LEFT, padx=12)

        body = ttk.Frame(self.master)
        body.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self.canvas = ttk.Label(body)
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        side = ttk.Frame(body)
        side.grid(row=0, column=1, sticky="nsew")
        side.rowconfigure(0, weight=2)
        side.rowconfigure(2, weight=1)
        side.columnconfigure(0, weight=1)

        self.panel = tk.Text(
            side, width=36, wrap=tk.WORD, bg="#12141a", fg="#e8eaed", font=("DejaVu Sans", 11)
        )
        self.panel.grid(row=0, column=0, sticky="nsew", pady=(0, 4))

        ttk.Label(side, text="JSON HAR v3 (salida C3):").grid(row=1, column=0, sticky="w")
        self.json_panel = tk.Text(
            side,
            width=36,
            height=12,
            wrap=tk.NONE,
            bg="#0e1014",
            fg="#9cdcfe",
            font=("DejaVu Sans Mono", 9),
        )
        self.json_panel.grid(row=2, column=0, sticky="nsew")
        self.panel.configure(state=tk.DISABLED)
        self.json_panel.configure(state=tk.DISABLED)

        bot = ttk.Frame(self.master, padding=6)
        bot.pack(fill=tk.X)
        self.slider = tk.Scale(
            bot,
            from_=0,
            to=0,
            orient=tk.HORIZONTAL,
            command=self._on_slider,
            showvalue=True,
        )
        self.slider.pack(fill=tk.X, expand=True)
        row2 = ttk.Frame(bot)
        row2.pack(fill=tk.X, pady=4)
        ttk.Label(row2, text="Índice:").pack(side=tk.LEFT)
        self.goto_var = tk.StringVar()
        ent = ttk.Entry(row2, textvariable=self.goto_var, width=8)
        ent.pack(side=tk.LEFT, padx=4)
        ent.bind("<Return>", lambda _e: self._goto_from_entry())
        ttk.Button(row2, text="Ir", command=self._goto_from_entry).pack(side=tk.LEFT)

    def _reset_sources(self) -> None:
        self._stop_play()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._track = None
        self._session = None
        self._mode = "none"

    def open_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Clip MP4",
            initialdir=str(DEFAULT_BROWSE),
            filetypes=[("MP4", "*.mp4"), ("Todos", "*.*")],
        )
        if path:
            self.load_video(Path(path))

    def open_session_folder(self) -> None:
        path = filedialog.askdirectory(
            title="Carpeta de SESIÓN (entra en el UUID: merged.npy + chunk_001)",
            initialdir=str(DEFAULT_BROWSE),
            mustexist=True,
        )
        if path:
            self.load_session_folder(Path(path))

    def _pick_session_dialog(self, parent: Path, candidates: list[Path]) -> Path | None:
        top = tk.Toplevel(self.master)
        top.title("Elegir sesión")
        top.transient(self.master)
        top.grab_set()
        ttk.Label(
            top,
            text=(
                f"La carpeta «{parent.name}» contiene {len(candidates)} sesiones.\n"
                "Elige cuál cargar (cada una es un UUID con chunk_*)."
            ),
            padding=12,
            wraplength=420,
        ).pack()
        var = tk.StringVar(value=candidates[0].name)
        combo = ttk.Combobox(
            top,
            textvariable=var,
            values=[p.name for p in candidates],
            state="readonly",
            width=56,
        )
        combo.pack(padx=12, pady=8)
        picked: list[Path | None] = [None]

        def ok() -> None:
            name = var.get()
            for c in candidates:
                if c.name == name:
                    picked[0] = c
                    break
            top.destroy()

        def cancel() -> None:
            picked[0] = None
            top.destroy()

        row = ttk.Frame(top, padding=12)
        row.pack()
        ttk.Button(row, text="Cargar", command=ok).pack(side=tk.LEFT, padx=6)
        ttk.Button(row, text="Cancelar", command=cancel).pack(side=tk.LEFT, padx=6)
        top.wait_window()
        return picked[0]

    def load_video(self, video: Path) -> None:
        self._reset_sources()
        self.status_var.set(f"Analizando {video.name}… (vídeo + poses)")
        self.master.update_idletasks()
        try:

            def prog(i: int, n: int) -> None:
                self.status_var.set(f"Precomputando f{i}/{n}…")
                if i % 80 == 0:
                    self.master.update_idletasks()

            self._track = HybridTrack.build(video, progress=prog)
        except (FileNotFoundError, OSError) as exc:
            messagebox.showerror("Error", str(exc))
            self.status_var.set("Error al cargar.")
            return
        self._mode = "video"
        self._cap = cv2.VideoCapture(str(video))
        self._play_fps = float(self._track.video_fps)
        last = max(0, self._track.n_frames - 1)
        self._index = min(self._track.align.content_v0, last)
        self.slider.configure(to=last)
        self.slider.set(self._index)
        self.status_var.set(f"VÍDEO · {video.name} · {self._track.track} · {self._track.n_frames} f")
        self._write_spans_summary()
        self._write_har_v3_json()
        self.draw()

    def load_session_folder(self, picked: Path) -> None:
        self._reset_sources()
        picked = picked.expanduser().resolve()
        try:
            session = resolve_session_root(picked)
        except MultipleSessionsError as exc:
            choice = self._pick_session_dialog(exc.parent, exc.candidates)
            if choice is None:
                self.status_var.set("Carga cancelada.")
                return
            session = choice
        except FileNotFoundError as exc:
            messagebox.showerror("Sin chunks", str(exc))
            self.status_var.set("Carpeta sin chunk_*.")
            return
        if session != picked and not discover_chunk_dirs(picked):
            self.status_var.set(f"Sesión: {session.name}")
        self.status_var.set(f"Cargando {session.name}…")
        self.master.update_idletasks()
        try:

            def prog(i: int, n: int) -> None:
                self.status_var.set(f"JPEG {i}/{n}…")

            self._session = HybridChunkSession.build(
                session,
                progress=prog,
                pose_policy=DEFAULT_POSE_POLICY,
            )
        except (FileNotFoundError, OSError) as exc:
            messagebox.showerror("Error", str(exc))
            self.status_var.set("Error al cargar carpeta.")
            return
        self._mode = "chunks"
        self._play_fps = float(self._session.timeline_fps)
        last = max(0, self._session.n_frames - 1)
        self._index = 0
        self.slider.configure(to=last)
        self.slider.set(0)
        n_chunks = len(discover_chunk_dirs(session))
        pol = getattr(self._session, "pose_policy", DEFAULT_POSE_POLICY)
        self.status_var.set(
            f"CHUNKS · {session.name} · {n_chunks} chunks · "
            f"{self._session.n_frames} JPEGs · pose={pol} · {session}"
        )
        self._write_spans_summary()
        self._write_har_v3_json()
        print_htb_sync_report(session, self._session)
        self.draw()

    def _log_frame_sync(self) -> None:
        if self._mode != "chunks" or not self._session:
            print("[HTB sync] Solo en modo chunks", flush=True)
            return
        fh = self._hybrid_list()[self._index]
        print_frame_sync_line(self._session, self._index, fh=fh)

    def _write_har_v3_json(self) -> None:
        if self._mode == "chunks" and self._session:
            text = format_har_v3_reports(session=self._session)
        elif self._mode == "video" and self._track:
            text = format_har_v3_reports(track=self._track)
        else:
            text = '{\n  "har_v3": "none"\n}'
        self.json_panel.configure(state=tk.NORMAL)
        self.json_panel.delete("1.0", tk.END)
        self.json_panel.insert(tk.END, text)
        self.json_panel.configure(state=tk.DISABLED)

    def _hybrid_list(self):
        if self._mode == "video" and self._track:
            return self._track.frames
        if self._mode == "chunks" and self._session:
            return self._session.frames
        return []

    def _dwell_fps(self) -> float:
        if self._mode == "chunks" and self._session:
            return float(self._session.timeline_fps)
        if self._mode == "video" and self._track:
            return float(self._track.fps)
        return float(self._play_fps)

    def _write_spans_summary(self) -> None:
        frames = self._hybrid_list()
        if not frames:
            return
        fps = self._dwell_fps()
        spans = sorted(
            confirmed_body_spans(frames, fps, dwell_s=BODY_CONFIRM_DWELL_S),
            key=lambda row: row[1],
        )
        lines = [
            "══ Resumen: mano en el cuerpo ══",
            f"(tramos ≥ {BODY_CONFIRM_DWELL_S:g} s)\n",
        ]
        if not spans:
            lines.append("\nNo se detectó ningún tramo.\n")
        else:
            lines.append(f"Total: {len(spans)} tramo(s)\n")
        for n, (arm, a, b, zone, dur) in enumerate(spans, start=1):
            z = zone_label_es(zone)
            t0 = a / max(fps, 1e-6)
            t1 = (b + 1) / max(fps, 1e-6)
            mano = f"Mano {ARM_ES[arm]}"
            lines.append(f"\n{n}. {mano}")
            if z != "—":
                lines.append(f"\n   Zona aprox.: {z}")
            lines.append(
                f"\n   Duración: {dur:.2f} s"
                f"\n   Tiempo: {format_time(t0)} — {format_time(t1)}"
            )
        if self._mode == "chunks" and self._session:
            mis = sum(1 for s in self._session.slots if not s.jpeg_pose_aligned)
            if mis:
                lines.append(
                    f"\n\n⚠ {mis} JPEG(s) con DESFASE jpg↔pose "
                    f"(ver diagnose_chunk_sync.py)."
                )
        self.panel.configure(state=tk.NORMAL)
        self.panel.delete("1.0", tk.END)
        self.panel.insert(tk.END, "\n".join(lines))
        self.panel.configure(state=tk.DISABLED)

    def _n(self) -> int:
        if self._mode == "video" and self._track:
            return self._track.n_frames
        if self._mode == "chunks" and self._session:
            return self._session.n_frames
        return 0

    def _read_frame(
        self, i: int
    ) -> tuple[np.ndarray | None, np.ndarray | None, str, str]:
        """BGR, pose, nota, coord_mode."""
        if self._mode == "video" and self._track and self._cap:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = self._cap.read()
            if not ok:
                return None, None, "", "video"
            pose, note, coord = self._track.align.pose_for_video_frame(i)
            return frame, pose, note, coord
        if self._mode == "chunks" and self._session:
            slot = self._session.slots[i]
            frame = self._session.read_bgr(i)
            pose = self._session.pose_at(i)
            note = slot.label
            return frame, pose, note, slot.coord_mode
        return None, None, "", "video"

    def draw(self) -> None:
        if self._mode == "none":
            return
        i = int(np.clip(self._index, 0, max(0, self._n() - 1)))
        frame, pose, note, coord_mode = self._read_frame(i)
        if frame is None:
            return
        h, w = frame.shape[:2]
        out = frame.copy()
        imgsz = (
            self._session.inference_imgsz
            if self._mode == "chunks" and self._session
            else (
                self._track.align.inference_imgsz
                if self._mode == "video" and self._track
                else 640
            )
        )
        if pose is not None and self.show_skeleton.get():
            draw_skeleton(
                out,
                pose,
                aspect=w / h,
                coord_mode=coord_mode,
                imgsz=imgsz,
            )
        if pose is not None and self.show_torso_roi.get():
            box = torso_box(pose, w, h, coord_mode=coord_mode, imgsz=imgsz)
            if box is not None:
                x0, y0, x1, y1 = box
                cv2.rectangle(out, (x0, y0), (x1, y1), (100, 200, 255), 2, cv2.LINE_AA)
        fh = self._hybrid_list()[i]
        self._draw_overlay_simple(out, fh, pose, w, h, coord_mode, imgsz)
        slot = self._session.slots[i] if self._mode == "chunks" and self._session else None
        self._draw_banner(out, fh, i, w, note, slot=slot, coord_mode=coord_mode)
        self._show_bgr(out)

    def _draw_overlay_simple(
        self,
        frame: np.ndarray,
        fh,
        pose: np.ndarray | None,
        w: int,
        h: int,
        coord_mode: str,
        imgsz: int,
    ) -> None:
        if pose is None:
            return
        for arm in ("left", "right"):
            if not fh.wrist_visible.get(arm, False):
                continue
            if not fh.body_confirmed.get(arm, False) and not fh.body.get(arm, False):
                continue
            pt = wrist_pixel(pose, arm, w, h, coord_mode=coord_mode, imgsz=imgsz)
            if pt is None:
                continue
            if not fh.body_confirmed.get(arm, False):
                cv2.circle(frame, pt, 10, (80, 80, 80), 2, cv2.LINE_AA)
                continue
            z = zone_label_es(fh.body_zone.get(arm, "—"))
            cv2.circle(frame, pt, 22, (30, 120, 255), 3, cv2.LINE_AA)
            cv2.circle(frame, pt, 8, (30, 120, 255), -1, cv2.LINE_AA)
            label = f"{ARM_ES[arm]}: {z}"
            cv2.putText(
                frame,
                label,
                (pt[0] + 12, max(24, pt[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (30, 120, 255),
                2,
                cv2.LINE_AA,
            )

    def _draw_banner(
        self,
        frame: np.ndarray,
        fh,
        i: int,
        w: int,
        note: str,
        *,
        slot=None,
        coord_mode: str = "video",
    ) -> None:
        if slot is not None:
            sync_ok = bool(slot.jpeg_pose_aligned)
            src = slot.pose_source
            if sync_ok:
                extra = ""
                if slot.dense_jpeg and not slot.sparse_seq_match:
                    extra = "  (dense: sparse seq distinto, OK)"
                sync_line = f"pose={src} ({coord_mode})  overlay OK{extra}"
                sync_color = (140, 220, 140)
            elif src == "chunk_npy":
                sync_line = (
                    f"pose={src} ({coord_mode})  "
                    "letterbox en JPEG denso — ROI no fiable"
                )
                sync_color = (60, 100, 255)
            else:
                sync_line = f"pose={src} ({coord_mode})  overlay dudoso"
                sync_color = (80, 80, 255)
            cv2.putText(
                frame,
                sync_line,
                (14, frame.shape[0] - 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                sync_color,
                1,
                cv2.LINE_AA,
            )
        msgs: list[str] = []
        for arm in ("right", "left"):
            if not fh.body_confirmed.get(arm, False):
                continue
            z = zone_label_es(fh.body_zone.get(arm, "—"))
            msgs.append(
                f">={BODY_CONFIRM_DWELL_S:g}s  {ARM_ES[arm]} en {z.upper()}"
            )
        y0 = 36
        if msgs:
            for j, msg in enumerate(msgs[:2]):
                cv2.rectangle(
                    frame,
                    (8, y0 + j * 42 - 26),
                    (min(w - 8, 8 + int(11 * len(msg))), y0 + j * 42 + 10),
                    (25, 70, 200),
                    -1,
                )
                cv2.putText(
                    frame,
                    msg,
                    (16, y0 + j * 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(
                frame,
                f"(sin contacto >= {BODY_CONFIRM_DWELL_S:g} s)",
                (14, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (160, 165, 175),
                2,
                cv2.LINE_AA,
            )
        t = i / max(self._play_fps, 1e-6)
        footer = f"t={format_time(t)}" if self._mode == "video" else format_time(t)
        cv2.putText(
            frame,
            footer,
            (14, frame.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    def _show_bgr(self, bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        try:
            mw = max(320, int(self.canvas.winfo_width()))
            mh = max(240, int(self.canvas.winfo_height()))
        except tk.TclError:
            mw, mh = 900, 600
        scale = min(mw / pil.width, mh / pil.height, 1.0)
        if scale < 0.99:
            pil = pil.resize((int(pil.width * scale), int(pil.height * scale)), Image.Resampling.BILINEAR)
        self._photo = ImageTk.PhotoImage(pil)
        self.canvas.configure(image=self._photo)

    def _on_slider(self, val: str) -> None:
        self._index = int(round(float(val)))
        if not self._playing:
            self.draw()

    def step(self, delta: int) -> None:
        self._index = int(np.clip(self._index + delta, 0, max(0, self._n() - 1)))
        self.slider.set(self._index)
        self.draw()

    def _goto_from_entry(self) -> None:
        try:
            self._index = int(self.goto_var.get().strip().lstrip("f"))
            self._index = int(np.clip(self._index, 0, max(0, self._n() - 1)))
            self.slider.set(self._index)
            self.draw()
        except ValueError:
            messagebox.showwarning("Índice", "Número inválido")

    def toggle_play(self) -> None:
        if self._mode == "none":
            return
        self._playing = not self._playing
        if self._playing:
            self._tick()
        else:
            self._stop_play()

    def _stop_play(self) -> None:
        if self._after_id:
            self.master.after_cancel(self._after_id)
            self._after_id = None
        self._playing = False

    def _tick(self) -> None:
        if not self._playing or self._mode == "none":
            return
        last = max(0, self._n() - 1)
        if self._index >= last:
            self._stop_play()
            return
        self._index += 1
        self.slider.set(self._index)
        self.draw()
        delay = int(1000 / max(self._play_fps, 1.0))
        self._after_id = self.master.after(delay, self._tick)

    def _on_close(self) -> None:
        self._reset_sources()
        self.master.destroy()


def main() -> None:
    arg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    root = tk.Tk()
    HybridArmViewer(root, arg)
    root.mainloop()


if __name__ == "__main__":
    main()