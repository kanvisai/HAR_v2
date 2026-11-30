#!/usr/bin/env python3
"""
Visor híbrido: mp4 o carpeta sesión (chunk_*/frames + poses_full).

  cd har && .venv/bin/python3 hybrid_arm_viewer_tk.py
  cd har && .venv/bin/python3 hybrid_arm_viewer_tk.py /ruta/clip_buffer.mp4
  cd har && .venv/bin/python3 hybrid_arm_viewer_tk.py /ruta/carpeta_sesion/
"""
from __future__ import annotations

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
from hybrid_arm_signals import ARM_ES, HybridTrack, runs_for_arm, torso_box
from hybrid_chunk_loader import (
    HybridChunkSession,
    MultipleSessionsError,
    discover_chunk_dirs,
    resolve_session_root,
)
from overlay import draw_skeleton

DEFAULT_BROWSE = Path("/home/debian/Documentos/Kanvis/falsos positivos 28noviembre")


class HybridArmViewer:
    def __init__(self, master: tk.Tk, path: Path | None) -> None:
        self.master = master
        master.title("HTB híbrido — extender + mano al cuerpo")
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
        self.show_torso_roi = tk.BooleanVar(value=True)

        self._build_menu()
        self._build_layout()
        master.bind("<space>", lambda _e: self.toggle_play())
        master.bind("<Left>", lambda _e: self.step(-1))
        master.bind("<Right>", lambda _e: self.step(1))
        master.bind("<Control-o>", lambda _e: self.open_video())
        master.bind("<Control-Shift-O>", lambda _e: self.open_session_folder())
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
        v.add_checkbutton(label="Esqueleto", variable=self.show_skeleton, command=self.draw)
        v.add_checkbutton(label="ROI torso", variable=self.show_torso_roi, command=self.draw)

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

        self.panel = tk.Text(body, width=36, wrap=tk.WORD, bg="#12141a", fg="#e8eaed", font=("DejaVu Sans", 11))
        self.panel.grid(row=0, column=1, sticky="nsew")
        self.panel.configure(state=tk.DISABLED)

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

            self._session = HybridChunkSession.build(session, progress=prog)
        except (FileNotFoundError, OSError) as exc:
            messagebox.showerror("Error", str(exc))
            self.status_var.set("Error al cargar carpeta.")
            return
        self._mode = "chunks"
        self._play_fps = 3.0
        last = max(0, self._session.n_frames - 1)
        self._index = 0
        self.slider.configure(to=last)
        self.slider.set(0)
        n_chunks = len(discover_chunk_dirs(session))
        self.status_var.set(
            f"CHUNKS · {session.name} · {n_chunks} chunks · {self._session.n_frames} JPEGs · {session}"
        )
        self._write_spans_summary()
        self.draw()

    def _hybrid_list(self):
        if self._mode == "video" and self._track:
            return self._track.frames
        if self._mode == "chunks" and self._session:
            return self._session.frames
        return []

    def _write_spans_summary(self) -> None:
        frames = self._hybrid_list()
        if not frames:
            return
        min_len = 2 if self._mode == "chunks" else max(2, int(round(0.25 * self._play_fps)))
        dt = 1.0 / max(self._play_fps, 1e-6)
        lines = [
            "══ Tramos detectados (híbrido) ══",
            f"Modo: {self._mode.upper()}\n",
        ]
        if self._mode == "chunks":
            lines.append("(Timeline = JPEGs exportados ~3/s; FSM en poses_full del chunk)\n")
        for arm in ("left", "right"):
            es = ARM_ES[arm]
            er = runs_for_arm(frames, arm, "extend", min_len)
            br = runs_for_arm(frames, arm, "body", min_len)
            lines.append(f"\n{es.upper()}:")
            for a, b in er:
                lines.append(f"  EXTENDER  idx{a}–{b}  (~{(b - a + 1) * dt:.2f}s)")
            for a, b in br:
                lines.append(f"  CUERPO    idx{a}–{b}  (~{(b - a + 1) * dt:.2f}s)")
            if not er and not br:
                lines.append("  (sin tramos en esta timeline)")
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
        self._draw_banner(out, fh, i, w, note)
        self._show_bgr(out)
        self._update_panel_live(i, fh, note)

    def _draw_banner(self, frame: np.ndarray, fh, i: int, w: int, note: str) -> None:
        msgs: list[str] = []
        for arm in ("right", "left"):
            if fh.extend.get(arm):
                msgs.append(f"EXTENDIDO {ARM_ES[arm]}")
            if fh.body.get(arm):
                msgs.append(f"MANO AL CUERPO {ARM_ES[arm]}")
        if not msgs:
            msgs.append("sin señal híbrida")
        y0 = 28
        for j, msg in enumerate(msgs[:4]):
            is_body = "CUERPO" in msg
            color = (40, 90, 200) if is_body else (40, 160, 80)
            cv2.rectangle(
                frame, (8, y0 + j * 34 - 22), (min(w - 8, 8 + 14 * len(msg)), y0 + j * 34 + 6), color, -1
            )
            cv2.putText(
                frame,
                msg,
                (14, y0 + j * 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        t = i / max(self._play_fps, 1e-6)
        footer = note if self._mode == "chunks" else f"f{i}  t={format_time(t)}"
        cv2.putText(
            frame,
            footer[:80],
            (14, frame.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    def _update_panel_live(self, i: int, fh, note: str) -> None:
        lines = [
            f"\n── Índice {i} ──\n",
            f"{note or '—'}\n",
            f"motion torso: {fh.torso_motion:.4f}\n\n",
        ]
        for arm in ("right", "left"):
            es = ARM_ES[arm]
            lines.append(
                f"{es}:  EXTENDER={'SÍ' if fh.extend.get(arm) else 'no'}"
                f"   CUERPO={'SÍ' if fh.body.get(arm) else 'no'}\n"
            )
            ax = fh.axis.get(arm, float("nan"))
            ax_s = f"{ax:.3f}" if np.isfinite(ax) else "—"
            E = fh.E.get(arm)
            e_s = f"{E:.2f}" if E is not None else "—"
            lines.append(f"  eje={ax_s}  E={e_s}  fase={fh.phase.get(arm)}\n")
            if fh.wrist_in_torso.get(arm):
                lines.append("  muñeca dentro ROI torso\n")
        self.panel.configure(state=tk.NORMAL)
        text_all = self.panel.get("1.0", tk.END)
        if "── Índice" in text_all:
            head = text_all.split("── Índice")[0]
            self.panel.delete("1.0", tk.END)
            self.panel.insert(tk.END, head.rstrip() + "\n")
        else:
            self.panel.delete("1.0", tk.END)
            self.panel.insert(tk.END, text_all.split("──")[0] if "──" in text_all else "")
        self.panel.insert(tk.END, "".join(lines))
        self.panel.configure(state=tk.DISABLED)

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