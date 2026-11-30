#!/usr/bin/env python3
"""
Visor har_frames: menú, reproductor, esqueleto, bbox bolsillo/mano.

  cd har && .venv/bin/python3 ../har_frames/pocket_hand_viewer_tk.py [clip.mp4]
"""
from __future__ import annotations

import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

HAR_DIR = Path(__file__).resolve().parents[1] / "har"
if str(HAR_DIR) not in sys.path:
    sys.path.insert(0, str(HAR_DIR))
FRAMES_DIR = Path(__file__).resolve().parent
if str(FRAMES_DIR) not in sys.path:
    sys.path.insert(0, str(FRAMES_DIR))

from har_actions.pose import fps_and_video, frame_aspect, format_time
from kanvis_sync import SessionAlign
from overlay import draw_person_bbox, draw_skeleton, person_bbox_xyxy
from pocket_filter.io import load_poses_array
from regions import regions_for_frame

DEFAULT_BROWSE = Path("/home/debian/Documentos/Kanvis/falsos positivos 28noviembre")


def _find_poses(video: Path) -> Path | None:
    for name in ("merged.npy", "poses_full.npy"):
        p = video.parent / name
        if p.is_file():
            return p
    chunks = sorted(video.parent.glob("chunk_*/poses_full.npy"))
    return chunks[0] if chunks else None


def _draw_regions_pil(
    frame_bgr: np.ndarray,
    reg,
    *,
    show_pocket: bool,
    show_hand: bool,
    show_overlap: bool,
) -> np.ndarray:
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img, "RGBA")
    if not reg.ok:
        draw.text((12, 36), reg.reason or "sin geometría", fill=(255, 200, 120))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    overlap_pairs = {(h, p) for h, p, _ in reg.overlaps}

    if show_pocket:
        for box, (rad, side), (cx, cy, _) in zip(
            reg.pockets, reg.pocket_radii_px, reg.pocket_centers_px
        ):
            draw.rectangle(box.xyxy(), outline=(80, 255, 120), width=3)
            draw.rectangle(box.xyxy(), fill=(80, 255, 120, 50))
            draw.ellipse(
                (cx - rad, cy - rad, cx + rad, cy + rad),
                outline=(0, 255, 255),
                width=2,
            )
            draw.text((box.x0 + 4, box.y0 + 2), f"BOLSILLO {side}", fill=(180, 255, 200))

    if show_hand:
        for box in reg.hands:
            hit = (box.side, box.side) in overlap_pairs or any(
                box.side == h for h, _, _ in reg.overlaps
            )
            outline = (255, 100, 255) if hit else (255, 140, 80)
            draw.rectangle(box.xyxy(), outline=outline, width=3)
            draw.rectangle(box.xyxy(), fill=(*outline, 55))
            draw.text((box.x0 + 4, box.y1 - 20), f"MANO {box.side}", fill=(255, 230, 210))

    if show_overlap:
        for hand in reg.hands:
            for pocket in reg.pockets:
                if (hand.side, pocket.side) not in overlap_pairs:
                    continue
                x0 = max(hand.x0, pocket.x0)
                y0 = max(hand.y0, pocket.y0)
                x1 = min(hand.x1, pocket.x1)
                y1 = min(hand.y1, pocket.y1)
                if x1 > x0 and y1 > y0:
                    draw.rectangle((x0, y0, x1, y1), fill=(255, 0, 255, 150))

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


class PocketHandViewer:
    def __init__(self, master: tk.Tk, video_path: Path | None) -> None:
        self.master = master
        master.title("har_frames — contacto 2D bolsillo / mano")
        master.geometry("1320x860")
        master.minsize(960, 640)

        self.video_path: Path | None = None
        self.poses_path: Path | None = None
        self.poses: np.ndarray | None = None
        self.aspect = 16.0 / 9.0
        self.play_fps = 12.0
        self.clip_fps = 12.0
        self._cap: cv2.VideoCapture | None = None
        self._frame_count = 0
        self._index = 0
        self._playing = False
        self._after_id: str | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._slider_drag = False
        self._align: SessionAlign | None = None
        self._video_fps = 12.0
        self._pose_note = ""
        self.coord_mode_var = tk.StringVar(value="video")
        self._inference_imgsz = 640

        self.show_video = tk.BooleanVar(value=True)
        self.show_skeleton = tk.BooleanVar(value=True)
        self.show_kp_labels = tk.BooleanVar(value=False)
        self.show_person_bbox = tk.BooleanVar(value=True)
        self.show_pocket = tk.BooleanVar(value=True)
        self.show_hand = tk.BooleanVar(value=True)
        self.show_overlap = tk.BooleanVar(value=True)

        self._build_menu()
        self._build_toolbar()
        self._build_body()
        self._build_transport()

        master.bind("<space>", lambda _e: self.toggle_play())
        master.bind("<Left>", lambda _e: self.step(-1))
        master.bind("<Right>", lambda _e: self.step(1))
        master.bind("<Home>", lambda _e: self.goto_frame(0))
        master.bind("<End>", lambda _e: self.goto_frame(max(0, self._n_frames() - 1)))
        master.protocol("WM_DELETE_WINDOW", self._on_close)

        if video_path and video_path.is_file():
            self.load_bundle(video_path)

    def _build_menu(self) -> None:
        menubar = tk.Menu(self.master)
        self.master.config(menu=menubar)

        file_m = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Archivo", menu=file_m)
        file_m.add_command(label="Abrir vídeo…", accelerator="Ctrl+O", command=self.open_video)
        file_m.add_command(label="Abrir poses (npy)…", command=self.open_npy)
        file_m.add_separator()
        file_m.add_command(label="Salir", accelerator="Ctrl+Q", command=self._on_close)

        play_m = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Reproducción", menu=play_m)
        play_m.add_command(label="Play / Pausa", accelerator="Espacio", command=self.toggle_play)
        play_m.add_command(label="Frame anterior", accelerator="←", command=lambda: self.step(-1))
        play_m.add_command(label="Frame siguiente", accelerator="→", command=lambda: self.step(1))
        play_m.add_separator()
        play_m.add_command(label="Ir al inicio", accelerator="Home", command=lambda: self.goto_frame(0))
        play_m.add_command(label="Ir al final", accelerator="End", command=lambda: self.goto_frame(-1))

        view_m = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Ver", menu=view_m)

        def _toggle(var: tk.BooleanVar):
            return lambda: (var.set(not var.get()), self.draw())

        view_m.add_checkbutton(
            label="Imagen vídeo",
            variable=self.show_video,
            command=self.draw,
        )
        view_m.add_checkbutton(
            label="Esqueleto (8 kp)",
            variable=self.show_skeleton,
            command=self.draw,
        )
        view_m.add_checkbutton(
            label="Etiquetas keypoints",
            variable=self.show_kp_labels,
            command=self.draw,
        )
        view_m.add_checkbutton(
            label="BBox persona",
            variable=self.show_person_bbox,
            command=self.draw,
        )
        view_m.add_separator()
        view_m.add_checkbutton(label="BBox bolsillo", variable=self.show_pocket, command=self.draw)
        view_m.add_checkbutton(label="BBox mano", variable=self.show_hand, command=self.draw)
        view_m.add_checkbutton(label="Solapamiento 2D", variable=self.show_overlap, command=self.draw)
        view_m.add_separator()
        coords_m = tk.Menu(view_m, tearoff=0)
        view_m.add_cascade(label="Coords píxeles", menu=coords_m)
        for mode, label in (
            ("video", "vídeo 0–1 (Kanvis)"),
            ("har", "HAR (×aspect·altura)"),
            ("letterbox", "YOLO letterbox (imgsz)"),
        ):
            coords_m.add_radiobutton(
                label=label,
                variable=self.coord_mode_var,
                value=mode,
                command=self.draw,
            )

        help_m = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Ayuda", menu=help_m)
        help_m.add_command(label="Atajos", command=self._show_help)

        self.master.bind("<Control-o>", lambda _e: self.open_video())
        self.master.bind("<Control-q>", lambda _e: self._on_close())

    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self.master, padding=4)
        bar.pack(fill=tk.X)
        ttk.Button(bar, text="▶ Play", command=self.toggle_play).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="◀", width=3, command=lambda: self.step(-1)).pack(side=tk.LEFT)
        ttk.Button(bar, text="▶", width=3, command=lambda: self.step(1)).pack(side=tk.LEFT)
        ttk.Label(bar, text="FPS:").pack(side=tk.LEFT, padx=(12, 2))
        self.fps_var = tk.DoubleVar(value=12.0)
        ttk.Spinbox(bar, from_=1, to=60, width=5, textvariable=self.fps_var).pack(side=tk.LEFT)
        ttk.Label(bar, text="Ir a frame:").pack(side=tk.LEFT, padx=(16, 2))
        self.goto_var = tk.StringVar()
        ent = ttk.Entry(bar, textvariable=self.goto_var, width=8)
        ent.pack(side=tk.LEFT)
        ent.bind("<Return>", lambda _e: self._goto_from_entry())
        ttk.Button(bar, text="Ir", command=self._goto_from_entry).pack(side=tk.LEFT, padx=2)
        self.path_var = tk.StringVar(value="(sin clip)")
        ttk.Label(bar, textvariable=self.path_var).pack(side=tk.LEFT, padx=12)

    def _build_body(self) -> None:
        body = ttk.Frame(self.master, padding=8)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=0, minsize=300)
        body.rowconfigure(0, weight=1)
        self.canvas = tk.Label(body, bg="#101014")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.canvas.bind("<Configure>", lambda _e: self.draw())
        self.info = tk.Text(
            body, width=38, height=24, bg="#14161a", fg="#d8dce8", wrap=tk.WORD, font=("DejaVu Sans Mono", 10)
        )
        self.info.grid(row=0, column=1, sticky="nsew")
        sb = ttk.Scrollbar(body, orient=tk.VERTICAL, command=self.info.yview)
        sb.grid(row=0, column=2, sticky="ns")
        self.info.configure(yscrollcommand=sb.set)

    def _build_transport(self) -> None:
        bottom = ttk.Frame(self.master, padding=(8, 4))
        bottom.pack(fill=tk.X)
        self.slider = ttk.Scale(
            bottom,
            from_=0,
            to=0,
            orient=tk.HORIZONTAL,
            command=self._on_slider,
        )
        self.slider.pack(fill=tk.X)
        self.status_var = tk.StringVar(value="")
        ttk.Label(self.master, textvariable=self.status_var, padding=(8, 6)).pack(fill=tk.X)
        self.play_btn = None

    def _show_help(self) -> None:
        messagebox.showinfo(
            "har_frames",
            "Archivo → Abrir vídeo (busca merged.npy junto al mp4).\n\n"
            "Espacio: play/pausa\n"
            "← →: un frame\n"
            "Home / End: inicio / fin\n\n"
            "Ver: capas esqueleto, bbox persona, bolsillo, mano, solapamiento.",
        )

    def _on_close(self) -> None:
        self._stop_play()
        if self._cap is not None:
            self._cap.release()
        self.master.destroy()

    def open_video(self) -> None:
        initial = str(self.video_path.parent if self.video_path else DEFAULT_BROWSE)
        path = filedialog.askopenfilename(
            title="Abrir vídeo",
            initialdir=initial,
            filetypes=[("Vídeo MP4", "*.mp4"), ("Todos", "*.*")],
        )
        if path:
            self.load_bundle(Path(path))

    def open_npy(self) -> None:
        initial = str(self.poses_path.parent if self.poses_path else DEFAULT_BROWSE)
        path = filedialog.askopenfilename(
            title="Abrir poses",
            initialdir=initial,
            filetypes=[("NumPy", "*.npy")],
        )
        if path:
            self.poses_path = Path(path)
            self.poses, _ = load_poses_array(self.poses_path)
            self.clip_fps, vid = fps_and_video(self.poses_path)
            if vid:
                self.aspect = frame_aspect(vid)
            self.play_fps = float(self.clip_fps)
            self.fps_var.set(self.play_fps)
            self._sync_slider()
            self.draw()

    def load_bundle(self, video: Path) -> None:
        self._stop_play()
        if self._cap is not None:
            self._cap.release()
        self.video_path = video
        poses_path = _find_poses(video)
        if poses_path is None:
            messagebox.showwarning(
                "Sin poses",
                "No hay merged.npy / poses_full.npy junto al vídeo.\n"
                "Usa Archivo → Abrir poses.",
            )
            self.poses = None
            self.poses_path = None
        else:
            self.poses_path = poses_path
            self.poses, _ = load_poses_array(poses_path)
            self.clip_fps, _ = fps_and_video(poses_path)
            meta = video.parent / "meta.json"
            if meta.is_file():
                try:
                    data = json.loads(meta.read_text(encoding="utf-8"))
                    sync = data.get("frontend_playback", {}).get("sync") or {}
                    if sync.get("pose_fps"):
                        self.clip_fps = float(sync["pose_fps"])
                except (json.JSONDecodeError, OSError, TypeError):
                    pass
        self.aspect = frame_aspect(video)
        self.play_fps = float(self.clip_fps)
        self.fps_var.set(self.play_fps)
        self._cap = cv2.VideoCapture(str(video))
        self._frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        self._video_fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or float(self.clip_fps)
        self._align = SessionAlign.from_bundle(
            video,
            self.poses,
            video_fps=self._video_fps,
            pose_fps=float(self.clip_fps),
            n_video_frames=self._frame_count,
        )
        if self._align is not None:
            self._align.content_v1 = max(
                self._align.content_v0,
                min(self._align.content_v1, max(0, self._frame_count - 1)),
            )
            self._inference_imgsz = int(self._align.inference_imgsz)
            if self._align.poses_playback is not None or (
                self._align.coordinate_space == "normalized_0_1"
            ):
                self.coord_mode_var.set("video")
            elif self._inference_imgsz == 640 and poses_path and poses_path.name != "poses_full.npy":
                self.coord_mode_var.set("letterbox")
        self._index = self._align.content_v0 if self._align else 0
        src = self._align.pose_source if self._align else "—"
        self.path_var.set(
            f"{video.name}  +  {poses_path.name if poses_path else '—'}  [{src}]"
        )
        self._sync_slider()
        self.draw()

    def _sync_slider(self) -> None:
        last = max(0, self._n_frames() - 1)
        self.slider.configure(to=last)
        v0, _v1 = self._content_range()
        self._index = int(np.clip(self._index, v0, last))
        self.slider.set(self._index)

    def _n_frames(self) -> int:
        return max(1, self._frame_count)

    def _content_range(self) -> tuple[int, int]:
        if self._align is not None:
            return self._align.content_v0, self._align.content_v1
        return 0, max(0, self._n_frames() - 1)

    def _read_frame(self, i: int) -> np.ndarray | None:
        if self._cap is None or not self._cap.isOpened():
            return None
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = self._cap.read()
        return frame if ok else None

    def _pose_at(self, i: int) -> np.ndarray | None:
        if self._align is not None:
            pose, note, coord_hint = self._align.pose_for_video_frame(i)
            if coord_hint:
                self.coord_mode_var.set(coord_hint)
            self._pose_note = note
            return pose
        if self.poses is None or i < 0 or i >= len(self.poses):
            self._pose_note = "sin align"
            return None
        self._pose_note = f"merged fila {i} (sin sync)"
        return self.poses[i]

    def _on_slider(self, value: str) -> None:
        self._index = int(round(float(value)))
        if not self._playing:
            self.draw()

    def step(self, delta: int) -> None:
        v0, v1 = self._content_range()
        self._index = int(np.clip(self._index + delta, v0, v1))
        self.slider.set(self._index)
        self.draw()

    def goto_frame(self, index: int) -> None:
        v0, v1 = self._content_range()
        if index < 0:
            index = v1
        self._index = int(np.clip(index, v0, v1))
        self.slider.set(self._index)
        self.draw()

    def _goto_from_entry(self) -> None:
        text = (self.goto_var.get() or "").strip().lower().lstrip("f")
        if not text:
            return
        try:
            self.goto_frame(int(text))
        except ValueError:
            messagebox.showwarning("Frame", "Indica un número de frame (ej. 159).")

    def _playback_fps(self) -> float:
        try:
            return float(np.clip(float(self.fps_var.get()), 1.0, 60.0))
        except (tk.TclError, ValueError, TypeError):
            return float(self.play_fps)

    def toggle_play(self) -> None:
        if self._cap is None:
            return
        self._playing = not self._playing
        if self._playing:
            v0, v1 = self._content_range()
            if self._index >= v1:
                self.goto_frame(v0)
            self._tick()
        else:
            self._stop_play()

    def _stop_play(self) -> None:
        if self._after_id:
            self.master.after_cancel(self._after_id)
            self._after_id = None
        self._playing = False

    def _tick(self) -> None:
        if not self._playing:
            return
        last = max(0, self._n_frames() - 1)
        _, v1 = self._content_range()
        if self._index >= v1:
            self._stop_play()
            return
        self._index += 1
        self.slider.set(self._index)
        self.draw()
        delay = int(1000 / self._playback_fps())
        self._after_id = self.master.after(delay, self._tick)

    def draw(self) -> None:
        i = self._index
        pose = self._pose_at(i)
        raw = self._read_frame(i)
        if raw is None and pose is None:
            blank = np.zeros((480, 854, 3), dtype=np.uint8)
            self._show_image(blank, "Abre un vídeo (Archivo → Abrir vídeo).")
            return

        if raw is None:
            h, w = 720, 1280
            frame = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            frame = raw.copy()

        if not self.show_video.get():
            frame[:] = (16, 16, 20)

        h, w = frame.shape[:2]
        coord_mode = self.coord_mode_var.get() or "video"
        imgsz = int(self._inference_imgsz)
        t_vid = i / max(self._video_fps, 1e-6)
        lines = [
            f"══ Vídeo f{i} ══",
            f"t_vídeo ≈ {format_time(t_vid)}",
            f"Alineación: {self._pose_note or '—'}",
        ]
        if self._align is not None:
            lines.append(f"Origen poses: {self._align.pose_source}")
            off = 0.0
            if self._align.sync:
                raw = self._align.sync.get("pose_offset_seconds")
                if raw is not None:
                    off = float(raw)
            lines.append(f"pose_offset ≈ {off:.2f}s")

        if pose is not None:
            if self.show_skeleton.get():
                draw_skeleton(
                    frame,
                    pose,
                    aspect=float(self.aspect),
                    show_labels=self.show_kp_labels.get(),
                    coord_mode=coord_mode,
                    imgsz=imgsz,
                )
            if self.show_person_bbox.get():
                bbox = person_bbox_xyxy(
                    pose,
                    w=w,
                    h=h,
                    aspect=float(self.aspect),
                    coord_mode=coord_mode,
                    imgsz=imgsz,
                )
                draw_person_bbox(frame, bbox)
                if bbox:
                    lines.append(f"BBox persona: {bbox}")

            reg = regions_for_frame(
                pose,
                frame_w=w,
                frame_h=h,
                aspect=float(self.aspect),
                coord_mode=coord_mode,
                imgsz=imgsz,
            )
            lines.append(f"Geometría torso: {'ok' if reg.ok else reg.reason}")
            frame = _draw_regions_pil(
                frame,
                reg,
                show_pocket=self.show_pocket.get(),
                show_hand=self.show_hand.get(),
                show_overlap=self.show_overlap.get(),
            )
            for box in reg.hands:
                lines.append(f"MANO {box.side}: {box.xyxy()}")
            for box in reg.pockets:
                lines.append(f"BOLSILLO {box.side}: {box.xyxy()}")
            if reg.overlaps:
                lines.append("── IoU mano ∩ bolsillo ──")
                for hs, ps, ov in reg.overlaps:
                    tag = "ipsilateral" if hs == ps else "cruzado"
                    lines.append(f"  {hs} ∩ {ps}: {ov:.3f} ({tag})")
            else:
                lines.append("Sin solapamiento 2D en este frame.")
        else:
            cv2.putText(
                frame,
                self._pose_note or "Sin pose",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )
            lines.append("Carga merged.npy con Archivo → Abrir poses.")

        cv2.putText(
            frame,
            f"f{i}",
            (12, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        self._show_image(frame, "\n".join(lines))

    def _show_image(self, bgr: np.ndarray, info: str) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        try:
            max_w = max(320, int(self.canvas.winfo_width()))
            max_h = max(240, int(self.canvas.winfo_height()))
        except tk.TclError:
            max_w, max_h = 960, 640
        scale = min(max_w / pil.width, max_h / pil.height, 1.0)
        if scale < 0.99:
            pil = pil.resize(
                (int(pil.width * scale), int(pil.height * scale)),
                Image.Resampling.BILINEAR,
            )
        self._photo = ImageTk.PhotoImage(pil)
        self.canvas.configure(image=self._photo)
        self.info.delete("1.0", tk.END)
        self.info.insert(tk.END, info)
        last = max(0, self._n_frames() - 1)
        t = i = self._index
        v0, v1 = self._content_range()
        self.status_var.set(
            f"vídeo {t}/{last} (contenido {v0}–{v1})   "
            f"repro {self._playback_fps():.0f} fps   "
            f"vídeo {self._video_fps:.1f} / pose {self.clip_fps:.1f} fps   "
            f"coords {self.coord_mode_var.get()}   aspect {self.aspect:.3f}"
        )


def main() -> None:
    video = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    root = tk.Tk()
    PocketHandViewer(root, video)
    root.mainloop()


if __name__ == "__main__":
    main()