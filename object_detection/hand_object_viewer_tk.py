#!/usr/bin/env python3
"""
Hand-held object viewer (zero-shot experimental).

  cd object_detection
  ../har/.venv/bin/python3 hand_object_viewer_tk.py
  ../har/.venv/bin/python3 hand_object_viewer_tk.py /path/session_uuid/
  ../har/.venv/bin/python3 hand_object_viewer_tk.py /path/clip_buffer.mp4
  ../har/.venv/bin/python3 hand_object_viewer_tk.py /path/triton_clip/   # clip.mp4 + user_0/
"""
from __future__ import annotations

import json
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from handobj.config import load_config
from handobj.io.session_loader import load_session, load_video_clip
from handobj.judges import hoi_detr_judge, owlvit_judge, vlm_judge
from handobj.pipeline import SessionAnalysis, analyze_session, export_json
from handobj.io.video_frames import VideoFrameReader
from handobj.viz.overlay import OverlayDrawOptions, draw_analyzed_frame
from handobj.viz.summary import frame_headline, hand_verdict_line

DEFAULT_BROWSE = Path("/home/debian/Documentos/Kanvis/videos30noviembre")


class HandObjectViewer:
    def __init__(self, master: tk.Tk, path: Path | None) -> None:
        self.master = master
        master.title("Hand object — zero-shot (experimental)")
        master.geometry("1280x840")

        self._analysis: SessionAnalysis | None = None
        self._index = 0
        self._playing = False
        self._after: str | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._frame_reader = VideoFrameReader()
        self._cfg = load_config()
        judges_cfg = self._cfg.get("judges") or {}
        vlm_cfg_on = bool(judges_cfg.get("vlm", {}).get("enabled", False))
        owlvit_cfg_on = bool(judges_cfg.get("owlvit", {}).get("enabled", False))
        hoi_cfg_on = bool(judges_cfg.get("hoi_detr", {}).get("enabled", True))
        self._use_vlm = tk.BooleanVar(value=vlm_cfg_on)
        self._use_owlvit = tk.BooleanVar(value=owlvit_cfg_on)
        self._use_hoi = tk.BooleanVar(value=hoi_cfg_on)
        self._vlm_deps_ok = vlm_judge.available()
        self._owlvit_deps_ok = owlvit_judge.available()
        self._hoi_deps_ok = hoi_detr_judge.available(judges_cfg.get("hoi_detr") or {})
        self._clean_video = tk.BooleanVar(value=False)
        self._clean_video.trace_add("write", lambda *_: self.draw())
        self._strict_info = (
            "Restrictivo: recorte de muñeca → HOI-DETR. "
            "Objeto solo si hay enlace mano→firstobject + bbox. Bolsillo/borroso → sin afirmar."
        )
        self.status_var = tk.StringVar(value="Open a Kanvis session folder or mp4.")
        self.frame_pos_var = tk.StringVar(value="—")

        self._build_ui()
        master.bind("<space>", lambda _e: self.toggle_play())
        master.bind("<Left>", lambda _e: self.step(-1))
        master.bind("<Right>", lambda _e: self.step(1))
        master.bind("n", lambda _e: self.step(1))
        master.bind("p", lambda _e: self.step(-1))
        master.bind("q", lambda _e: self._on_close())
        master.bind("v", lambda _e: self._toggle_clean_video())
        master.protocol("WM_DELETE_WINDOW", self._on_close)

        if path is not None:
            self._open_path(path)

    def _build_ui(self) -> None:
        top = ttk.Frame(self.master, padding=6)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Open session…", command=self.open_session).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Open mp4…", command=self.open_video).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="◀ Anterior", command=lambda: self.step(-1)).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(top, text="Siguiente ▶", command=lambda: self.step(1)).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(top, text="Play/Pause", command=self.toggle_play).pack(side=tk.LEFT, padx=4)
        hoi_label = (
            "HOI-DETR (Hands23)"
            if self._hoi_deps_ok
            else "HOI-DETR (falta env/pesos)"
        )
        self._hoi_cb = ttk.Checkbutton(top, text=hoi_label, variable=self._use_hoi)
        self._hoi_cb.pack(side=tk.LEFT, padx=6)
        if not self._hoi_deps_ok:
            self._hoi_cb.state(("disabled",))
            self._use_hoi.set(False)
        vlm_label = (
            "VLM (Qwen)"
            if self._vlm_deps_ok
            else "VLM (falta: torch+transformers+accelerate)"
        )
        self._vlm_cb = ttk.Checkbutton(top, text=vlm_label, variable=self._use_vlm)
        self._vlm_cb.pack(side=tk.LEFT, padx=6)
        if not self._vlm_deps_ok:
            self._vlm_cb.state(("disabled",))
            self._use_vlm.set(False)
        self._owlvit_cb = ttk.Checkbutton(
            top,
            text="OWLv2 (opcional)",
            variable=self._use_owlvit,
        )
        self._owlvit_cb.pack(side=tk.LEFT, padx=4)
        if not self._owlvit_deps_ok:
            self._owlvit_cb.state(("disabled",))
            self._use_owlvit.set(False)
        ttk.Checkbutton(
            top,
            text="Solo vídeo (sin esqueleto ni cajas · tecla v)",
            variable=self._clean_video,
        ).pack(side=tk.LEFT, padx=8)
        ttk.Label(top, text=self._strict_info, wraplength=520).pack(
            side=tk.LEFT, padx=8
        )
        ttk.Label(top, textvariable=self.status_var).pack(side=tk.LEFT, padx=12)

        body = ttk.Frame(self.master, padding=6)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=1)

        self.canvas = ttk.Label(body)
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        side = ttk.Frame(body)
        side.grid(row=0, column=1, sticky="nsew")
        side.rowconfigure(0, weight=0)
        side.rowconfigure(1, weight=0)
        side.rowconfigure(3, weight=1)
        side.columnconfigure(0, weight=1)

        ttk.Label(side, text="Resumen (frame actual):").grid(row=0, column=0, sticky="w")
        self.summary_panel = tk.Text(
            side,
            width=42,
            height=10,
            wrap=tk.WORD,
            bg="#12141a",
            fg="#e8eaed",
            font=("DejaVu Sans", 12, "bold"),
            relief=tk.FLAT,
            padx=8,
            pady=8,
        )
        self.summary_panel.grid(row=1, column=0, sticky="ew", pady=(4, 8))
        self.summary_panel.configure(state=tk.DISABLED)

        ttk.Label(side, text="JSON técnico:").grid(row=2, column=0, sticky="w", pady=(4, 0))
        self.json_panel = tk.Text(
            side, width=40, height=14, wrap=tk.WORD, bg="#0e1014", fg="#9cdcfe",
            font=("DejaVu Sans Mono", 9),
        )
        self.json_panel.grid(row=3, column=0, sticky="nsew", pady=(4, 0))

        bot = ttk.Frame(self.master, padding=6)
        bot.pack(fill=tk.X)
        nav = ttk.Frame(bot)
        nav.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(nav, text="◀ Anterior", width=12, command=lambda: self.step(-1)).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Label(nav, textvariable=self.frame_pos_var).pack(side=tk.LEFT, padx=8)
        ttk.Button(nav, text="Siguiente ▶", width=12, command=lambda: self.step(1)).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Label(
            nav,
            text="(← → o teclas p / n)",
            foreground="#888888",
        ).pack(side=tk.LEFT, padx=4)
        self.slider = tk.Scale(
            bot, from_=0, to=0, orient=tk.HORIZONTAL, command=self._on_slider
        )
        self.slider.pack(fill=tk.X)

    def open_session(self) -> None:
        p = filedialog.askdirectory(
            initialdir=str(DEFAULT_BROWSE),
            title="Sesión Kanvis (chunk_*) o clip Triton (clip.mp4 + user_*)",
        )
        if p:
            self._load(Path(p))

    def open_video(self) -> None:
        p = filedialog.askopenfilename(
            initialdir=str(DEFAULT_BROWSE),
            filetypes=[("MP4", "*.mp4")],
        )
        if p:
            self._load_video(Path(p))

    def _open_path(self, path: Path) -> None:
        path = path.expanduser().resolve()
        if path.is_file() and path.suffix.lower() == ".mp4":
            self._load_video(path)
        elif path.is_dir():
            self._load(path)

    def _load(self, session_dir: Path) -> None:
        self._stop_play()
        self.status_var.set("Loading session…")
        self.master.update_idletasks()

        def work() -> None:
            try:
                clip = load_session(
                    session_dir,
                    video_sample_fps=self._video_sample_fps(),
                )
                analysis = analyze_session(
                    clip,
                    config=self._cfg,
                    use_owlvit=self._owlvit_effective(),
                    use_vlm=self._vlm_effective(),
                    use_hoi_detr=self._hoi_effective(),
                    progress=lambda i, n: self.master.after(
                        0,
                        lambda: self.status_var.set(f"Analyzing {i}/{n}…"),
                    ),
                )
                self.master.after(0, lambda: self._on_loaded(analysis))
            except Exception as exc:
                self.master.after(
                    0, lambda: messagebox.showerror("Error", str(exc))
                )

        threading.Thread(target=work, daemon=True).start()

    def _load_video(self, video: Path) -> None:
        self._stop_play()
        self.status_var.set("Loading video…")
        try:
            clip = load_video_clip(
                video,
                video_sample_fps=self._video_sample_fps(),
                config=self._cfg,
            )
            analysis = analyze_session(
                clip,
                config=self._cfg,
                use_owlvit=self._owlvit_effective(),
                use_vlm=self._vlm_effective(),
                use_hoi_detr=self._hoi_effective(),
            )
            self._on_loaded(analysis)
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _on_loaded(self, analysis: SessionAnalysis) -> None:
        self._analysis = analysis
        self._index = 0
        n = len(analysis.frames)
        self.slider.configure(to=max(0, n - 1))
        self.slider.set(0)
        out = analysis.clip.session_dir / "outputs_handobj"
        try:
            export_json(analysis, out)
            export_note = str(out / "hand_object_summary.json")
        except OSError as exc:
            export_note = f"(no export: {exc})"
        from collections import Counter

        by_chunk = Counter(af.frame.chunk_id for af in analysis.frames)
        chunks_txt = " ".join(f"{k}:{v}" for k, v in sorted(by_chunk.items()))
        self.status_var.set(
            f"{analysis.clip.session_id} · {n} frames ({chunks_txt}) · "
            f"HOI={'on' if self._hoi_effective() else 'off'} "
            f"VLM={'on' if self._vlm_effective() else 'off'} "
            f"OWL={'on' if self._owlvit_effective() else 'off'} · {export_note}"
        )
        self.draw()

    def _video_sample_fps(self) -> float | None:
        loader = self._cfg.get("loader") or {}
        raw = loader.get("video_sample_fps", 6.0)
        if raw is None:
            return None
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return 3.0
        return v if v > 0 else None

    def _vlm_effective(self) -> bool:
        return bool(self._use_vlm.get() and self._vlm_deps_ok)

    def _hoi_effective(self) -> bool:
        return bool(self._use_hoi.get() and self._hoi_deps_ok)

    def _owlvit_effective(self) -> bool:
        return bool(self._use_owlvit.get() and self._owlvit_deps_ok)

    def _n(self) -> int:
        return len(self._analysis.frames) if self._analysis else 0

    def draw(self) -> None:
        if not self._analysis or not self._analysis.frames:
            return
        i = int(np.clip(self._index, 0, self._n() - 1))
        af = self._analysis.frames[i]
        bgr = self._frame_reader.read(af.frame.image_path, af.frame.pose_index)
        if bgr is None:
            return
        if self._clean_video.get():
            overlay_opts = OverlayDrawOptions(
                skeleton=False,
                person_bbox=False,
                hand_roi=False,
                obj_bbox=False,
                on_video_text=False,
            )
        else:
            overlay_opts = None
        out = draw_analyzed_frame(af, bgr, options=overlay_opts)
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        disp_w = min(960, pil.width)
        scale = disp_w / pil.width
        pil = pil.resize((disp_w, int(pil.height * scale)), Image.Resampling.BILINEAR)
        self._photo = ImageTk.PhotoImage(pil)
        self.canvas.configure(image=self._photo)

        row = {
            "frame": af.frame.frame_idx_global,
            "chunk": af.frame.chunk_id,
            "ts_s": round(af.frame.ts_ms / 1000.0, 2),
        }
        for side, fused in (("left", af.left), ("right", af.right)):
            if fused:
                row[side] = {
                    "label": fused.label,
                    "score": round(fused.score, 3),
                    "bbox": list(fused.obj_bbox_xyxy) if fused.obj_bbox_xyxy else None,
                    "judges": {
                        k: {
                            "label": v.label,
                            "score": round(v.score, 3),
                            **(
                                {
                                    "contact": (v.extra or {}).get("contact_state"),
                                    "hand_score": (v.extra or {}).get("hand_score"),
                                }
                                if k == "hoi_detr"
                                else {}
                            ),
                        }
                        for k, v in fused.judges.items()
                    },
                }
        ev_preview = self._events_preview_for_index(i)
        row["wrist_zones"] = {
            "left": getattr(af, "left_wrist_zone", "unknown"),
            "right": getattr(af, "right_wrist_zone", "unknown"),
        }
        panel = {
            "hand_object_frame": row,
            "events_preview": ev_preview,
        }
        self._update_summary_panel(af)
        self._update_frame_pos_label(i, af)
        self.json_panel.delete("1.0", tk.END)
        self.json_panel.insert(tk.END, json.dumps(panel, indent=2))

    def _events_preview_for_index(self, timeline_idx: int) -> list[dict]:
        if not self._analysis:
            return []
        out: list[dict] = []
        for e in self._analysis.events[:12]:
            ev = e.evidence or {}
            last_hold = ev.get("last_hold_idx")
            disp = ev.get("disappearance_idx")
            in_segment = (
                timeline_idx >= int(ev.get("segment_start_idx", -1))
                and timeline_idx <= int(last_hold if last_hold is not None else -1)
            )
            near_loss = disp is not None and abs(timeline_idx - int(disp)) <= 2
            out.append(
                {
                    "hand": e.hand,
                    "type": e.event_type,
                    "from_s": round(e.start_ts_ms / 1000.0, 2),
                    "to_s": round(e.end_ts_ms / 1000.0, 2),
                    "highlights_current_frame": in_segment or near_loss,
                    "first_seen_frame_idx": ev.get("first_seen_frame_idx"),
                    "last_seen_frame_idx": ev.get("last_seen_frame_idx"),
                    "object_track_merged": ev.get("object_track_merged"),
                    "bridged_gaps": ev.get("bridged_internal_gaps"),
                    "last_bbox": ev.get("last_bbox"),
                    "last_wrist_zone": ev.get("last_wrist_zone"),
                    "wrist_zone_at_loss": ev.get("wrist_zone_at_loss"),
                    "wrist_zone_at_loss_dominant": ev.get(
                        "wrist_zone_at_loss_dominant"
                    ),
                    "pocket_sides_during_hold": ev.get("pocket_sides_during_hold"),
                    "after_empty_frames": ev.get("after_empty"),
                }
            )
        return out

    def _update_summary_panel(self, af) -> None:
        headline = frame_headline(
            af.left,
            af.right,
            left_roi_ok=af.left_roi is not None,
            right_roi_ok=af.right_roi is not None,
        )
        self.summary_panel.tag_configure("head", foreground="#7cfc7c")
        self.summary_panel.tag_configure("hold", foreground="#7cfc7c")
        self.summary_panel.tag_configure("empty", foreground="#b0b0b0")
        self.summary_panel.tag_configure("unk", foreground="#6eb5ff")
        self.summary_panel.tag_configure("meta", foreground="#888888", font=("DejaVu Sans", 10))
        self.summary_panel.configure(state=tk.NORMAL)
        self.summary_panel.delete("1.0", tk.END)
        self.summary_panel.insert(tk.END, headline + "\n\n", "head")
        for side, fused, roi in (
            ("left", af.left, af.left_roi),
            ("right", af.right, af.right_roi),
        ):
            short, det = hand_verdict_line(side, fused, roi_missing=roi is None)
            tag = "unk"
            if "CON OBJETO" in short:
                tag = "hold"
            elif "SIN OBJETO" in short:
                tag = "empty"
            self.summary_panel.insert(tk.END, short + "\n", tag)
            self.summary_panel.insert(tk.END, det + "\n\n", "meta")
        meta = (
            f"{af.frame.chunk_id} · frame {af.frame.frame_idx_global} · "
            f"t = {af.frame.ts_ms / 1000.0:.2f} s · "
            f"zonas μñeca L={getattr(af, 'left_wrist_zone', '?')} "
            f"R={getattr(af, 'right_wrist_zone', '?')}"
        )
        self.summary_panel.insert(tk.END, meta, "meta")
        if self._analysis:
            idx = self._index
            for e in self._analysis.events:
                ev = e.evidence or {}
                lh = ev.get("last_hold_idx")
                if lh is None or idx != int(lh):
                    continue
                dom = ev.get("wrist_zone_at_loss_dominant")
                loss_z = ev.get("wrist_zone_at_loss")
                self.summary_panel.insert(
                    tk.END,
                    (
                        f"\nÚltima vista objeto ({e.hand}): "
                        f"f{ev.get('last_seen_frame_idx')} · "
                        f"zona {ev.get('last_wrist_zone')} · "
                        f"pérdida→{loss_z}"
                        + (f" (dom. {dom})" if dom else "")
                        + f" · {e.event_type}"
                    ),
                    "meta",
                )
                break
        self.summary_panel.configure(state=tk.DISABLED)

    def _on_slider(self, val: str) -> None:
        self._stop_play()
        self._index = int(float(val))
        self.draw()

    def step(self, d: int, *, autoplay: bool = False) -> None:
        if not self._analysis:
            return
        if not autoplay:
            self._stop_play()
        self._index = int(np.clip(self._index + d, 0, self._n() - 1))
        self.slider.set(self._index)
        self.draw()

    def _update_frame_pos_label(self, i: int, af) -> None:
        n = self._n()
        t = af.frame.ts_ms / 1000.0
        vid_i = getattr(af.frame, "video_frame_index", af.frame.pose_index)
        self.frame_pos_var.set(
            f"Frame {i + 1}/{n}  ·  t={t:.2f}s  ·  vídeo f{vid_i}"
        )

    def _toggle_clean_video(self) -> None:
        self._clean_video.set(not self._clean_video.get())

    def toggle_play(self) -> None:
        if not self._analysis:
            return
        self._playing = not self._playing
        if self._playing:
            self._tick()
        else:
            self._stop_play()

    def _tick(self) -> None:
        if not self._playing or not self._analysis:
            return
        fps = max(1.0, float(self._analysis.clip.export_fps))
        delay = int(1000.0 / fps)
        if self._index >= self._n() - 1:
            self._playing = False
            return
        self.step(1, autoplay=True)
        self._after = self.master.after(delay, self._tick)

    def _stop_play(self) -> None:
        self._playing = False
        if self._after:
            self.master.after_cancel(self._after)
            self._after = None

    def _on_close(self) -> None:
        self._stop_play()
        self._frame_reader.close()
        try:
            hoi_detr_judge.shutdown()
        except Exception:
            pass
        self.master.destroy()


def main() -> None:
    arg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    root = tk.Tk()
    HandObjectViewer(root, arg)
    root.mainloop()


if __name__ == "__main__":
    main()