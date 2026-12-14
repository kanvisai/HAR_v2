"""Norm 0–1 → píxeles (vídeo Kanvis, HAR con aspect, o YOLO letterbox)."""


def letterbox_params(frame_w: int, frame_h: int, imgsz: int) -> tuple[float, int, int]:
    scale = min(imgsz / max(frame_w, 1), imgsz / max(frame_h, 1))
    new_w = int(round(frame_w * scale))
    new_h = int(round(frame_h * scale))
    pad_x = (imgsz - new_w) // 2
    pad_y = (imgsz - new_h) // 2
    return scale, pad_x, pad_y


def norm_to_pixel(
    x: float,
    y: float,
    *,
    frame_w: int,
    frame_h: int,
    aspect: float,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> tuple[int, int]:
    if coord_mode == "har":
        return int(round(x * aspect * frame_h)), int(round(y * frame_h))
    if coord_mode == "letterbox":
        scale, pad_x, pad_y = letterbox_params(frame_w, frame_h, imgsz)
        px = x * imgsz
        py = y * imgsz
        return (
            int(round((px - pad_x) / max(scale, 1e-9))),
            int(round((py - pad_y) / max(scale, 1e-9))),
        )
    # Algunos exports guardan píxeles nativos en poses_full (no 0–1).
    if (
        max(abs(x), abs(y)) > 1.5
        and abs(x) <= frame_w * 1.05
        and abs(y) <= frame_h * 1.05
    ):
        return int(round(x)), int(round(y))
    return int(round(x * frame_w)), int(round(y * frame_h))