# har_frames

Pruebas **vídeo + imagen** para contacto mano/bolsillo (capa aparte del HAR por esqueleto).

## Visor tkinter

```bash
cd /home/debian/dev/Proyectos/HAR_v2/har
.venv/bin/python3 ../har_frames/pocket_hand_viewer_tk.py
.venv/bin/python3 ../har_frames/pocket_hand_viewer_tk.py /ruta/clip_buffer.mp4
```

Carga `merged.npy` (o `poses_full.npy`) del mismo directorio que el mp4.

- **Verde**: ROI bolsillo (rectángulo; mismo centro que `pocket_filter`).
- **Cian**: anillo `r_near` en píxeles.
- **Rojo/naranja**: región de la **mano** (muñeca + antebrazo).
- **Magenta**: intersección mano ∩ bolsillo (solapamiento 2D).

### Interfaz

- **Menú Archivo**: abrir vídeo / npy, salir (`Ctrl+O`, `Ctrl+Q`).
- **Menú Reproducción**: play, frames, inicio/fin.
- **Menú Ver**: vídeo, esqueleto 8 kp, etiquetas, bbox persona, bbox bolsillo/mano, solapamiento.
- **Barra**: play, paso, FPS repro, ir a frame.
- **Slider** + Espacio / flechas / Home / End.

- **Ver → Coords píxeles**: `vídeo 0–1` (Kanvis, default) o `HAR`.
- Usa `playback_poses.json` cuando existe (1 fila = 1 frame mp4); si no, `merged.npy` + `pose_offset` de `meta.json`.

API: `regions.py`, `kanvis_sync.py`, `pose_pixels.py`.