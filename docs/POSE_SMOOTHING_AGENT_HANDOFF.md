# Resumen — suavizado y estabilización de esqueleto (HAR_v2)

> Texto de handoff para otro agente / equipo.  
> **Estado:** experimental, offline. **No** integrado en HAR v3 / C3 en producción.

---

## 1. Contexto

Kanvis entrega `poses_full.npy` (YOLO26s-pose, ~12 fps): forma `(T, 8, 2)` o `(T, 8, 3)` (xy + conf opcional). Hay **jitter** en muñecas/codos y **traslación global** del torso que ensucia cinemática HAR y la revisión visual.

Se montó **herramienta offline** para comparar **crudo vs filtrado** y exportar `.npy` suavizado antes de análisis.

---

## 2. Artefactos

| Componente | Ruta | Rol |
|------------|------|-----|
| Visor Tk | `har/pose_smooth_compare_tk.py` | Izquierda original, derecha filtrado; slider; play; guardar npy |
| Pipeline mediana + estabilización | `har/har_actions/pose.py` → `smooth()`, `smooth_poses_pipeline()` | Cadena composable clásica |
| Pipeline Kalman | `har/har_actions/pose_filters.py` → `smooth_poses(..., method="kalman", profile=train\|viz)` | Kalman + suavizador RTS por grupos de joints |
| Documentación | `docs/POSE_SKELETON_SMOOTHING.md` | Matemática, tuning, limitaciones |
| Carga poses | `har/pocket_filter/io.py` | Conf &lt; umbral → NaN (filtro es **pre-HAR**) |

**Esqueleto 8 joints:** hombros, codos, muñecas, caderas (índices 0–7).  
**Core torso:** índices `0, 1, 6, 7`.

---

## 3. Dos métodos en el visor

El combo **「Método」** en la GUI elige:

### 3.1 `median` (mediana temporal + estabilización opcional)

Entrada: `smooth_poses_pipeline(poses, window=w, stabilize=on/off)`.

1. **Mediana** deslizante por joint (ventana impar, `nanmedian`; bordes sin inventar datos).
2. Si **stabilize=ON:**
   - **Corrección deriva de cadera:** EMA del centro de caderas; traslación global de todos los joints válidos en el frame.
   - **EMA solo en core** (hombros/caderas); codos/muñecas **no** pasan por ese EMA.
   - **Quiet torso:** FSM con histéresis sobre movimiento del core; en “quiet” solo se estabiliza torso; **brazos siguen crudos** (evita slow-motion en gestos).
3. **Máscara anti-fantasma:** si el frame raw tiene &lt; 4 joints válidos → todo NaN en salida.

**GUI:** ventana mediana (p. ej. 3 o 5), checkbox estabilización.

**Partida típica @ 12 fps:**

- `w=5` + stabilize ON → revisión estática / falsos positivos.
- `w=3` + stabilize OFF → gestos rápidos (bolsillo).

### 3.2 `kalman_train` / `kalman_viz` (Kalman + RTS)

Implementación en `pose_filters.py`:

- Escala en **longitudes de torso** (invariante a distancia).
- Validez/confianza, rechazo de **picos** anatómicamente raros, cortes por salto de torso (cambio ID).
- **Kalman velocidad constante** por joint con **ruido de proceso adaptativo** a velocidad (grupos core / codo / muñeca).
- **R de observación** según confianza del detector.
- Perfiles **`train`** vs **`viz`** (más quietud en reposo en viz; misma idea de respuesta rápida en gestos).

El visor llama `kalman_smooth_poses(..., profile="viz"|"train")` y muestra `out["filtered"]`.

---

## 4. Uso

```bash
cd HAR_v2/har
.venv/bin/python3 pose_smooth_compare_tk.py
.venv/bin/python3 pose_smooth_compare_tk.py /ruta/poses_full.npy
```

También **mp4 + npy** asociado (`merged.npy` o `poses_full.npy` en la misma carpeta).

**Export sin GUI:**

```bash
.venv/bin/python3 pose_smooth_compare_tk.py /ruta/poses_full.npy --save --window 5
.venv/bin/python3 pose_smooth_compare_tk.py /ruta/poses_full.npy --save --stabilize --window 5
```

Salida típica: `poses_full_smoothed_w5.npy` o `poses_full_smoothed_w5_stab.npy`.  
Si el input tiene canal conf, se **conserva** al guardar.

---

## 5. Comportamiento del visor

- Comparación **lado a lado**; muñecas resaltadas (sensibles a bolsillo).
- **Rango de play:** solo frames con ≥ 4 joints válidos (`content_frame_range()`).
- FPS de visualización por defecto **12** (independiente del meta del clip).
- Recalcula filtrado al cambiar método, ventana o estabilización.

Atajos habituales: espacio play/pausa, flechas, `Ctrl+S` guardar, `Q` salir.

---

## 6. Diseño importante (mediana + stab)

Se **descartó** EMA + quiet sobre **todos** los joints porque producía **slow-motion** en brazos.  
La versión actual **desacopla torso (core) vs extremidades**.

---

## 7. Estado y limitaciones

- **No cableado** al pipeline C3 ni al HAR v3 hand-to-body (consume `poses_full` crudo de Kanvis).
- **Mediana:** no impone longitudes óseas fijas; huecos cortos pueden mezclarse con vecinos válidos (mitigado por máscara final).
- **Kalman:** perfiles son punto de partida; conviene recalibrar con datos reales.
- Cualquier low-pass puede atenuar gestos **muy rápidos**; validar con clips etiquetados FP/FN.

---

## 8. Tareas sugeridas para el agente siguiente

1. Decidir si C3/Kanvis aplica filtro **en ingest** (flag) o sigue siendo preprocesamiento manual.
2. Si integra Kalman: elegir perfil `train` vs `viz` y validar muñecas @ 12 fps.
3. Si integra mediana: doc recomienda `w=5` + stab para estabilidad visual; `w=3` sin stab para auditoría de robos rápidos.
4. Referencia completa: **`docs/POSE_SKELETON_SMOOTHING.md`**.

---

## 9. Relación con HAR v3 (mano al cuerpo)

El visor **`hybrid_arm_viewer_tk.py`** y **`har_v3_report.py`** son **otro módulo** (detección mano al cuerpo por chunk).  
El suavizado de pose descrito aquí es **ortogonal**: si se adopta en producción, el filtro correría **antes** de persistir o leer `poses_full.npy`, no dentro del visor HAR v3 actual.