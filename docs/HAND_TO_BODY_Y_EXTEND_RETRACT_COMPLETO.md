# Hand-to-body, pocket filter y detección **extender / recoger brazo** en retail

**Versión:** 2026-11-29 (documento maestro unificado)  
**Repositorio:** HAR_v2 / Kanvis  
**Audiencia:** equipo interno, revisores y **agentes externos** (matemática / algoritmos). Autocontenido: lee este fichero sin depender del chat.

**Sustituye como referencia única a:** `PROPUESTA_SOLUCIONES_HAND_TO_BODY.md` (estrategia Kanvis) y `ARM_EXTEND_RETRACT_DETECTION_PROBLEM.md` (enunciado técnico en inglés); el contenido relevante está integrado aquí.

---

## 0. Resumen en una página

### Qué queremos detectar (prioridad de producto en tienda)

En procesos de **compra en retail** (estanterías, cesta, manipular producto), el gesto útil no es solo “mano al bolsillo”:

| Fase | Significado |
|------|-------------|
| **Brazo extendido** | El cliente **alarga el brazo** hacia un objeto (abajo, horizontal o arriba) y **mantiene** esa postura ~0,5–2 s (no un frame). |
| **Brazo recogido** | Tras coger o tocar, **vuelve** el brazo hacia el cuerpo / posición de reposo, también de forma sostenida. |

Secuencia típica: *caminar → (parar) → extender → manipular → recoger → seguir*.

Esto se relaciona con **hand-to-body (HTB)** y el **filtro pocket** de Kanvis (ocultación / mano al cuerpo), pero **muchas alcances reales nunca acercan la muñeca al bolsillo en la métrica 2D**. Hay que tratar **reach–retract** como problema **propio**, además del filtro de robo por bolsillo.

### De dónde salen los datos

Todo parte de **ficheros NumPy de poses**, no del vídeo crudo en el visor de desarrollo:

| Fichero | Uso típico |
|---------|------------|
| `poses_full.npy` | Chunk Kanvis ~8 s, una persona |
| `merged.npy` | Poses alineadas 1:1 con un mp4 del mismo clip (debug) |

Shape: **`(T, 8, 2)`** o **`(T, 8, 3)`** — ver §2.

### Qué hemos probado (conclusión breve)

1. **HAR2 pocket** (`d` muñeca→bolsillo): falla en alcances laterales / lejos de cámara (`d` se queda alto).  
2. **Concatenación eje + distancia** sin bolsillo: detecta algo pero **por picos**, muchos falsos al caminar.  
3. **Lateral muñeca–codo + dwell 0,5 s + ángulo de codo**: mejor en clip 5, pero la **UI no marca “extendido” durante el hold** porque solo publica **episodios cerrados** (extensión + recogida).  
4. **Visor** `pose_smooth_compare_tk.py`: panel HAR2 simplificado (gestos numerados por brazo).

### Hueco principal (para agentes externos)

Hace falta una **regla matemática / máquina de estados online** que emita **EXTENDED_HOLD** en cuanto un humano diría “brazo extendido”, **sin esperar** a ver la recogida, con **dwell**, **histéresis** y **tolerancia a huecos** de keypoints.

---

## 1. Contexto Kanvis (HTB / pocket) — visión del producto

*(Resumen del análisis en `PROPUESTA_SOLUCIONES_HAND_TO_BODY.md`; detalle histórico y cifras de auditoría permanecen válidos allí como apéndice largo.)*

### 1.1 Pipeline

| Capa | Salida | Rol |
|------|--------|-----|
| **C1** | `poses_full.npy`, máscaras, timestamps | Entrada al filtro |
| **C2 Motion** | Score de candidato robo por chunk | Define *cuándo* mirar |
| **C3** | Orchestrator, SAM3, revisión | Consume señales |

El **filtro pocket** (`har/pocket_filter/`) debe clasificar **COMPATIBLE / INDETERMINADO / INCOMPATIBLE** a partir del esqueleto (ocultación tipo bolsillo), con política de coste y sin confundir con HAR de pasillo (caminar, parar).

### 1.2 Límite físico (sigue vigente)

Con **8 keypoints** y ~12–25 Hz, “muñeca cerca de cadera” es **ambiguo**: bolsillo, móvil, ajuste de ropa. La separación requiere **contexto** (Motion, secuencia) o **otra modalidad** (vídeo/SAM3).

### 1.3 Recomendación estratégica (Kanvis) — sin cambiar por este doc

- No perseguir un solo umbral mágico.  
- Cascada por **evento**, coste explícito, corrección semántica (INDETERMINADO no ⇒ descarte).  
- Fusión aprendida pequeña sobre features ya exportadas, evaluación por sesión/cámara.  
- Features cinemáticas (`kinematics.py`): velocidad radial, monotonía, ángulo codo, etc.

**Relación con extender/recoger:** El gesto de **alcance en estantería** puede ser **COMPATIBLE con robo** o **cotidiano** según contexto; para **depuración visual** y para **nuevas features**, necesitamos **marcar bien extensión y recogida** en el visor aunque el pocket clásico no dispare.

---

## 2. Ficheros NPY: formato y cómo construimos la detección

### 2.1 Formato del array

Cargador: `har/pocket_filter/io.py` → `load_poses_array(path)`.

| Propiedad | Valor |
|-----------|--------|
| Shape | `(T, 8, C)` con `C = 2` o `C ≥ 3` |
| `T` | Un frame de pose por fila (idealmente 1:1 con vídeo en `merged.npy`) |
| Coordenadas | `(x, y)` **normalizadas** en espacio imagen (típ. 0–1) |
| Canal 3 (opcional) | Confianza por keypoint; si `conf < 0.5` → coordenadas a **NaN** |

**Índices de keypoints** (orden fijo):

| Índice | Nombre |
|--------:|--------|
| 0 | hombro izquierdo |
| 1 | hombro derecho |
| 2 | codo izquierdo |
| 3 | codo derecho |
| 4 | muñeca izquierda |
| 5 | muñeca derecha |
| 6 | cadera izquierda |
| 7 | cadera derecha |

No hay tobillos ni cabeza: **solo torso y brazos**.

### 2.2 Archivos auxiliares (mismo directorio que el clip)

- `merged.npy` + `merged.mp4`: debug sincronizado.  
- `valid_mask` / fila exportable (si existe): filas a ignorar.  
- `playback_poses.json` / `meta.json`: FPS, offset vídeo–pose (en Kanvis puede variar).

### 2.3 Pipeline “desde el NPY hasta la UI” (HAR_v2 local)

```
merged.npy ──► load_poses_array ──► poses (T,8,2) + conf opcional
                    │
                    ├─► evaluate_pocket / action_policy  (ventana ~2.5 s, HTB clásico)
                    │
                    └─► compute_arm_extend_tuck_phases   (clip completo en visor)
                              │
                              └─► pose_smooth_compare_tk.py  (panel HAR2: extendido / recogido)
```

**Aspect ratio:** en geometría se corrige `x' = x * (ancho/alto)` (p. ej. 16/9).  
**Escala:** distancias suelen normalizarse por **longitud de torso** u **ancho de hombros**.

### 2.4 Qué queremos calcular a partir del NPY (contrato deseado)

Por cada brazo `left` / `right` y cada instante `t` (o cada ciclo):

| Salida | Descripción |
|--------|-------------|
| `state(t)` | `REST \| EXTENDING \| EXTENDED_HOLD \| RETRACTING \| RETRACTED` |
| Eventos | `t_extend_start`, `t_extend_end` (opcional), `t_retract_end` |
| Frames | Índices `0 … T-1` alineados con filas del NPY |
| Episodio completo (opcional) | Par extensión+recogida para HTB / auditoría |

Entrada mínima por frame: `S, E, W` (hombro, codo, muñeca del lado), hombros opuestos y caderas para escala.

---

## 3. Problema detallado: extender y recoger brazo

### 3.1 Intuición geométrica (lo que ve el humano)

Cadena: **hombro — codo — muñeca**.

- Brazo en reposo (colgando): muñeca suele estar **debajo** del codo; poca separación lateral en imagen.  
- Alcance a estantería (abajo / horizontal / arriba): la muñeca se **aleja** del codo en la cadena; en 2D aparece como más **|Δx|** muñeca–codo, cambio de **ángulo en el codo**, o mayor **distancia muñeca–hombro** normalizada.  
- Pedido explícito del equipo: en muchos casos la muñeca queda **más a la izquierda o derecha** que el codo en la imagen (alcances laterales). En cámara oblicua el signo falla → usamos **|Δx|** normalizado.

### 3.2 Por qué 2D es difícil

| Fenómeno | Consecuencia |
|----------|----------------|
| Alcance hacia la cámara / profundidad | Poca variación de `x`; el bolsillo y el eje torso también fallan |
| Persona lejana | Keypoints ruidosas; normalización inestable |
| Codo recto en reposo | ~160°; el ángulo solo no define “extendido” |
| Caminar | Braceo periódico imita extensión si no hay **dwell** y veto de marcha |
| 1 frame sin codo | Rompe “consecutivos” y parte tramos (visto en clip 5, frame 166) |

### 3.3 Caso de estudio: Kanvis clip 5, `merged.npy`

**Etiquetas humanas (aprox.):**

- Caminar: frames 65–125  
- Parado: 125–135  
- **Extensión brazo derecho:** ~165–205  
- **Recogida:** después de 205  

**HAR2 pocket clásico:** `LEJOS_TODO_EL_GESTO`; `d` (muñeca–bolsillo) ~1.0+ en el alcance; no hay contacto bolsillo.

**Visor, frame ~159 (~00:13.25 si FPS reproducción 12 Hz):** esqueleto con brazo derecho claramente extendido **varios segundos**; panel HAR2 **no** mostraba “brazo extendido”.

**Forense (FPS poses 24, brazo derecho en 159):**

| Señal | Valor |
|--------|--------|
| `lateral_spread` = \|Δx\| muñeca–codo / ancho hombros | ~1,04 (>> 0,18) |
| `axis` (dist. muñeca al eje torso / torso) | ~0,59 |
| Ángulo codo | ~162° |

Hay tramo sostenido **122–163** con máscara de extensión TRUE, pero el **único episodio publicado** fue **167 → 219**.

**Causas del fallo de UX (no de “no ver” la geometría):**

1. El algoritmo publica **episodios completos** (ext + recogida), no estado **EXTENDED_HOLD** intermedio.  
2. Hueco en frame **166** (codo NaN) **parte** tramos consecutivos → empieza otro run en **167**.  
3. El run 122–163 **no generó episodio** (sin recogida válida en ventana de búsqueda / deduplicación).  
4. `detail_at_time` / panel “Ahora” solo miran intervalos de episodios ya cerrados o parcialmente alineados.

**Lección:** separar **detección de estado** (online) de **segmentación de ciclo completo** (offline).

---

## 4. Cronología de lo que hemos probado (HAR_v2)

### 4.1 Visor y sincronización

- `pose_smooth_compare_tk.py`: merged denso 1:1 con vídeo; overlay desde `playback_poses.json` si existe.  
- Panel HAR2 simplificado: “Brazo extendido” / “Brazo recogido” por gesto, numerados por brazo.

### 4.2 Pocket filter (línea Kanvis)

- Métrica `d`: distancia muñeca → punto bolsillo en cadera.  
- Arco **lejos** (`r_far`) → **cerca** (`r_near`), monotonía, dwell contacto.  
- Política `action_policy.py`: gates marcha, confianza, motivos (`APROXIMACION_OBSERVADA`, `ACERCAMIENTO_EJE_TORSO`, etc.).  
- Evaluación temporal ventanas 2,5 s con OR (infla FP; documentado en PROPUESTA).

**Resultado en alcance a estantería:** no alarmar o bloquear por gates; **no coincide** con semántica “extendido”.

### 4.3 `compute_arm_extend_tuck_phases` — evolución

| Versión | Idea | Resultado |
|---------|------|-----------|
| v1 | Pico de `d` + tuck `d ≤ r_near` | Falla si mano no va al bolsillo |
| v2 | `CONCAT_EXTEND_RETRACT`: picos locales de `axis` + caída en ventana 1,5 s | Demasiado sensible; falsos al caminar |
| v3 | **Dwell** 0,5 s + **\|Δx\| muñeca–codo** + eje/ángulo codo | Menos FP al caminar en clip 5; un episodio 167–219 |
| UI v3 | Episodios en clip completo; alarma concat en ventana HAR2 | Usuario ve lista pero **no** “extendido” en frame 159 |

**Código:** `har/pocket_filter/hand_to_body_detail.py`, config `har/pocket_filter_config.json`.

### 4.4 Legacy HAR

- `har_actions/detect.py`: `hand_to_body` antiguo (1 s lejos + 2 s cerca cadera), `walk`, `stop`.  
- En el ejemplo, frame 159: legacy **“Parado”** — no contradice extensión de brazo; son capas distintas.

### 4.5 Tests de integración

- `har/tests/test_hand_to_body_detail.py`: chunk_004, merged clip 5.  
- Documentan expectativas de frames, no sustituyen etiquetado humano completo.

---

## 5. Implementación actual (umbrales y fórmulas)

Config `PocketConfig` (extracto; ver JSON para valores desplegados):

| Parámetro | Default (aprox.) | Uso |
|-----------|------------------|-----|
| `gesture_extend_dwell_s` | 0,50 | Segundos consecutivos en máscara de extensión |
| `gesture_tuck_dwell_s` | 0,50 | Segundos en máscara de recogida |
| `gesture_min_total_s` | 0,55 | Duración mínima del ciclo |
| `wrist_lateral_extend_min` | 0,18 | \|Δx\| muñeca–codo / ancho hombros |
| `wrist_lateral_tuck_max` | 0,05 | Recogida lateral (absoluto o relativo al pico) |
| `axis_extend_min` | 0,38 | Alejamiento del eje torso |
| `axis_tuck_max` | 0,22 | Cerca del eje torso |
| `extend_elbow_deg_min` | 118° | Refuerzo (no suficiente solo) |
| `r_far`, `r_near` | 0,5 / 0,3 | Pocket clásico |

**Máscara de extensión (por frame):**

```text
extend = valid
       ∧ (lateral_spread ≥ wrist_lateral_extend_min)
       ∧ (axis ≥ 0.88·axis_extend_min  ∨  elbow_angle ≥ extend_elbow_deg_min)
```

**Tramos:** `_runs_min_len(mask, ceil(dwell_s · fps))`.

**Recogida:** tras el tramo de extensión, buscar tramo con  
`spread ≤ max(wrist_lateral_tuck_max, 0.52·spread_peak) ∨ axis ≤ axis_tuck_max`.

**Eje torso** (`evaluate.py`):

```text
axis(t) = distancia perpendicular de W al segmento hombro–cadera, / longitud torso
```

**Lateral** (`hand_to_body_detail.py`):

```text
lateral_spread(t) = |x_wrist - x_elbow| / ||shoulder_R - shoulder_L||   (x corregido por aspect)
```

---

## 6. Teorías y enfoques para que funcione (propuestas)

### 6.1 Máquina de estados por brazo (recomendación principal)

Estados: `{REST, EXTENDING, EXTENDED_HOLD, RETRACTING, RETRACTED}`.

- Transiciones con **tiempo mínimo** τ en cada estado (0,4–0,6 s @ 12–24 Hz).  
- **Histérisis:** umbrales distintos para entrar y salir de EXTENDED_HOLD.  
- **GAP:** ≤ 2 frames inválidos **no** cortan un tramo (morfología temporal).

**Salida UI inmediata:** al entrar en `EXTENDED_HOLD` → mostrar “brazo extendido” **sin** esperar recogida.

### 6.2 Vector de características f_t (por frame, lado L/R)

Usar hombro `S`, codo `E`, muñeca `W`, escala `L` (torso o hombros):

| Feature | Fórmula / nota |
|---------|----------------|
| `lateral_spread` | \|Δx(W,E)\| / ancho hombros |
| `arm_extent` | (\|W−S\| + \|E−S\|) / L |
| `elbow_angle` | ángulo en E entre (S−E) y (W−E) |
| `axis` | componente perpendicular de W al eje torso |
| `forearm_dir` | (W−E) / \|W−E\| — estabilidad en hold |
| `d_pocket` | legacy pocket (para fusión con HTB) |
| `d_forearm` / `d_upper` | longitudes normalizadas |
| Velocidades | \|ΔW\|, d(spread)/dt — discriminar braceo vs hold |
| Bilateral | antifase izquierda/derecha → marcha |

**Score de extensión escalar** (ejemplo):

```text
E(t) = w1·lateral_spread + w2·axis + w3·(arm_extent - arm_extent_baseline)
```

`EXTENDED_HOLD` si `E(t) > θ_high` durante τ; salir si `E(t) < θ_low` durante τ (`θ_low < θ_high`).

### 6.3 Baseline adaptativo

- Mediana móvil de `E(t)` en REST (p. ej. cuando legacy `walk` o velocidad cadera baja).  
- Extensión = superar baseline + Δ, no umbral absoluto fijo (útil si la persona está de perfil).

### 6.4 Veto de caminar

- Subir umbrales si `ctx_walk_frac` alto o acción legacy `walk`.  
- O exigir `stop` / baja velocidad de cadera para confirmar gesto de compra.  
- Braceo: picos periódicos en spread — filtrar con **autocorrelación** (ya sugerido en PROPUESTA P1-1).

### 6.5 Dos capas de producto

| Capa | Pregunta |
|------|----------|
| **A — Interacción** | ¿Brazo extendido / recogido? (este documento) |
| **B — Riesgo** | ¿Eso es ocultación / HTB pocket? (`pocket_filter` + Motion) |

La capa A alimenta features a la capa B (fusión P1-2), sin confundir alarmas.

### 6.6 Modelos más allá de reglas

- **HMM / CRF** sobre estados con `f_t` discretizado.  
- **DTW** contra plantillas de reach–retract por cámara (P2-3 PROPUESTA).  
- **Clasificador ligero** (logística/GBM) por **segmento** con etiquetas humanas en clips Kanvis — con split por sesión/cámara.  
- **No** red end-to-end sin auditoría (doctrina Kanvis).

### 6.7 Recuperación 3D parcial (opcional)

Con solo 2D, estimar “reach” como maximizar **\|W−E\|+‖E−S‖`** en el plano imagen; para profundidad, necesitaríamos multi-vista o priors antropométricos (fuera de alcance actual).

---

## 7. Entregable esperado para agentes externos

1. **Definición formal** de estados y de `f_t` (continuo o discreto).  
2. **Pseudocódigo** con complejidad O(T) por clip, determinista.  
3. **Reglas de huecos**, histéresis y elección de τ en función de FPS.  
4. **Protocolo de evaluación:**  
   - IoU temporal vs intervalos humanos.  
   - Retardo desde `t_extend_start` humano.  
   - FP/minuto en tramos `walk`.  
5. Clips de prueba:  
   - `.../falsos positivos 28noviembre/5/merged.npy`  
   - `.../7/chunk_004/poses_full.npy`  
6. **Justificación** de umbrales en unidades normalizadas (no solo px).

---

## 8. Estrategia Kanvis pocket (resumen PROPUESTA — sin repetir 450 líneas)

Para el **filtro de hurtos** (no solo el visor), el documento histórico recomienda:

- **Fase 0:** auditoría CSV (`gate_temporal.csv`), embudo CONFIRM/REVIEW/DISCARD.  
- Corregir árbol: **INDETERMINADO ≠ descarte**.  
- Evaluar en **intervalo Motion**, no solo ventanas ciegas.  
- Features `kin_*`, fusión aprendida calibrada, coste por 1000 candidatos.  
- Visualización `d(t)`, tests sintéticos, modo observación en Orchestrator.

**Hallazgos numéricos citados allí:** FP agregado ~35 % en negativas; `raw` empurra carga a REVIEW; OR temporal infla FP.

Eso es **ortogonal** pero **complementario**: detectar bien reach–retract mejora features y depuración de FP.

---

## 9. Mapa de código

| Ruta | Función |
|------|---------|
| `har/pocket_filter/io.py` | Carga NPY |
| `har/pocket_filter/evaluate.py` | `d`, `axis`, evidencia pocket |
| `har/pocket_filter/hand_to_body_detail.py` | Fases ext/recogida, CONCAT |
| `har/pocket_filter/config.py`, `pocket_filter_config.json` | Umbrales |
| `har/pocket_filter/action_policy.py` | Política alarma HTB |
| `har/pocket_filter/kinematics.py` | Features batch |
| `har/pose_smooth_compare_tk.py` | Visor + panel HAR2 |
| `har/har_actions/detect.py` | Legacy walk/stop/HTB |
| `har/tests/test_hand_to_body_detail.py` | Tests |

---

## 10. Próximos pasos sugeridos (ingeniería)

1. **Implementar FSM online** `EXTENDED_HOLD` / `RETRACTING` desacoplada del cierre de episodio.  
2. **Rellenar huecos** ≤ 2 frames en `_runs_min_len`.  
3. Alimentar panel HAR2 desde **estado online**, no solo `arm_phases` batch.  
4. Dataset Kanvis: CSV con intervalos humanos `extend_start/end`, `retract_end` por brazo.  
5. Exportar series `lateral_spread(t)`, `E(t)` a CSV para calibración / fusión P1-2.

---

## 11. Referencias

- Propuesta larga Kanvis (auditoría, tablas FP): `docs/PROPUESTA_SOLUCIONES_HAND_TO_BODY.md`  
- Enunciado previo solo en inglés: `docs/ARM_EXTEND_RETRACT_DETECTION_PROBLEM.md` (redirige aquí)  
- Config activa: `har/pocket_filter_config.json`

---

*Fin del documento maestro.*