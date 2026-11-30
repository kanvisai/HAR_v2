"""
pose_filters.py -- referencia de implementacion para suavizado de esqueletos (T, 8, 2|3)

Pipeline "train":
    validez/confianza -> escala corporal -> rechazo de picos fisicamente imposibles
    -> Kalman velocidad-constante + suavizador RTS (ruido de proceso adaptativo a la velocidad,
       ruido de observacion dependiente de la confianza) -> representaciones derivadas
       (velocidad, root, pose relativa normalizada).

Todo parametro de distancia se expresa en "longitudes de torso" (L = distancia entre el punto medio
de hombros y el de caderas), de modo que es invariante a la distancia a la camara.

Indices: 0-1 hombros L/R, 2-3 codos, 4-5 munecas, 6-7 caderas.
Solo depende de numpy.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import warnings
import numpy as np

CORE = (0, 1, 6, 7)
SHOULDERS = (0, 1)
HIPS = (6, 7)
ELBOWS = (2, 3)
WRISTS = (4, 5)
MIN_VALID_JOINTS = 4


# ----------------------------------------------------------------------------- parametros
@dataclass(frozen=True)
class Group:
    sigma: float    # ruido de observacion (en L) con conf = 0.8
    q_slow: float   # intensidad de ruido de proceso en reposo (L^2/s^3)
    q_fast: float   # idem en movimiento rapido
    s0: float = 1.0  # velocidad (L/s) a partir de la cual empieza a adaptarse
    s1: float = 3.0  # velocidad (L/s) a la que q = q_fast


@dataclass(frozen=True)
class Profile:
    core: Group
    elbow: Group
    wrist: Group
    max_gap: int = 2            # frames consecutivos sin observacion que se interpolan
    conf_gate: float = 0.15     # por debajo: se trata como "no observado"
    conf_min: float = 0.20      # suelo para el calculo de R
    conf_gamma: float = 1.0     # R = sigma^2 * (0.8 / conf)^gamma
    spike_abs: float = 0.35     # (L) desviacion minima del punto central respecto al punto medio de sus vecinos
    spike_ratio: float = 1.5    # y mayor que ratio * |p[t+1]-p[t-1]|
    break_jump: float = 1.5     # (L/frame) salto mediano del torso entre frames consecutivos => cambio de ID/corte: se filtra por segmentos


PROFILES = {
    # valores fijados con el barrido sintetico (ver MD secc. 5); RE-CALIBRAR con datos reales (MD secc. 8, T2)
    "train": Profile(
        core=Group(sigma=0.030, q_slow=0.6, q_fast=0.6),
        elbow=Group(sigma=0.045, q_slow=3.0, q_fast=100.0, s0=1.0, s1=3.0),
        wrist=Group(sigma=0.060, q_slow=3.0, q_fast=300.0, s0=1.0, s1=3.0),
    ),
    # para revision visual / demos: mas quietud en reposo, misma capacidad de respuesta en gestos rapidos
    "viz": Profile(
        core=Group(sigma=0.030, q_slow=0.15, q_fast=0.15),
        elbow=Group(sigma=0.045, q_slow=1.0, q_fast=100.0, s0=0.8, s1=2.5),
        wrist=Group(sigma=0.060, q_slow=1.0, q_fast=300.0, s0=0.8, s1=2.5),
    ),
}


# ----------------------------------------------------------------------------- utilidades
def split_poses(poses: np.ndarray):
    """(T,8,2|3) -> xy (T,8,2) float64, conf (T,8) | None"""
    p = np.asarray(poses, dtype=np.float64)
    if p.ndim != 3 or p.shape[1] != 8 or p.shape[2] not in (2, 3):
        raise ValueError(f"forma inesperada {p.shape}")
    conf = p[..., 2].copy() if p.shape[2] == 3 else None
    return p[..., :2].copy(), conf


def observed_mask(xy, conf, conf_gate):
    obs = np.isfinite(xy).all(-1)
    if conf is not None:
        obs &= np.isfinite(conf) & (conf >= conf_gate)
    return obs


def _nan_median_1d(x, w):
    T = len(x)
    h = w // 2
    out = np.full(T, np.nan)
    for t in range(T):
        seg = x[max(0, t - h): t + h + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[t] = np.median(seg)
    return out


def torso_scale(xy, obs, win=9):
    """Longitud de torso por frame (mediana movil), con rellenos robustos. Devuelve (T,) o None."""
    T = xy.shape[0]
    L = np.full(T, np.nan)
    for t in range(T):
        sh = [k for k in SHOULDERS if obs[t, k]]
        hp = [k for k in HIPS if obs[t, k]]
        if sh and hp:
            L[t] = np.linalg.norm(xy[t, sh].mean(0) - xy[t, hp].mean(0))
    if not np.isfinite(L).any():
        return None
    Ls = _nan_median_1d(L, win)
    med = np.nanmedian(L)
    Ls[~np.isfinite(Ls)] = med
    return np.maximum(Ls, 1e-3)


def remove_spikes(xy, obs, L, spike_abs, spike_ratio):
    """
    Marca como NO observado un punto aislado que se aleja del punto medio de sus vecinos
    mas de lo que estos se alejan entre si (salto de ida y vuelta de 1 frame): fisicamente imposible
    para una muneca a 12 fps. Un gesto rapido (monotono) NO se marca: p[t] ~ punto medio de vecinos.
    """
    obs = obs.copy()
    T = xy.shape[0]
    flag = np.zeros_like(obs)
    for t in range(1, T - 1):
        ok = obs[t - 1] & obs[t] & obs[t + 1]
        if not ok.any():
            continue
        mid = 0.5 * (xy[t - 1] + xy[t + 1])
        d = np.linalg.norm(xy[t] - mid, axis=-1)
        s = np.linalg.norm(xy[t + 1] - xy[t - 1], axis=-1)
        flag[t] = ok & (d > spike_abs * L[t]) & (d > spike_ratio * s)
    obs &= ~flag
    return obs, flag


def estimate_sigma(poses, fps=12.0, aspect=1.0):
    """
    Estima sigma de observacion por articulacion (en longitudes de torso) a partir de la mediana de |segunda diferencia|.
    Para ruido blanco: Var(d2) = 6 sigma^2. Robusto frente a gestos (son minoria de frames). Devuelve (8,) o None.
    """
    xy, conf = split_poses(poses)
    xy[..., 0] *= aspect
    obs = observed_mask(xy, conf, 0.15)
    L = torso_scale(xy, obs)
    if L is None:
        return None
    d2 = xy[2:] - 2 * xy[1:-1] + xy[:-2]
    ok = obs[2:] & obs[1:-1] & obs[:-2]
    d2 = np.where(ok[..., None], d2, np.nan) / L[1:-1, None, None]
    with np.errstate(all="ignore"):
        mad = np.nanmedian(np.abs(d2), axis=(0, 2)) * 1.4826
    return mad / np.sqrt(6.0)


def find_breaks(xy, obs, L, thr):
    """Frames t donde el torso 'se teletransporta' (cambio de ID del tracker, corte de camara). Mediana sobre joints core."""
    out = []
    for t in range(1, len(xy)):
        ok = obs[t, list(CORE)] & obs[t - 1, list(CORE)]
        if ok.sum() >= 3:
            d = np.linalg.norm(xy[t, list(CORE)][ok] - xy[t - 1, list(CORE)][ok], axis=-1)
            if np.median(d) > thr * L[t]:
                out.append(t)
    return out


# ----------------------------------------------------------------------------- Kalman + RTS
def kalman_rts(z, obs, R, q, dt, v0_std):
    """
    Modelo posicion-velocidad por eje (ruido de aceleracion blanco). Vectorizado sobre N series.
    z, obs, R, q: (T,N). Devuelve pos (T,N), vel (T,N); NaN antes de la primera observacion.
    """
    T, N = z.shape
    dt2, dt3 = dt * dt, dt ** 3
    xf = np.zeros((T, N, 2)); xp = np.zeros((T, N, 2))
    pf = np.zeros((T, 3, N)); pp = np.zeros((T, 3, N))      # p00, p01, p11
    init = np.zeros(N, bool)
    x = np.zeros((N, 2)); P = np.zeros((3, N))
    first = np.full(N, T)
    for t in range(T):
        # ---- predict
        xpr = np.stack([x[:, 0] + dt * x[:, 1], x[:, 1]], 1)
        p00 = P[0] + 2 * dt * P[1] + dt2 * P[2] + q[t] * dt3 / 3
        p01 = P[1] + dt * P[2] + q[t] * dt2 / 2
        p11 = P[2] + q[t] * dt
        xp[t] = xpr; pp[t] = (p00, p01, p11)
        # ---- inicializacion en la primera observacion
        new = obs[t] & ~init
        if new.any():
            first[new] = t
            xpr[new] = np.stack([z[t, new], np.zeros(new.sum())], 1)
            p00[new] = R[t, new]; p01[new] = 0.0; p11[new] = v0_std ** 2
            init |= new
        # ---- update
        upd = obs[t] & ~new
        S = p00 + R[t]
        K0 = np.where(upd, p00 / S, 0.0); K1 = np.where(upd, p01 / S, 0.0)
        y = np.where(upd, z[t] - xpr[:, 0], 0.0)
        x = np.stack([xpr[:, 0] + K0 * y, xpr[:, 1] + K1 * y], 1)
        P = np.stack([(1 - K0) * p00, (1 - K0) * p01, p11 - K1 * p01])
        xf[t] = x; pf[t] = P
    # ---- RTS (solo medias)
    xs = xf.copy()
    for t in range(T - 2, -1, -1):
        a, b, c = pf[t]
        A00, A01, A10, A11 = a + dt * b, b, b + dt * c, c
        q00, q01, q11 = pp[t + 1]
        det = np.maximum(q00 * q11 - q01 ** 2, 1e-18)
        C00 = (A00 * q11 - A01 * q01) / det; C01 = (-A00 * q01 + A01 * q00) / det
        C10 = (A10 * q11 - A11 * q01) / det; C11 = (-A10 * q01 + A11 * q00) / det
        d0 = xs[t + 1, :, 0] - xp[t + 1, :, 0]
        d1 = xs[t + 1, :, 1] - xp[t + 1, :, 1]
        valid = t >= first
        xs[t, :, 0] = np.where(valid, xf[t, :, 0] + C00 * d0 + C01 * d1, xs[t, :, 0])
        xs[t, :, 1] = np.where(valid, xf[t, :, 1] + C10 * d0 + C11 * d1, xs[t, :, 1])
    pos, vel = xs[..., 0].copy(), xs[..., 1].copy()
    pre = np.arange(T)[:, None] < first[None, :]
    pos[pre] = np.nan; vel[pre] = np.nan
    return pos, vel


def _gap_runs(obs):
    """Longitud de la racha de 'no observado' que contiene cada frame (0 si observado). (T,J)"""
    T, J = obs.shape
    run = np.zeros((T, J), int)
    for j in range(J):
        t = 0
        while t < T:
            if obs[t, j]:
                t += 1; continue
            s = t
            while t < T and not obs[t, j]:
                t += 1
            run[s:t, j] = t - s
    return run


def _group_arrays(prof: Profile, J=8):
    g = {}
    for ks, grp in ((CORE, prof.core), (ELBOWS, prof.elbow), (WRISTS, prof.wrist)):
        for k in ks:
            g[k] = grp
    return [g[k] for k in range(J)]


def kalman_smooth(xy, obs, conf, L, fps, prof: Profile, adaptive=True, use_conf=True):
    """xy (T,8,2) en unidades de imagen isotropicas. Devuelve pos (T,8,2), vel (T,8,2) en unidades de imagen/s."""
    T, J, _ = xy.shape
    dt = 1.0 / fps
    grps = _group_arrays(prof)
    sig = np.array([g.sigma for g in grps])[None, :] * L[:, None]               # (T,J)
    R = sig ** 2
    if use_conf and conf is not None:
        c = np.clip(np.nan_to_num(conf, nan=1.0), prof.conf_min, 1.0)
        R = R * (0.8 / c) ** prof.conf_gamma
    qslow = np.array([g.q_slow for g in grps])[None, :] * (L ** 2)[:, None]
    qfast = np.array([g.q_fast for g in grps])[None, :] * (L ** 2)[:, None]

    def tile(a):   # (T,J)->(T,J*2) con eje x,y
        return np.repeat(a, 2, axis=1)

    z = np.where(obs[..., None], xy, 0.0).reshape(T, J * 2)
    ob = tile(obs)
    v0 = 3.0 * float(np.median(L))
    pos, vel = kalman_rts(z, ob, tile(R), tile(qslow), dt, v0)
    if adaptive:
        v = vel.reshape(T, J, 2)
        speed = np.linalg.norm(v, axis=-1) / L[:, None]                          # L/s
        speed = np.nan_to_num(speed, nan=0.0)
        sp = speed.copy()
        sp[1:] = np.maximum(sp[1:], speed[:-1]); sp[:-1] = np.maximum(sp[:-1], speed[1:])   # dilatacion +-1 frame
        s0 = np.array([g.s0 for g in grps])[None, :]; s1 = np.array([g.s1 for g in grps])[None, :]
        gate = np.clip((sp - s0) / np.maximum(s1 - s0, 1e-6), 0.0, 1.0)
        q = qslow + gate * (qfast - qslow)
        pos, vel = kalman_rts(z, ob, tile(R), tile(q), dt, v0)
    return pos.reshape(T, J, 2), vel.reshape(T, J, 2)


# ----------------------------------------------------------------------------- One Euro (alternativa)
def one_euro(xy, obs, fps, min_cutoff, beta, d_cutoff=1.0):
    """One Euro causal sobre (T,J,2) con min_cutoff/beta por articulacion (J,). Unidades: las de xy."""
    T, J, _ = xy.shape
    te = 1.0 / fps
    a = lambda fc: 1.0 / (1.0 + (1.0 / (2 * np.pi * fc)) / te)
    out = np.full_like(xy, np.nan)
    for j in range(J):
        xh = dh = None
        prev = None
        for t in range(T):
            if not obs[t, j]:
                continue
            x = xy[t, j]
            if xh is None:
                xh, dh, prev = x.copy(), np.zeros(2), x.copy()
            else:
                d = (x - prev) / te
                dh = dh + a(d_cutoff) * (d - dh)
                fc = min_cutoff[j] + beta[j] * np.linalg.norm(dh)
                xh = xh + a(fc) * (x - xh)
                prev = x.copy()
            out[t, j] = xh
    return out


def one_euro_bidir(xy, obs, fps, min_cutoff, beta, d_cutoff=1.0):
    f = one_euro(xy, obs, fps, min_cutoff, beta, d_cutoff)
    b = one_euro(xy[::-1], obs[::-1], fps, min_cutoff, beta, d_cutoff)[::-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([f, b]), axis=0)


# ----------------------------------------------------------------------------- pipeline
def smooth_poses(poses, fps=12.0, profile="train", method="kalman", aspect=1.0,
                 use_conf=True, adaptive=True, spikes=True):
    """
    poses: (T,8,2|3) coordenadas normalizadas (x/W, y/H). aspect = W/H para hacerlas isotropicas.
    Devuelve dict con:
      filtered  (T,8,2)  en coordenadas originales (misma normalizacion que la entrada)
      velocity  (T,8,2)  en longitudes de torso / s (isotropico)
      observed  (T,8)    bool: observacion real tras puerta de confianza y rechazo de picos
      conf      (T,8)    confianza original (1.0 si no existia)
      root      (T,2)    centro de torso (media de articulaciones core filtradas) en coords originales
      scale     (T,)     longitud de torso por frame (coords isotropicas)
      relative  (T,8,2)  (p - root) / scale, isotropico
      spikes    (T,8)    bool, picos rechazados
      breaks    list     frames donde se detecto un salto global (cambio de ID/corte); cada segmento se filtra por separado
    """
    prof = PROFILES[profile] if isinstance(profile, str) else profile
    xy, conf = split_poses(poses)
    T = xy.shape[0]
    xy[..., 0] *= aspect
    obs0 = observed_mask(xy, conf, prof.conf_gate)
    valid_frame = obs0.sum(1) >= MIN_VALID_JOINTS
    obs0 &= valid_frame[:, None]
    nanout = dict(filtered=np.full((T, 8, 2), np.nan))
    L = torso_scale(xy, obs0)
    if L is None or not valid_frame.any():
        z = np.full((T, 8, 2), np.nan)
        return dict(filtered=z.copy(), velocity=z.copy(), observed=obs0, conf=np.ones((T, 8)) if conf is None else conf,
                    root=np.full((T, 2), np.nan), scale=np.full(T, np.nan), relative=z.copy(), spikes=np.zeros((T, 8), bool), breaks=[])
    if spikes:
        obs, flag = remove_spikes(xy, obs0, L, prof.spike_abs, prof.spike_ratio)
    else:
        obs, flag = obs0, np.zeros_like(obs0)
    breaks = find_breaks(xy, obs, L, prof.break_jump)
    if method == "kalman":
        edges = [0] + breaks + [T]
        pos = np.full((T, 8, 2), np.nan); vel = np.full((T, 8, 2), np.nan)
        for a, b in zip(edges[:-1], edges[1:]):
            p_, v_ = kalman_smooth(xy[a:b], obs[a:b], None if conf is None else conf[a:b], L[a:b], fps, prof,
                                   adaptive=adaptive, use_conf=use_conf)
            pos[a:b], vel[a:b] = p_, v_
        vel = vel / L[:, None, None]
    elif method in ("oneeuro", "oneeuro_causal"):
        # alternativa sencilla; parametros en LONGITUDES DE TORSO (no en coordenadas de imagen). 'oneeuro_causal'
        # es la unica valida si en produccion se procesa frame a frame.
        Lm = float(np.median(L))
        mc = np.array([0.8, 0.8, 1.0, 1.0, 0.7, 0.7, 0.8, 0.8])
        be = np.array([2.0, 2.0, 1.0, 1.0, 3.0, 3.0, 2.0, 2.0])
        fn = one_euro_bidir if method == "oneeuro" else one_euro
        pos = fn(xy / Lm, obs, fps, mc, be) * Lm
        vel = np.gradient(np.nan_to_num(pos), 1.0 / fps, axis=0) / L[:, None, None]
    else:
        raise ValueError(method)
    # mascara anti-fantasma + huecos largos
    runs = _gap_runs(obs)
    pos[(runs > prof.max_gap)] = np.nan
    vel[(runs > prof.max_gap)] = np.nan
    pos[~valid_frame] = np.nan; vel[~valid_frame] = np.nan
    # root y pose relativa
    core = pos[:, list(CORE)]
    nvalid = np.isfinite(core[..., 0]).sum(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        root = np.where((nvalid >= 2)[:, None], np.nanmean(core, axis=1), np.nan)
    rel = (pos - root[:, None, :]) / L[:, None, None]
    out_pos = pos.copy(); out_pos[..., 0] /= aspect
    root_o = root.copy(); root_o[:, 0] /= aspect
    return dict(filtered=out_pos, velocity=vel, observed=obs, conf=np.ones((T, 8)) if conf is None else conf,
                root=root_o, scale=L, relative=rel, spikes=flag, breaks=breaks)


def to_npy_like(poses, filtered):
    """Reconstruye un array con la misma forma que la entrada (conserva el canal de confianza)."""
    out = np.array(poses, dtype=np.float32, copy=True)
    out[..., :2] = filtered.astype(np.float32)
    return out
