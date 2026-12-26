"""
Poderes de anime para Zoom.

Gestos (mantenlos un momento frente a la cámara):
  1. Goku - Teletransportación: índice y medio juntos en la frente -> desapareces
  2. Gojo - Expansión de dominio: índice y medio CRUZADOS -> fondo de vacío infinito
  3. Naruto - Clones de sombra: sello con las dos manos (índice y medio de
     ambas manos estirados y juntos) -> aparecen dos clones tuyos
  4. Kamehameha: las dos palmas abiertas y juntas (muñecas pegadas) -> carga y explota
  5. Super Saiyajin: cuernos (índice y meñique arriba) -> aura dorada y pelo rubio
  6. Kenshiro - "Ya estás muerto": apuntar con el índice -> zoom dramático y "NANI?!"
  7. Gai - Nice guy: pulgar arriba -> atardecer en la playa y destello
  8. Saitama - Golpe serio: puño cerrado cerca de la cámara -> impacto y grietas
  9. Isagi (Blue Lock) - EGO: índice en la sien, al lado del ojo -> ojos azules
     encendidos con estela de luz y rayos
  0. Itachi - Sharingan: tres dedos arriba -> ojos sharingan y mundo Tsukuyomi
  R. Yusuke - Rei Gun: pistolita con la mano (pulgar arriba + índice) -> disparo de energía
  J. JoJo - To Be Continued: 🤙 pulgar y meñique -> imagen congelada sepia y flecha
  A. Attack on Titan - Transformación: puño en la boca -> rayo, explosión y eres titán

Funciona creando una cámara virtual (la de OBS) que luego eliges en Zoom.

Teclas (en la ventana de vista previa):
  B  -> capturar el fondo limpio (sal del cuadro antes de presionarla)
  1-9, 0, R, J, A -> lanzar cada poder manualmente (para probar)
  H  -> mostrar/ocultar la lista de gestos en la vista previa
  Q / Esc -> salir
"""

import os
import sys
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# ---------------------------------------------------------------- ajustes
CAM_INDEX = 0
WIDTH, HEIGHT, FPS = 1280, 720, 30
GONE_SECONDS = 3.0      # Goku: cuánto tiempo desapareces
VANISH_SECONDS = 0.35   # Goku: duración del efecto al irte
RETURN_SECONDS = 0.45   # Goku: duración del efecto al volver
DOMAIN_SECONDS = 6.0    # Gojo
CLONES_SECONDS = 5.0    # Naruto
KAME_SECONDS = 4.4      # Kamehameha
SSJ_SECONDS = 6.0       # Super Saiyajin
NANI_SECONDS = 4.5      # Kenshiro
NICE_SECONDS = 4.5      # Gai
PUNCH_SECONDS = 3.2     # Saitama
EGO_SECONDS = 5.0       # Blue Lock
SHARINGAN_SECONDS = 5.5 # Itachi
REIGUN_SECONDS = 3.5    # Yu Yu Hakusho
JOJO_SECONDS = 4.0      # JoJo
TITAN_SECONDS = 5.0     # Attack on Titan
BYAKUGAN_SECONDS = 5.0  # Neji / Hinata
RINNEGAN_SECONDS = 4.5  # Pain
GEASS_SECONDS = 5.0     # Lelouch
KAKUGAN_SECONDS = 5.5   # Kaneki
HOLD_FRAMES = {"goku": 6, "gojo": 8, "naruto": 8, "kame": 10,
               "ssj": 10, "nani": 12, "nice": 12, "punch": 12,
               "ego": 10, "sharingan": 10, "reigun": 10, "jojo": 10, "titan": 10,
               "byakugan": 12, "rinnegan": 10, "geass": 12, "kaneki": 12}
COOLDOWN_SECONDS = 1.5  # espera tras un poder antes de poder lanzar otro

BASE = os.path.dirname(os.path.abspath(sys.argv[0]))
MODELS = os.path.join(getattr(sys, "_MEIPASS", BASE), "models")


def model(name):
    return BaseOptions(model_asset_path=os.path.join(MODELS, name))


# ---------------------------------------------------------------- detección
# Los puntos de la mano vienen en píxeles: pts[i] = (x, y). Si existe
# pts.world, son los mismos puntos en 3D (metros), que no se deforman cuando
# la mano apunta hacia la cámara.
class HandPts(np.ndarray):
    world = None

    @classmethod
    def make(cls, px, world=None):
        arr = np.asarray(px, dtype=np.float64).view(cls)
        arr.world = None if world is None else np.asarray(world, dtype=np.float64)
        return arr


def d(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def angle(u, v):
    c = np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def finger_states(pts):
    """(estirado, doblado) para índice, medio, anular y meñique."""
    w = getattr(pts, "world", None)
    out = []
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        if w is not None:
            # cuánto se doblan las articulaciones (en grados, en 3D)
            knuckle = angle(w[mcp] - w[0], w[pip] - w[mcp])
            curl = angle(w[pip] - w[mcp], w[dip] - w[pip]) + angle(w[dip] - w[pip], w[tip] - w[dip])
            out.append((curl < 60 and knuckle < 55, curl + knuckle > 110))
        else:
            r = d(pts[0], pts[tip]) / max(d(pts[0], pts[pip]), 1e-6)
            out.append((r > 1.15, r < 1.1))
    return out


def two_fingers(pts):
    """Índice y medio estirados, anular y meñique doblados."""
    (i, _), (m, _), (_, rf), (_, pf) = finger_states(pts)
    return i and m and (rf or pf)


def open_palm(pts):
    return all(ext for ext, _ in finger_states(pts))


def fingers_crossed(pts):
    """Índice y medio cruzados: las puntas quedan en orden contrario a los nudillos."""
    (i, _), (m, _), (_, rf), (_, pf) = finger_states(pts)
    if not (i and m and rf and pf):
        return False
    axis = pts[9] - pts[0]
    axis = axis / max(np.linalg.norm(axis), 1e-6)
    perp = np.array([-axis[1], axis[0]])
    base = float(np.dot(pts[5] - pts[9], perp))
    tips = float(np.dot(pts[8] - pts[12], perp))
    return base * tips < 0 and abs(tips) > 0.3 * abs(base)


def hand_size(pts):
    return d(pts[0], pts[9])


def horns(pts):
    """Índice y meñique arriba, medio y anular doblados (🤘)."""
    (i, _), (_, mf), (_, rf), (p, _) = finger_states(pts)
    return i and p and mf and rf


def thumb_out(pts):
    w = getattr(pts, "world", None)
    if w is not None:
        straight = angle(w[3] - w[2], w[4] - w[3]) < 45
        return straight and d(w[4], w[5]) > 0.55 * d(w[0], w[5])
    return d(pts[4], pts[5]) > 0.6 * hand_size(pts)


def pointing(pts):
    """Solo el índice estirado (pulgar guardado)."""
    (i, _), (_, mf), (_, rf), (_, pf) = finger_states(pts)
    return i and mf and rf and pf and not thumb_out(pts)


def finger_gun(pts):
    """Pistolita: índice estirado y pulgar hacia afuera."""
    (i, _), (_, mf), (_, rf), (_, pf) = finger_states(pts)
    return i and mf and rf and pf and thumb_out(pts)


def three_fingers(pts):
    (i, _), (m, _), (r, _), (_, pf) = finger_states(pts)
    return i and m and r and pf


def call_me(pts):
    """🤙 pulgar y meñique afuera, el resto doblados."""
    (_, i_f), (_, mf), (_, rf), (p, _) = finger_states(pts)
    return p and i_f and mf and rf and thumb_out(pts)


def ok_sign(pts):
    """👌 pulgar e índice formando un círculo, los otros tres estirados."""
    _, (m, _), (r, _), (p, _) = finger_states(pts)
    w = getattr(pts, "world", None)
    q = w if w is not None else pts
    return m and r and p and d(q[4], q[8]) < 0.35 * d(q[0], q[9])


def face_box_has(face, p, x0, y0, x1, y1):
    """¿Está p dentro de la caja de la cara, escalada con fracciones x0..x1, y0..y1?"""
    fx, fy, fw, fh = face
    return fx + x0 * fw <= p[0] <= fx + x1 * fw and fy + y0 * fh <= p[1] <= fy + y1 * fh


def thumbs_up(pts):
    """Los cuatro dedos doblados y el pulgar apuntando hacia arriba."""
    if not all(f for _, f in finger_states(pts)):
        return False
    s = hand_size(pts)
    return (pts[4][1] < pts[3][1] < pts[2][1]
            and pts[2][1] - pts[4][1] > 0.45 * s and pts[4][1] < pts[5][1] - 0.2 * s)


def fist(pts, frame_h):
    """Puño cerrado y cerca de la cámara (mano grande en la imagen)."""
    return (all(f for _, f in finger_states(pts)) and not thumb_out(pts)
            and hand_size(pts) > 0.12 * frame_h)


EYE_RIGHT = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_LEFT = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]


def face_from_landmarks(lms):
    """Caja de la cara, ojos (centro del iris, radio, contorno) y boca a partir de la malla."""
    L = lms[152][1] - lms[10][1]                      # frente -> barbilla
    x0, x1 = min(lms[234][0], lms[454][0]), max(lms[234][0], lms[454][0])
    face = (x0, lms[10][1] + 0.2 * L, x1 - x0, 0.8 * L)
    eyes = []
    for contour, iris, ring, outer in ((EYE_RIGHT, 468, range(469, 473), 33),
                                       (EYE_LEFT, 473, range(474, 478), 263)):
        if len(lms) > 477:
            c = lms[iris]
            r = np.mean([d(lms[i], c) for i in ring])
        else:
            c = lms[contour].mean(axis=0)
            r = 0.18 * d(lms[contour[0]], lms[contour[8]])
        eyes.append({"c": c, "r": r, "poly": lms[contour], "outer": lms[outer]})
    return face, eyes, (lms[13] + lms[14]) / 2


def forehead_zone(face):
    """Zona de la frente (píxeles) a partir de la caja de la cara."""
    x, y, w, h = face
    return (x - 0.15 * w, y - 0.65 * h, x + 1.15 * w, y + 0.4 * h)


def in_zone(p, zone):
    x0, y0, x1, y1 = zone
    return x0 <= p[0] <= x1 and y0 <= p[1] <= y1


def classify(hands, face, frame_h):
    """Devuelve el nombre del gesto que se está haciendo, o None."""
    if face is not None:
        zone = forehead_zone(face)
        for pts in hands:
            if two_fingers(pts) and in_zone(pts[8], zone) and in_zone(pts[12], zone):
                return "goku"
    for pts in hands:
        if fingers_crossed(pts):
            return "gojo"
    if len(hands) == 2:
        a, b = hands
        size = (hand_size(a) + hand_size(b)) / 2
        if open_palm(a) and open_palm(b) and d(a[0], b[0]) < 1.2 * size:
            return "kame"
        both = all(fe[0][0] and fe[1][0] for fe in map(finger_states, (a, b)))
        if both and d(a[9], b[9]) < 1.6 * size:
            return "naruto"
    for pts in hands:
        # Isagi: índice en la sien, al lado del ojo (metavisión)
        if (face is not None and pointing(pts)
                and face_box_has(face, pts[8], -0.45, -0.25, 1.45, 0.45)):
            return "ego"
        # palma abierta tapando un ojo (Lelouch) o la boca (Kaneki)
        if face is not None and open_palm(pts):
            if face_box_has(face, pts[9], -0.1, -0.35, 1.1, 0.5):
                return "geass"
            if face_box_has(face, pts[9], -0.1, 0.5, 1.1, 1.35):
                return "kaneki"
        if ok_sign(pts):
            return "rinnegan"
        if horns(pts):
            return "ssj"
        if three_fingers(pts):
            return "sharingan"
        if two_fingers(pts):
            return "byakugan"
        if call_me(pts):
            return "jojo"
        if finger_gun(pts):
            return "reigun"
        if pointing(pts):
            return "nani"
        if thumbs_up(pts):
            return "nice"
        if (face is not None and all(f for _, f in finger_states(pts))
                and face_box_has(face, pts[9], -0.3, 0.5, 1.3, 1.5)):
            return "titan"
        if fist(pts, frame_h):
            return "punch"
    return None


# ---------------------------------------------------------------- ayudas de dibujo
def glow(shape, draw, blur_frac=0.04, scale=4):
    """Capa de luz: se dibuja en pequeño, se desenfoca y se agranda (rápido)."""
    h, w = shape[:2]
    small = np.zeros((h // scale, w // scale, 3), np.float32)
    draw(small, 1.0 / scale)
    s = max(1.0, blur_frac * w / scale)
    small = cv2.GaussianBlur(small, (0, 0), s) + small * 0.6
    return cv2.resize(small, (w, h))


def person_center(mask, fallback):
    m = cv2.moments((mask > 0.5).astype(np.uint8), binaryImage=True)
    if m["m00"] < 500:
        return fallback
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def to_u8(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def ease(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def shake(img, amount, rng):
    if amount <= 0:
        return img
    sx, sy = rng.integers(-amount, amount + 1, 2)
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, 0, sx], [0, 1, sy]]), (w, h),
                          borderMode=cv2.BORDER_REFLECT)


def speed_lines(img, center, rng, n=80, inner=(0.4, 0.7), color=(0, 0, 0)):
    """Líneas de enfoque estilo manga que apuntan hacia 'center'."""
    h, w = img.shape[:2]
    R = float(np.hypot(w, h))
    for a in rng.uniform(0, 2 * np.pi, n):
        r0 = R * rng.uniform(*inner)
        da = rng.uniform(0.004, 0.015)
        tip = center + r0 * np.array([np.cos(a), np.sin(a)])
        e1 = center + R * np.array([np.cos(a - da), np.sin(a - da)])
        e2 = center + R * np.array([np.cos(a + da), np.sin(a + da)])
        cv2.fillPoly(img, [np.int32([tip, e1, e2])], color)


def outlined_text(img, text, center, scale, color, thick=None):
    """Texto con borde negro. Devuelve la imagen (putText solo acepta 8 bits)."""
    img = to_u8(img)
    thick = thick or max(2, int(scale * 2.5))
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    org = (int(center[0] - tw / 2), int(center[1] + th / 2))
    cv2.putText(img, text, org, font, scale, (0, 0, 0), thick * 3, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thick, cv2.LINE_AA)
    return img.astype(np.float32)


# ---------------------------------------------------------------- poderes
class Teleport:
    """Goku: te estiras, brillas y desapareces unos segundos."""
    label = "Teletransportacion"
    duration = VANISH_SECONDS + GONE_SECONDS + RETURN_SECONDS

    def __init__(self, ctx):
        pass

    def render(self, t, frame, bg, mask, ctx):
        if t < VANISH_SECONDS:
            k = t / VANISH_SECONDS
            visible, flash = 1.0 - k, np.sin(k * np.pi)
        elif t < VANISH_SECONDS + GONE_SECONDS:
            visible, flash = 0.0, 0.0
        else:
            k = min(1.0, (t - VANISH_SECONDS - GONE_SECONDS) / RETURN_SECONDS)
            visible, flash = k, np.sin(k * np.pi)

        person = frame
        if flash > 0:
            stretch = 1.0 + 0.25 * flash
            h, w = frame.shape[:2]
            M = np.float32([[1.0 / stretch, 0, w * (1 - 1.0 / stretch) / 2],
                            [0, stretch, -h * (stretch - 1)]])
            person = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            mask = cv2.warpAffine(mask, M, (w, h))
            light = np.full_like(person, (255, 230, 120))  # amarillo-blanco (BGR)
            person = cv2.addWeighted(person, 1 - 0.6 * flash, light, 0.6 * flash, 0)
            lines = (np.arange(h) % 6 < 3)[:, None, None]
            person = np.where(lines, person, (person * (1 - 0.5 * flash)).astype(np.uint8))
        a = (mask * visible)[..., None]
        out = person.astype(np.float32) * a + bg.astype(np.float32) * (1 - a)
        if flash > 0:
            out += 60 * flash * (mask[..., None] > 0.3)
        return to_u8(out)


class Domain:
    """Gojo: el fondo se vuelve un vacío infinito lleno de estrellas."""
    label = "Expansion de dominio"
    duration = DOMAIN_SECONDS

    def __init__(self, ctx):
        h, w = ctx["shape"]
        self.c = ctx["face_center"]
        self.R = float(np.hypot(w, h))
        rng = np.random.default_rng()
        n = 260
        self.ang = rng.uniform(0, 2 * np.pi, n)
        self.r0 = rng.uniform(0, 1, n)
        self.spd = rng.uniform(0.25, 0.6, n)
        self.col = rng.choice([(255, 255, 255), (255, 220, 180), (255, 160, 200)], n)
        # degradado: núcleo blanco-azulado, luego morado/azul profundo, bordes negros
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot(xx - self.c[0], yy - self.c[1]) / (0.6 * self.R)
        r = np.clip(r, 0, 1)[..., None]
        core = np.array([255, 235, 220], np.float32)
        mid = np.array([140, 30, 70], np.float32)
        edge = np.array([20, 0, 5], np.float32)
        self.base = np.where(r < 0.12, core + (mid - core) * (r / 0.12),
                             mid + (edge - mid) * np.clip((r - 0.12) / 0.6, 0, 1))
        self.dist = np.hypot(xx - self.c[0], yy - self.c[1])

    def render(self, t, frame, bg, mask, ctx):
        void = self.base.copy()
        cx, cy = self.c
        p = ((self.r0 + t * self.spd) % 1.0) ** 2
        cos, sin = np.cos(self.ang), np.sin(self.ang)
        r1, r2 = p * self.R * 0.55, p * self.R * 0.6 + 2
        segs = np.stack([cx + cos * r1, cy + sin * r1, cx + cos * r2, cy + sin * r2], 1)
        for thick in (1, 2, 3):
            sel = (1 + (p * 3).astype(int)).clip(1, 3) == thick
            for col in np.unique(self.col[sel], axis=0):
                pick = sel & (self.col == col).all(1)
                lines = segs[pick].astype(np.int32).reshape(-1, 2, 2)
                cv2.polylines(void, list(lines), False, col.tolist(), thick)

        # aparece y se cierra con un círculo que crece/encoge desde tu cabeza
        dur = self.duration
        k = min(1.0, t / 0.6, (dur - t) / 0.6)
        radius = max(0.0, k) * self.R
        f = frame.astype(np.float32)
        if k < 1:
            reveal = np.clip((radius - self.dist) / 25.0, 0, 1)[..., None]
            ring = np.exp(-((self.dist - radius) / 18.0) ** 2)[..., None]
            scene = f * (1 - reveal) + void * reveal + ring * 255
        else:
            reveal, scene = 1.0, void
        body = (mask > 0.5).astype(np.uint8)
        rim = cv2.dilate(body, np.ones((9, 9), np.uint8)) - body
        rim = cv2.GaussianBlur(rim.astype(np.float32), (0, 0), 6)[..., None]
        m = mask[..., None]
        out = f * m + scene * (1 - m) + rim * reveal * np.array([255, 200, 120]) * 1.5
        # Seis Ojos: iris celeste brillante
        a = float(np.clip(min(t / 0.4, (dur - t) / 0.4), 0, 1))
        out = paint_eyes(out, ctx, glowing_iris((255, 220, 120), (255, 250, 230)), alpha=a)
        out += eye_glow(frame.shape, ctx, (1.0, 0.85, 0.5), size=2.0) * 255 * 0.7 * a
        return to_u8(out)


class Clones:
    """Naruto: aparecen dos clones tuyos entre nubes de humo."""
    label = "Clones de sombra"
    duration = CLONES_SECONDS

    def __init__(self, ctx):
        rng = np.random.default_rng()
        self.puffs = rng.normal(0, 1, (16, 2))
        self.sizes = rng.uniform(0.5, 1.0, 16)

    def smoke(self, out, centers, p, w):
        def draw(img, s):
            for c in centers:
                for off, sz in zip(self.puffs, self.sizes):
                    pos = c + off * w * 0.08 * (0.6 + p)
                    rad = sz * w * 0.09 * (0.6 + p)
                    cv2.circle(img, (int(pos[0] * s), int(pos[1] * s)), int(rad * s),
                               (1, 1, 1), -1)
        layer = glow(out.shape, draw, blur_frac=0.02)[..., :1]
        a = np.clip(layer * 1.6, 0, 1) * (1 - p) ** 0.7
        return out * (1 - a) + 235 * a

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        dx = int(0.3 * w)
        dur = self.duration
        a = np.clip(min(t / 0.25, (dur - t) / 0.25), 0, 1)
        f = frame.astype(np.float32)
        out = f.copy()
        for s in (-1, 1):
            M = np.float32([[1, 0, s * dx], [0, 1, 0]])
            pm = cv2.warpAffine(mask, M, (w, h))[..., None] * a * 0.95
            pp = cv2.warpAffine(frame, M, (w, h)).astype(np.float32)
            out = pp * pm + out * (1 - pm)
        m = mask[..., None]
        out = f * m + out * (1 - m)

        c = person_center(mask, np.array([w / 2, h / 2]))
        centers = [c + (-dx, 0), c + (dx, 0)]
        if t < 0.7:
            out = self.smoke(out, centers, t / 0.7, w)
        elif t > dur - 0.7:
            out = self.smoke(out, centers, (t - (dur - 0.7)) / 0.7, w)
        return to_u8(out)


class Kamehameha:
    """Carga una esfera de energía entre tus manos y la lanza hacia la cámara."""
    label = "Kamehameha"
    duration = KAME_SECONDS
    CHARGE, BLAST = 2.0, 3.0

    def __init__(self, ctx):
        self.anchor = ctx["hands_center"]
        self.rng = np.random.default_rng()

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        if ctx["hands_center"] is not None and t < self.CHARGE:
            self.anchor = ctx["hands_center"]
        c = self.anchor if self.anchor is not None else np.array([w / 2, h * 0.6])
        diag = float(np.hypot(w, h))
        f = frame.astype(np.float32)

        if t < self.CHARGE:
            p = t / self.CHARGE
            r = w * (0.025 + 0.06 * p) * (1 + 0.08 * self.rng.standard_normal())
            dark = 0.3 * p
            shake = 0
        elif t < self.BLAST:
            p = (t - self.CHARGE) / (self.BLAST - self.CHARGE)
            r = w * 0.085 + (1 - (1 - p) ** 3) * 0.7 * diag
            dark = 0.3
            shake = int(14 * (1 - p))
        else:
            p = (t - self.BLAST) / (self.duration - self.BLAST)
            r = diag * 1.2
            dark = 0.3 * (1 - p)
            shake = 0

        if shake:
            sx, sy = self.rng.integers(-shake, shake + 1, 2)
            f = cv2.warpAffine(f, np.float32([[1, 0, sx], [0, 1, sy]]), (w, h),
                               borderMode=cv2.BORDER_REFLECT)
        f *= 1 - dark

        def draw(img, s):
            cc = (int(c[0] * s), int(c[1] * s))
            cv2.circle(img, cc, int(r * s * 1.3), (1.0, 0.55, 0.15), -1)
            cv2.circle(img, cc, int(r * s), (1.0, 0.85, 0.5), -1)
            cv2.circle(img, cc, int(r * s * 0.55), (1.0, 1.0, 1.0), -1)
            # rayos alrededor de la esfera
            for _ in range(10):
                ang = self.rng.uniform(0, 2 * np.pi)
                l1, l2 = r * 1.1, r * self.rng.uniform(1.5, 2.3)
                p1 = (int((c[0] + np.cos(ang) * l1) * s), int((c[1] + np.sin(ang) * l1) * s))
                p2 = (int((c[0] + np.cos(ang) * l2) * s), int((c[1] + np.sin(ang) * l2) * s))
                cv2.line(img, p1, p2, (1.0, 0.9, 0.6), 1)

        light = glow(frame.shape, draw, blur_frac=0.03)
        fade = 1.0 if t < self.BLAST else 1 - p
        out = f + light * 255 * 1.4 * fade
        return to_u8(out)


class SuperSaiyan:
    """Aura dorada que sube como fuego, pelo dorado y chispas eléctricas."""
    label = "Super Saiyajin"
    duration = SSJ_SECONDS

    def __init__(self, ctx):
        self.rng = np.random.default_rng()
        self.noise = self.rng.random((48, 48)).astype(np.float32)

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        k = np.clip(min(t / 0.4, (self.duration - t) / 0.5), 0, 1)
        s = 4
        sw, sh = w // s, h // s
        m = cv2.resize(mask, (sw, sh))

        # el aura: la silueta copiada hacia arriba varias veces, con ruido que sube
        plume = np.zeros_like(m)
        for i in range(8):
            up = cv2.warpAffine(m, np.float32([[1, 0, 0], [0, 1, -i * sh * 0.03]]), (sw, sh))
            plume = np.maximum(plume, up * (1 - i / 8))
        plume = cv2.dilate(plume, np.ones((5, 5), np.uint8))
        n = cv2.resize(self.noise, (sw, sh * 2), interpolation=cv2.INTER_CUBIC)
        n = np.roll(n, int(t * sh * 1.5), axis=0)[:sh]
        flame = np.clip(plume * (0.35 + n), 0, 1) * (1 - 0.9 * m)
        flame = cv2.resize(cv2.GaussianBlur(flame, (0, 0), 2), (w, h))[..., None]

        f = frame.astype(np.float32)
        f = shake(f, int(10 * max(0.0, 1 - t / 0.8)), self.rng)

        # pelo dorado: la parte de la silueta por encima de la frente
        face = ctx["face"]
        if face is not None:
            fx, fy, fw, fh = face
            # se desvanece suave hacia el inicio de la frente (no corta la cara)
            cut = fy - 0.2 * fh
            rows = np.arange(h, dtype=np.float32)[:, None]
            hair = mask * np.clip((cut - rows) / (0.15 * fh), 0, 1)
            hair[:, :int(max(0, fx - 0.5 * fw))] = 0
            hair[:, int(fx + 1.5 * fw):] = 0
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None]
            gold = 60 + gray / 255 * np.array([60, 220, 255]) * 1.4
            a = hair[..., None] * 0.65 * k
            f = f * (1 - a) + gold * a

        out = f + flame * k * np.array([70, 215, 255]) * 1.6
        out += (flame > 0.55) * k * 60
        # ojos verde-azulados de Super Saiyajin
        out = paint_eyes(out, ctx, glowing_iris((170, 200, 40), (210, 255, 160)), alpha=float(k))
        out += eye_glow(frame.shape, ctx, (0.6, 0.9, 0.3), size=1.6) * 255 * 0.4 * k

        # chispas eléctricas cerca del borde del cuerpo
        edge = np.argwhere((m > 0.3) & (m < 0.7))
        if len(edge) and self.rng.random() < 0.6 * k:
            for _ in range(2):
                y, x = edge[self.rng.integers(len(edge))] * s
                pts = [(x, y)]
                for _ in range(5):
                    x += self.rng.integers(-w // 40, w // 40 + 1)
                    y += self.rng.integers(-h // 25, h // 50 + 1)
                    pts.append((x, y))
                cv2.polylines(out, [np.int32(pts)], False, (255, 245, 210), 2, cv2.LINE_AA)

        if t < 0.35:
            out += 255 * (1 - t / 0.35)
        return to_u8(out)


class Nani:
    """Kenshiro: zoom dramático estilo manga, 'Ya estás muerto...' y luego 'NANI?!'"""
    label = "Ya estas muerto"
    duration = NANI_SECONDS
    HIT = 2.8

    def __init__(self, ctx):
        self.c = ctx["face_center"]
        self.rng = np.random.default_rng()

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        zoom = 1 + 0.6 * ease(t / self.HIT)
        img = cv2.warpAffine(frame, cv2.getRotationMatrix2D(tuple(map(float, self.c)), 0, zoom),
                             (w, h), borderMode=cv2.BORDER_REFLECT)
        # tono manga: blanco y negro con contraste fuerte y tinte rojo
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray).astype(np.float32)
        gray = np.round(gray / 64) * 64
        manga = np.dstack([gray * 0.25, gray * 0.25, np.minimum(255, gray * 1.1 + 25)])
        k = min(1.0, t / 0.3)
        out = img.astype(np.float32) * (1 - k) + manga * k
        center = np.array([w / 2, h / 2])
        speed_lines(out, center, self.rng, n=110, inner=(0.3, 0.55))

        if 0.4 < t < self.HIT:
            out = outlined_text(out, "Omae wa mou shindeiru...", (w / 2, h * 0.88), w / 700,
                          (255, 255, 255))
        if t >= self.HIT:
            q = t - self.HIT
            out = shake(out, int(12 * max(0.0, 1 - q / 0.6)), self.rng)
            out = outlined_text(out, "NANI?!", (w / 2, h * 0.22), w / 260 * (1 + 0.3 * max(0, 1 - q / 0.2)),
                          (40, 40, 255))
            out += 200 * max(0.0, 1 - q / 0.2)
        if t > self.duration - 0.3:
            a = (self.duration - t) / 0.3
            out = out * a + frame.astype(np.float32) * (1 - a)
        return to_u8(out)


class NiceGuy:
    """Gai: atardecer en la playa detrás de ti y un destello en tu pulgar."""
    label = "Nice guy!"
    duration = NICE_SECONDS

    def __init__(self, ctx):
        h, w = ctx["shape"]
        self.sun = np.array([w / 2, h * 0.7])
        self.anchor = ctx["thumb_tip"]
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        top = np.array([110, 40, 90], np.float32)
        mid = np.array([60, 120, 255], np.float32)
        low = np.array([130, 225, 255], np.float32)
        sky = np.where(y < 0.45, top + (mid - top) * (y / 0.45),
                       mid + (low - mid) * np.clip((y - 0.45) / 0.3, 0, 1))
        sky = np.repeat(sky, w, axis=1)
        cv2.circle(sky, tuple(map(int, self.sun)), int(w * 0.12), (170, 245, 255), -1)
        horizon = int(h * 0.74)
        sky[horizon:] = np.array([100, 60, 40], np.float32)
        rng = np.random.default_rng()
        for _ in range(40):  # reflejos del sol en el agua
            yy = rng.integers(horizon + 4, h)
            half = int(w * 0.12 * (1 - (yy - horizon) / (h - horizon)) + rng.integers(5, 40))
            cv2.line(sky, (int(self.sun[0]) - half, yy), (int(self.sun[0]) + half, yy),
                     (110, 200, 255), 2)
        self.sky = sky

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        if ctx["thumb_tip"] is not None:
            self.anchor = ctx["thumb_tip"]
        k = np.clip(min(t / 0.4, (self.duration - t) / 0.4), 0, 1)
        scene = self.sky.copy()
        rays = np.zeros((h, w), np.float32)
        R = float(np.hypot(w, h))
        for i in range(12):  # rayos de sol que giran despacio
            a = i * np.pi / 6 + t * 0.3
            p1 = self.sun + R * np.array([np.cos(a - 0.08), np.sin(a - 0.08)])
            p2 = self.sun + R * np.array([np.cos(a + 0.08), np.sin(a + 0.08)])
            cv2.fillPoly(rays, [np.int32([self.sun, p1, p2])], 1.0)
        scene += rays[..., None] * 40
        m = mask[..., None]
        f = frame.astype(np.float32)
        out = f * m + (f * (1 - k) + scene * k) * (1 - m)

        # destello ¡ping!
        c = self.anchor if self.anchor is not None else ctx["face_center"]
        for start in (0.5, 2.6):
            q = (t - start) / 0.7
            if 0 <= q <= 1:
                size = w * 0.09 * np.sin(q * np.pi)

                def draw(img, s, size=size):
                    cx, cy = c * s
                    r, thin = size * s, size * s * 0.12
                    star = [(cx, cy - r), (cx + thin, cy - thin), (cx + r, cy),
                            (cx + thin, cy + thin), (cx, cy + r), (cx - thin, cy + thin),
                            (cx - r, cy), (cx - thin, cy - thin)]
                    cv2.fillPoly(img, [np.int32(star)], (1, 1, 1))
                out += glow(frame.shape, draw, blur_frac=0.01, scale=2) * 255
        if 0.6 < t < self.duration - 0.4:
            out = outlined_text(out, "NICE GUY!", (w / 2, h * 0.12), w / 500, (80, 255, 255))
        return to_u8(out)


class SeriousPunch:
    """Saitama: líneas de enfoque, golpe con onda expansiva y la pantalla se agrieta."""
    label = "Golpe serio"
    duration = PUNCH_SECONDS
    IMPACT = 0.8

    def __init__(self, ctx):
        h, w = ctx["shape"]
        self.c = ctx["hands_center"] if ctx["hands_center"] is not None else np.array([w / 2, h / 2])
        self.rng = np.random.default_rng()
        self.cracks = []
        for a in np.linspace(0, 2 * np.pi, 9)[:-1] + self.rng.uniform(-0.3, 0.3, 8):
            p, pts = self.c.copy(), [self.c.copy()]
            for _ in range(7):
                a += self.rng.uniform(-0.5, 0.5)
                p = p + w * self.rng.uniform(0.03, 0.08) * np.array([np.cos(a), np.sin(a)])
                pts.append(p)
            self.cracks.append(np.int32(pts))

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        f = frame.astype(np.float32)
        if t < self.IMPACT:
            p = t / self.IMPACT
            M = cv2.getRotationMatrix2D(tuple(map(float, self.c)), 0, 1 + 0.15 * ease(p))
            out = cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            out = out * (1 - 0.3 * p)
            speed_lines(out, self.c, self.rng, n=int(40 + 60 * p), inner=(0.25, 0.5),
                        color=(255, 255, 255))
            return to_u8(out)

        q = t - self.IMPACT
        out = shake(f, int(22 * max(0.0, 1 - q / 0.7)), self.rng)
        ring_r = int(q * w * 1.4)
        thick = max(1, int(24 * max(0.0, 1 - q / 0.8)))
        if thick > 1:
            cv2.circle(out, tuple(map(int, self.c)), ring_r, (255, 255, 255), thick, cv2.LINE_AA)
        for crack in self.cracks:
            cv2.polylines(out, [crack], False, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.polylines(out, [crack], False, (20, 20, 20), 2, cv2.LINE_AA)
        if q > 0.15:
            out = outlined_text(out, "GOLPE SERIO", (w / 2, h * 0.15), w / 420, (255, 255, 255))
        out += 255 * max(0.0, 1 - q / 0.25)
        if t > self.duration - 0.4:
            a = (self.duration - t) / 0.4
            out = out * a + f * (1 - a)
        return to_u8(out)


def eyes_of(ctx):
    """Ojos: centro del iris "c", radio del iris "r", contorno "poly" y esquina externa "outer".
    Si no hay malla de la cara, se estiman a partir de la caja de la cara."""
    if ctx["eyes"] is not None:
        return ctx["eyes"]
    if ctx["face"] is not None:
        fx, fy, fw, fh = ctx["face"]
        cs = [np.array([fx + 0.3 * fw, fy + 0.3 * fh]), np.array([fx + 0.7 * fw, fy + 0.3 * fh])]
    else:
        c = ctx["face_center"]
        cs = [c + (-30, 0), c + (30, 0)]
    r = 0.12 * d(cs[0], cs[1])
    mid = (cs[0] + cs[1]) / 2
    return [{"c": c, "r": r, "poly": None, "outer": c + (c - mid) * 0.6} for c in cs]


def eye_mask(shape, eyes):
    """Máscara 0..1 de la parte visible de los ojos (entre los párpados)."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.float32)
    for e in eyes:
        if e["poly"] is not None:
            cv2.fillPoly(m, [np.int32(e["poly"])], 1.0, cv2.LINE_AA)
        else:
            cv2.circle(m, tuple(np.int32(e["c"])), int(e["r"] * 1.1), 1.0, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(m, (0, 0), 1.2)[..., None]


def paint_eyes(out, ctx, painter, alpha=1.0, which=None):
    """Dibuja con painter(capa, ojo) y lo pega solo dentro de los ojos.
    which: 0 = ojo derecho de la persona, 1 = el izquierdo, None = los dos."""
    eyes = eyes_of(ctx)
    if which is not None:
        eyes = [eyes[which]]
    layer = out.copy()
    for e in eyes:
        painter(layer, e)
    m = eye_mask(out.shape, eyes) * alpha
    return out * (1 - m) + layer * m


def glowing_iris(color, core=(255, 255, 255)):
    """Pintor de iris brillante: aro de color, centro claro y reflejo."""
    def painter(img, e):
        c, r = tuple(np.int32(e["c"])), max(3, int(e["r"] * 1.05))
        cv2.circle(img, c, r, color, -1, cv2.LINE_AA)
        cv2.circle(img, c, max(2, int(r * 0.55)), core, -1, cv2.LINE_AA)
        cv2.circle(img, (c[0] - r // 3, c[1] - r // 3), max(1, r // 4), (255, 255, 255), -1)
    return painter


def eye_glow(shape, ctx, color, size=2.5, which=None):
    """Halo de luz alrededor de los ojos."""
    eyes = eyes_of(ctx)
    if which is not None:
        eyes = [eyes[which]]

    def draw(img, s):
        for e in eyes:
            cv2.circle(img, tuple(np.int32(e["c"] * s)), max(1, int(e["r"] * size * s)), color, -1)
    return glow(shape, draw, blur_frac=0.015, scale=2)


def edge_sparks(out, mask, rng, color, count=2, step=4):
    """Rayitos eléctricos que salen del borde de la silueta."""
    h, w = out.shape[:2]
    m = mask[::step, ::step]
    edge = np.argwhere((m > 0.3) & (m < 0.7))
    if not len(edge):
        return
    for _ in range(count):
        y, x = edge[rng.integers(len(edge))] * step
        pts = [(x, y)]
        for _ in range(5):
            x += rng.integers(-w // 40, w // 40 + 1)
            y += rng.integers(-h // 25, h // 50 + 1)
            pts.append((x, y))
        cv2.polylines(out, [np.int32(pts)], False, color, 2, cv2.LINE_AA)


def lightning(img, p0, p1, rng, color, thick=1, jag=0.25):
    """Rayo en zigzag de p0 a p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = p1 - p0
    n = np.array([-v[1], v[0]]) * jag
    pts = [p0 + v * k + n * rng.uniform(-0.5, 0.5) for k in np.linspace(0, 1, 6)]
    pts[0], pts[-1] = p0, p1
    cv2.polylines(img, [np.int32(pts)], False, color, thick, cv2.LINE_AA)


class Ego:
    """Isagi (Blue Lock): se despierta su EGO. El mundo se vuelve oscuro y azul,
    los ojos se encienden en azul eléctrico y sueltan una estela de luz
    desde la esquina del ojo, con chispas alrededor."""
    label = "EGO"
    duration = EGO_SECONDS

    def __init__(self, ctx):
        self.rng = np.random.default_rng()

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        k = float(np.clip(min(t / 0.5, (self.duration - t) / 0.4), 0, 1))
        f = frame.astype(np.float32)
        m = mask[..., None]

        # mundo frío: fondo casi negro azulado, tú desaturado y azulado
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None]
        person = gray * np.array([1.05, 0.85, 0.65]) * 0.75 + f * 0.25
        dark = gray * 0.12 + np.array([50, 18, 4])
        out = f * (1 - k) + (person * m + dark * (1 - m)) * k

        # ojos: iris azul eléctrico brillante dentro de los párpados
        out = paint_eyes(out, ctx, glowing_iris((255, 170, 30), (255, 245, 200)), alpha=k)
        out += eye_glow(frame.shape, ctx, (1.0, 0.6, 0.15), size=2.2) * 255 * 0.9 * k

        # estela de luz que sale de la esquina externa de cada ojo
        flick = 0.85 + 0.15 * np.sin(t * 30)
        eyes = eyes_of(ctx)

        def trail(img, s):
            for e in eyes:
                c, r = e["c"], max(3.0, e["r"])
                out_dir = e["outer"] - c
                n = np.linalg.norm(out_dir)
                u = out_dir / n if n > 1e-3 else np.array([1.0, 0.0])
                up = np.array([0.0, -1.0])
                pts = []
                for j in range(16):
                    q = j / 15
                    p = (c + u * (q * r * 14) + up * (q * q * r * 5)
                         + up * np.sin(t * 9 + j * 0.7) * r * 0.6 * q)
                    pts.append(p)
                for j in range(15):
                    th = max(1, int(r * 1.4 * (1 - j / 15) * s * flick))
                    a, b = tuple(np.int32(pts[j] * s)), tuple(np.int32(pts[j + 1] * s))
                    cv2.line(img, a, b, (1.0, 0.65, 0.15), th + 2, cv2.LINE_AA)
                    cv2.line(img, a, b, (1.0, 1.0, 0.9), max(1, th // 2), cv2.LINE_AA)

        out += glow(frame.shape, trail, blur_frac=0.01, scale=2) * 255 * 1.2 * k

        # chispas eléctricas alrededor de los ojos y del cuerpo
        if self.rng.random() < 0.8 * k:
            for e in eyes:
                ang = self.rng.uniform(0, 2 * np.pi)
                v = np.array([np.cos(ang), np.sin(ang)])
                lightning(out, e["c"] + e["r"] * 2 * v, e["c"] + e["r"] * 7 * v,
                          self.rng, (255, 230, 160), 1)
            edge_sparks(out, mask, self.rng, (255, 200, 90), count=2)

        if t > 0.6:
            out = outlined_text(out, "EGO", (w / 2, h * 0.87), w / 300, (255, 170, 40))
        if t < 0.3:
            out += np.array([255, 160, 40]) * (1 - t / 0.3)
        return to_u8(out)


def draw_sharingan(img, c, r, angle):
    """Sharingan de tres tomoe."""
    c = (int(c[0]), int(c[1]))
    r = max(4, int(r))
    cv2.circle(img, c, r, (20, 20, 210), -1, cv2.LINE_AA)
    cv2.circle(img, c, r, (0, 0, 0), max(1, r // 8), cv2.LINE_AA)
    cv2.circle(img, c, int(r * 0.62), (0, 0, 60), max(1, r // 14), cv2.LINE_AA)
    cv2.circle(img, c, int(r * 0.22), (0, 0, 0), -1, cv2.LINE_AA)
    for i in range(3):
        a = angle + i * 2 * np.pi / 3
        p = (c[0] + r * 0.62 * np.cos(a), c[1] + r * 0.62 * np.sin(a))
        cv2.circle(img, (int(p[0]), int(p[1])), max(2, int(r * 0.17)), (0, 0, 0), -1, cv2.LINE_AA)
        tail = [(p[0] + r * 0.17 * np.cos(a + 1.6), p[1] + r * 0.17 * np.sin(a + 1.6)),
                (c[0] + r * 0.62 * np.cos(a - 0.6), c[1] + r * 0.62 * np.sin(a - 0.6)),
                (p[0] + r * 0.17 * np.cos(a - 1.6), p[1] + r * 0.17 * np.sin(a - 1.6))]
        cv2.fillPoly(img, [np.int32(tail)], (0, 0, 0), cv2.LINE_AA)


def draw_mangekyo(img, c, r, angle):
    """Mangekyō de Itachi: rueda negra de tres aspas sobre rojo."""
    c = (int(c[0]), int(c[1]))
    r = max(4, int(r))
    cv2.circle(img, c, r, (25, 25, 220), -1, cv2.LINE_AA)
    cv2.circle(img, c, r, (0, 0, 0), max(1, r // 8), cv2.LINE_AA)
    for i in range(3):
        a = angle + i * 2 * np.pi / 3
        blade = []
        for q in np.linspace(0, 1, 12):  # aspa curva: sale del centro y se dobla
            blade.append((c[0] + r * 0.95 * q * np.cos(a + 0.9 * q * q),
                          c[1] + r * 0.95 * q * np.sin(a + 0.9 * q * q)))
        for q in np.linspace(1, 0, 12):
            aa = a + 0.9 * q * q - 0.55 * (1 - q) - 0.15
            blade.append((c[0] + r * 0.95 * q * np.cos(aa), c[1] + r * 0.95 * q * np.sin(aa)))
        cv2.fillPoly(img, [np.int32(blade)], (0, 0, 0), cv2.LINE_AA)
    cv2.circle(img, c, int(r * 0.3), (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, c, max(1, int(r * 0.12)), (20, 20, 180), -1, cv2.LINE_AA)


class Sharingan:
    """Itachi: tus ojos se vuelven Sharingan, giran, pasan a Mangekyō
    y entras al mundo del Tsukuyomi."""
    label = "Sharingan"
    duration = SHARINGAN_SECONDS
    MANGEKYO, WORLD = 1.6, 2.0

    def __init__(self, ctx):
        h, w = ctx["shape"]
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        sky = np.array([10, 10, 150], np.float32) * (1 - y) + np.array([0, 0, 40], np.float32) * y
        sky = np.repeat(sky, w, axis=1)
        moon = (int(w * 0.8), int(h * 0.2))
        cv2.circle(sky, moon, int(w * 0.11), (0, 0, 230), -1, cv2.LINE_AA)
        cv2.circle(sky, moon, int(w * 0.10), (0, 0, 0), -1, cv2.LINE_AA)
        self.sky = sky

    def render(self, t, frame, bg, mask, ctx):
        f = frame.astype(np.float32)
        out = f
        k = float(np.clip(min((t - self.WORLD) / 0.5, (self.duration - t) / 0.4), 0, 1))
        if k > 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None]
            neg = (255 - gray) * np.array([0.8, 0.8, 1.0])
            m = mask[..., None]
            world = neg * m + self.sky * (1 - m)
            out = f * (1 - k) + world * k

        a = float(np.clip(min(t / 0.3, (self.duration - t) / 0.3), 0, 1))
        spin = t * 10 if t < self.MANGEKYO else 10 * self.MANGEKYO + (t - self.MANGEKYO) * 1.5
        draw = draw_sharingan if t < self.MANGEKYO else draw_mangekyo
        out = paint_eyes(out, ctx, lambda img, e: draw(img, e["c"], e["r"] * 1.15, spin), alpha=a)
        # brillo rojo en los ojos y destello al cambiar a Mangekyō
        out += eye_glow(frame.shape, ctx, (0.1, 0.1, 1.0), size=1.8) * 255 * 0.6 * a
        q = t - self.MANGEKYO
        if 0 <= q < 0.25:
            out += eye_glow(frame.shape, ctx, (0.3, 0.3, 1.0), size=6) * 255 * (1 - q / 0.25)
        return to_u8(out)


def eye_frame(e):
    """Ancho del ojo y ejes: u apunta a la esquina externa, v hacia abajo."""
    ew = d(e["poly"][0], e["poly"][8]) if e["poly"] is not None else e["r"] * 5
    u = e["outer"] - e["c"]
    n = np.linalg.norm(u)
    u = u / n if n > 1e-3 else np.array([1.0, 0.0])
    v = np.array([-u[1], u[0]])
    return ew, u, (v if v[1] >= 0 else -v)


def make_veins(rng, n, angles):
    """Venas en forma de ramas, en unidades del ancho del ojo para que sigan
    al ojo en cada cuadro. angles: rango de direcciones (0 = hacia afuera,
    pi/2 = hacia abajo). Devuelve [(paso inicial, puntos)]."""
    veins = []
    for _ in range(n):
        a = rng.uniform(*angles)
        p = np.array([np.cos(a), np.sin(a)]) * rng.uniform(0.5, 0.65)
        path = [p]
        for _ in range(rng.integers(6, 11)):
            a += rng.uniform(-0.5, 0.5)
            p = p + np.array([np.cos(a), np.sin(a)]) * rng.uniform(0.07, 0.12)
            path.append(p)
            if rng.random() < 0.18:  # rama
                b, q = a + rng.choice([-0.8, 0.8]), p
                branch = [q]
                for _ in range(rng.integers(2, 5)):
                    b += rng.uniform(-0.4, 0.4)
                    q = q + np.array([np.cos(b), np.sin(b)]) * 0.08
                    branch.append(q)
                veins.append((len(path) - 1, np.array(branch)))
        veins.append((0, np.array(path)))
    return veins


def draw_veins(layer, e, veins, grow, thick=0.035):
    """Dibuja las venas alrededor del ojo e (grow 0..1 = cuánto han crecido)."""
    ew, u, v = eye_frame(e)
    basis = np.stack([u, v])
    th = max(1.0, ew * thick)
    for start, path in veins:
        pts = e["c"] + path @ basis * ew
        for j in range(len(pts) - 1):
            if (start + j) / 11 >= grow:
                break
            cv2.line(layer, tuple(np.int32(pts[j])), tuple(np.int32(pts[j + 1])), 1.0,
                     max(1, int(th * (1 - 0.6 * (start + j) / 12))), cv2.LINE_AA)


def apply_veins(out, layer, color, strength):
    m = cv2.GaussianBlur(layer, (0, 0), 0.8)[..., None] * strength
    return out * (1 - m) + np.array(color, np.float32) * m


class Byakugan:
    """Neji / Hinata: los ojos se vuelven blancos, se marcan las venas alrededor
    y ves a través de todo: el mundo en negativo y tu red de chakra brillando."""
    label = "Byakugan"
    duration = BYAKUGAN_SECONDS
    VISION = 1.2

    def __init__(self, ctx):
        rng = np.random.default_rng()
        self.veins = [make_veins(rng, 11, (-2.7, 2.7)) for _ in range(2)]

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        f = frame.astype(np.float32)
        a = float(np.clip(min(t / 0.3, (self.duration - t) / 0.4), 0, 1))
        out = f
        k = float(np.clip(min((t - self.VISION) / 0.5, (self.duration - t) / 0.4), 0, 1))
        if k > 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            g = gray.astype(np.float32)[..., None]
            m = mask[..., None]
            person = g * np.array([1.0, 0.9, 0.95]) * 0.8
            world = (255 - g) * np.array([0.55, 0.4, 0.35])
            edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 90).astype(np.float32) / 255
            chakra = (edges + cv2.GaussianBlur(edges, (0, 0), 3) * 4) * mask
            pulse = 0.75 + 0.25 * np.sin(t * 6)
            out = (f * (1 - k) + (person * m + world * (1 - m)) * k
                   + chakra[..., None] * np.array([255, 190, 90]) * pulse * k)

        # venas que se hinchan alrededor de los ojos
        layer = np.zeros((h, w), np.float32)
        for e, veins in zip(eyes_of(ctx), self.veins):
            draw_veins(layer, e, veins, ease(t / 0.7))
        out = apply_veins(out, layer, (70, 45, 75), 0.6 * a)

        def painter(img, e):  # ojo blanco perla, sin pupila
            if e["poly"] is not None:
                cv2.fillPoly(img, [np.int32(e["poly"])], (235, 228, 232), cv2.LINE_AA)
            c, r = tuple(np.int32(e["c"])), max(3, int(e["r"] * 1.05))
            cv2.circle(img, c, r, (225, 205, 215), -1, cv2.LINE_AA)
            cv2.circle(img, c, r, (185, 160, 175), 1, cv2.LINE_AA)

        out = paint_eyes(out, ctx, painter, alpha=a)
        out += eye_glow(frame.shape, ctx, (1.0, 0.9, 0.95), size=2.0) * 255 * 0.5 * a
        if t > 0.4:
            out = outlined_text(out, "BYAKUGAN!", (w / 2, h * 0.87), w / 450, (240, 215, 230))
        return to_u8(out)


class Rinnegan:
    """Pain: ojos Rinnegan (anillos sobre morado) y luego SHINRA TENSEI,
    una onda que empuja todo lo que te rodea."""
    label = "Rinnegan"
    duration = RINNEGAN_SECONDS
    PUSH = 1.6

    def __init__(self, ctx):
        self.rng = np.random.default_rng()
        h, w = ctx["shape"]
        self.yy, self.xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        f = frame.astype(np.float32)
        a = float(np.clip(min(t / 0.3, (self.duration - t) / 0.4), 0, 1))
        out = f
        q = t - self.PUSH
        fade = max(0.0, 1 - q / 2.0)
        if q > 0:
            # onda expansiva: deforma el fondo empujándolo hacia afuera
            cx, cy = person_center(mask, ctx["face_center"])
            dx, dy = self.xx - cx, self.yy - cy
            rr = np.sqrt(dx * dx + dy * dy) + 1e-3
            R, wid = q * max(w, h) * 0.9, w * 0.07
            off = w * 0.05 * fade * np.exp(-((rr - R) / wid) ** 2)
            s = (rr - off) / rr
            mx, my = (cx + dx * s).astype(np.float32), (cy + dy * s).astype(np.float32)
            warped = cv2.remap(frame, mx, my, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT).astype(np.float32)
            m = mask[..., None]
            gray = cv2.cvtColor(warped.astype(np.uint8), cv2.COLOR_BGR2GRAY)[..., None]
            dusty = warped * 0.5 + gray * np.array([0.45, 0.5, 0.55])
            out = dusty * (1 - m) + f * m
            ring = np.exp(-((rr - R) / (wid * 0.5)) ** 2)[..., None]
            out += ring * np.array([255, 225, 240]) * 0.6 * fade

        def painter(img, e):  # anillos concéntricos que cubren todo el ojo
            c, R = tuple(np.int32(e["c"])), max(3, int(e["r"] * 0.9))
            cv2.circle(img, c, R * 7, (215, 175, 195), -1)
            for i in range(1, 7):
                cv2.circle(img, c, R * i, (45, 20, 55), max(1, R // 4), cv2.LINE_AA)
            cv2.circle(img, c, max(2, R // 2), (35, 10, 45), -1, cv2.LINE_AA)

        out = paint_eyes(out, ctx, painter, alpha=a)
        out += eye_glow(frame.shape, ctx, (1.0, 0.55, 0.8), size=2.2) * 255 * 0.6 * a
        if 0 < q < 0.15:
            out += 255 * 0.8 * (1 - q / 0.15)
        if 0 < q < 0.7:
            out = shake(out, int(w * 0.02 * (1 - q / 0.7)), self.rng)
        if q > 0.1:
            out = outlined_text(out, "SHINRA TENSEI!", (w / 2, h * 0.87), w / 500, (235, 190, 215))
        return to_u8(out)


def draw_geass(img, c, s, color, thick=-1):
    """Sello del Geass (un pájaro con las alas abiertas) de tamaño s."""
    c = np.asarray(c, float)
    xs = np.linspace(0.12, 1.0, 10)
    shapes = [np.array([(0, -0.3), (0.13, 0.05), (0, 0.6), (-0.13, 0.05)])]
    for side in (-1, 1):
        upper = [(side * x, -0.05 - 0.45 * x ** 1.6) for x in xs]
        lower = [(side * x, 0.12 - 0.62 * x ** 2.2) for x in xs[::-1]]
        shapes.append(np.array(upper + lower))
    polys = [np.int32(c + p * s) for p in shapes]
    if thick < 0:
        cv2.fillPoly(img, polys, color, cv2.LINE_AA)
    else:
        cv2.polylines(img, polys, True, color, thick, cv2.LINE_AA)


class Geass:
    """Lelouch: el sello rojo del Geass aparece en un ojo y sale disparado
    hacia la cámara: "Yo, Lelouch vi Britannia, te ordeno..."."""
    label = "Geass"
    duration = GEASS_SECONDS
    CAST = 1.8
    EYE = 1  # ojo izquierdo de la persona, como Lelouch

    def __init__(self, ctx):
        h, w = ctx["shape"]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        self.vig = np.clip(r - 0.4, 0, 1)[..., None]

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        f = frame.astype(np.float32)
        a = float(np.clip(min(t / 0.3, (self.duration - t) / 0.4), 0, 1))
        v = self.vig * 0.8 * a
        out = f * (1 - v) + np.array([10, 5, 90]) * v
        e = eyes_of(ctx)[self.EYE]
        r = max(4.0, e["r"])

        def painter(img, e):
            cv2.circle(img, tuple(np.int32(e["c"])), int(r * 1.1), (30, 20, 200), -1, cv2.LINE_AA)
            draw_geass(img, e["c"], r * 0.95, (150, 140, 255))

        out = paint_eyes(out, ctx, painter, alpha=a, which=self.EYE)
        out += eye_glow(frame.shape, ctx, (0.2, 0.15, 1.0), size=2.5, which=self.EYE) * 255 * 0.8 * a

        def streak(img, s):  # destello horizontal que cruza el ojo
            c = e["c"] * s
            cv2.line(img, tuple(np.int32(c - (r * 30 * s, 0))), tuple(np.int32(c + (r * 30 * s, 0))),
                     (0.3, 0.3, 1.0), max(1, int(r * 0.4 * s)), cv2.LINE_AA)
        out += glow(frame.shape, streak, blur_frac=0.006, scale=2) * 255 * 0.7 * a

        # el sello sale del ojo y crece hacia la cámara
        q = t - self.CAST
        if 0 <= q < 1.2:
            size = r * 3 + ease(q / 1.2) * w * 0.45
            k = 1 - q / 1.2

            def sigil(img, s):
                draw_geass(img, e["c"] * s, size * s, (0.35, 0.3, 1.0), max(1, int(w * 0.01 * s)))
            out += glow(frame.shape, sigil, blur_frac=0.008, scale=2) * 255 * 1.5 * k
            if q < 0.15:
                out += np.array([60, 40, 255]) * (1 - q / 0.15)

        if 0.3 < t < self.CAST + 0.2:
            out = outlined_text(out, "Yo, Lelouch vi Britannia,", (w / 2, h * 0.8), w / 900, (255, 255, 255))
            out = outlined_text(out, "te ordeno...", (w / 2, h * 0.88), w / 900, (255, 255, 255))
        elif t >= self.CAST + 0.2:
            out = outlined_text(out, "OBEDECE!", (w / 2, h * 0.87), w / 350, (60, 50, 255))
        return to_u8(out)


class Kakugan:
    """Kaneki (Tokyo Ghoul): un ojo se vuelve kakugan (negro con iris rojo),
    le salen venas rojas y aparece el kagune detrás de ti. 1000 - 7..."""
    label = "Kakugan"
    duration = KAKUGAN_SECONDS
    EYE = 1  # el ojo izquierdo, como Kaneki

    def __init__(self, ctx):
        rng = np.random.default_rng()
        self.veins = make_veins(rng, 10, (0.1, 2.2))
        self.tentacles = [(ang, rng.uniform(0, 6)) for ang in (-2.65, -2.2, -0.95, -0.5)]

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        f = frame.astype(np.float32)
        a = float(np.clip(min(t / 0.3, (self.duration - t) / 0.4), 0, 1))
        m = mask[..., None]
        dark = f * 0.35 + np.array([5, 5, 50])
        out = f * m + (f * (1 - a) + dark * a) * (1 - m)

        # kagune: tentáculos rojos que salen de tu espalda, detrás de ti
        ks = ease((t - 0.8) / 0.8) * a
        if ks > 0:
            # se dibuja a media resolución (más rápido) y luego se agranda
            base = (person_center(mask, ctx["face_center"]) + (0, h * 0.18)) / 2
            col = np.zeros((h // 2, w // 2, 3), np.float32)
            alpha = np.zeros((h // 2, w // 2), np.float32)
            for ang, ph in self.tentacles:
                L, p, pts = h * 0.3 * ks, base.copy(), [base.copy()]
                for j in range(1, 20):
                    q = j / 19
                    th = ang + 0.4 * np.sin(t * 2.5 + ph + q * 3) * q
                    p = p + np.array([np.cos(th), np.sin(th)]) * L / 19
                    pts.append(p)
                for j in range(19):
                    a0, b0 = tuple(np.int32(pts[j])), tuple(np.int32(pts[j + 1]))
                    th = max(2, int(w * 0.015 * (1 - j / 19)))
                    cv2.line(col, a0, b0, (25, 15, 170), th, cv2.LINE_AA)
                    cv2.line(col, a0, b0, (80, 70, 255), max(1, th // 3), cv2.LINE_AA)
                    cv2.line(alpha, a0, b0, 1.0, th, cv2.LINE_AA)
            halo = cv2.resize(cv2.GaussianBlur(col, (0, 0), w * 0.006), (w, h))
            col, alpha = cv2.resize(col, (w, h)), cv2.resize(alpha, (w, h))
            behind = (alpha * (1 - mask))[..., None]
            out = out * (1 - behind) + col * behind + halo * (1 - m) * 0.8

        layer = np.zeros((h, w), np.float32)
        draw_veins(layer, eyes_of(ctx)[self.EYE], self.veins, ease(t / 1.0), thick=0.045)
        out = apply_veins(out, layer, (50, 30, 160), 0.65 * a)

        def painter(img, e):  # ojo negro con iris rojo brillante
            c, r = tuple(np.int32(e["c"])), max(3, int(e["r"] * 1.05))
            if e["poly"] is not None:
                cv2.fillPoly(img, [np.int32(e["poly"])], (15, 10, 15), cv2.LINE_AA)
            else:
                cv2.circle(img, c, r * 3, (15, 10, 15), -1)
            cv2.circle(img, c, r, (40, 30, 255), -1, cv2.LINE_AA)
            cv2.circle(img, c, max(1, int(r * 0.45)), (20, 10, 120), -1, cv2.LINE_AA)
            cv2.circle(img, (c[0] - r // 3, c[1] - r // 3), max(1, r // 4), (200, 200, 255), -1)

        out = paint_eyes(out, ctx, painter, alpha=a, which=self.EYE)
        out += eye_glow(frame.shape, ctx, (0.15, 0.1, 1.0), size=2.2, which=self.EYE) * 255 * 0.7 * a
        if t > 0.8:
            n = max(0, 1000 - 7 * int((t - 0.8) * 3))
            out = outlined_text(out, f"1000 - 7 = {n}", (w / 2, h * 0.88), w / 600, (230, 230, 240))
        return to_u8(out)


class ReiGun:
    """Yusuke: carga energía en la punta del dedo y dispara un rayo."""
    label = "Rei Gun"
    duration = REIGUN_SECONDS
    CHARGE, FIRE = 1.4, 2.2

    def __init__(self, ctx):
        h, w = ctx["shape"]
        self.rng = np.random.default_rng()
        self.tip, self.dir = np.array([w / 2, h / 2]), np.array([1.0, 0.0])
        self.aim(ctx)

    def aim(self, ctx):
        hands = ctx["hands"]
        if not hands:
            return
        pts = next((p for p in hands if finger_gun(p) or pointing(p)), hands[0])
        v = pts[8] - pts[5]
        n = np.linalg.norm(v)
        if n > 1:
            self.tip, self.dir = pts[8].copy(), v / n

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        if t < self.CHARGE:
            self.aim(ctx)
        f = frame.astype(np.float32)
        diag = float(np.hypot(w, h))
        tip, end = self.tip, self.tip + self.dir * diag * 1.5
        if t < self.CHARGE:
            p = t / self.CHARGE
            r, beam, fade = w * (0.012 + 0.035 * p) * (1 + 0.1 * self.rng.standard_normal()), 0, 1
            f *= 1 - 0.3 * p
        elif t < self.FIRE:
            q = (t - self.CHARGE) / (self.FIRE - self.CHARGE)
            r, beam, fade = w * 0.05, w * 0.07 * (1 - 0.5 * q), 1
            f = shake(f * 0.7, int(14 * (1 - q)), self.rng)
        else:
            q = (t - self.FIRE) / (self.duration - self.FIRE)
            r, beam, fade = w * 0.05 * (1 - q), w * 0.035 * (1 - q), 1 - q
            f *= 0.7 + 0.3 * q

        def draw(img, s):
            if beam > 0:
                a, b = tuple(np.int32(tip * s)), tuple(np.int32(end * s))
                cv2.line(img, a, b, (1.0, 0.6, 0.2), max(1, int(beam * s * 1.6)))
                cv2.line(img, a, b, (1.0, 0.95, 0.8), max(1, int(beam * s * 0.6)))
            cc = tuple(np.int32(tip * s))
            cv2.circle(img, cc, max(1, int(r * s * 1.4)), (1.0, 0.6, 0.2), -1)
            cv2.circle(img, cc, max(1, int(r * s * 0.7)), (1, 1, 1), -1)

        out = f + glow(frame.shape, draw, blur_frac=0.02) * 255 * 1.3 * fade
        if self.CHARGE <= t < self.duration - 0.3:
            out = outlined_text(out, "REI GUN!", (w / 2, h * 0.15), w / 300, (255, 220, 120))
        return to_u8(out)


class ToBeContinued:
    """JoJo: la imagen se congela en sepia y entra la flecha 'To Be Continued'."""
    label = "To Be Continued"
    duration = JOJO_SECONDS

    def __init__(self, ctx):
        self.still = None

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        if self.still is None:
            sepia = np.float32([[0.131, 0.534, 0.272],
                                [0.168, 0.686, 0.349],
                                [0.189, 0.769, 0.393]])
            img = cv2.transform(frame.astype(np.float32), sepia)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            vig = 1 - 0.55 * (((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2) * 2
            self.still = img * vig[..., None]
        k = min(1.0, t / 0.15)
        out = frame.astype(np.float32) * (1 - k) + self.still * k

        # flecha que entra desde la izquierda
        aw, ah = int(w * 0.58), int(h * 0.12)
        x0 = int(-aw + ease((t - 0.3) / 0.6) * (aw + w * 0.04))
        y0 = int(h * 0.82)
        head = int(ah * 0.8)
        arrow = np.int32([(x0, y0 + ah // 2), (x0 + head, y0), (x0 + aw, y0),
                          (x0 + aw, y0 + ah), (x0 + head, y0 + ah)])
        cv2.fillPoly(out, [arrow], (35, 75, 110), cv2.LINE_AA)
        cv2.polylines(out, [arrow], True, (20, 35, 55), max(2, w // 300), cv2.LINE_AA)
        out = outlined_text(out, "TO BE CONTINUED", (x0 + head + (aw - head) / 2, y0 + ah / 2),
                            w / 900, (140, 230, 255))
        if t > self.duration - 0.3:
            a = (self.duration - t) / 0.3
            out = out * a + frame.astype(np.float32) * (1 - a)
        return to_u8(out)


class Titan:
    """Attack on Titan: cae un rayo, explosión con humo y te vuelves gigante con vapor."""
    label = "Transformacion titan"
    duration = TITAN_SECONDS
    GIANT = 1.5

    def __init__(self, ctx):
        h, w = ctx["shape"]
        self.rng = np.random.default_rng()
        self.c = ctx["face_center"].copy()
        self.noise = self.rng.random((40, 40)).astype(np.float32)
        x, y = self.c[0] + self.rng.uniform(-0.1, 0.1) * w, 0.0
        self.bolt = [(x, y)]
        while y < self.c[1] + h * 0.15:
            x += self.rng.uniform(-0.04, 0.04) * w
            y += self.rng.uniform(0.04, 0.08) * h
            self.bolt.append((x, y))
        self.bolt = np.float32(self.bolt)
        self.puffs = self.rng.normal(0, 1, (22, 2))

    def render(self, t, frame, bg, mask, ctx):
        h, w = frame.shape[:2]
        diag = float(np.hypot(w, h))
        f = frame.astype(np.float32)
        out = f
        if t > self.GIANT:  # gigante: zoom a tu cara, tinte rojizo y vapor
            g = ease((t - self.GIANT) / 0.4)
            M = cv2.getRotationMatrix2D(tuple(map(float, self.c)), 0, 1 + 0.6 * g)
            out = cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            mz = cv2.warpAffine(mask, M, (w, h))
            out = out * np.array([0.85, 0.9, 1.05]) + np.array([0, 5, 25])
            sm = cv2.resize(mz, (w // 4, h // 4))
            n = cv2.resize(self.noise, (w // 4, h // 2), interpolation=cv2.INTER_CUBIC)
            n = np.roll(n, -int(t * h / 6), axis=0)[: h // 4]
            steam = cv2.dilate(sm, np.ones((9, 9), np.uint8)) * np.clip(n * 1.6 - 0.6, 0, 1)
            steam = cv2.resize(cv2.GaussianBlur(steam, (0, 0), 3), (w, h))[..., None]
            out = out * (1 - steam * 0.7) + 240 * steam * 0.7
            for stomp in (2.6, 3.5):  # pisotones
                if 0 <= t - stomp < 0.3:
                    out = shake(out, int(16 * (1 - (t - stomp) / 0.3)), self.rng)
            if t > 2.2:
                out = outlined_text(out, "TATAKAE!", (w / 2, h * 0.88), w / 320, (60, 60, 230))

        # explosión naranja con humo
        if 0.2 < t < 2.2:
            p = (t - 0.2) / 2.0
            rad = ease(p / 0.4) * diag * 0.7

            def draw(img, s):
                cc = tuple(np.int32(self.c * s))
                cv2.circle(img, cc, max(1, int(rad * s)), (0.2, 0.55, 1.0), -1)
                cv2.circle(img, cc, max(1, int(rad * s * 0.5)), (0.7, 0.9, 1.0), -1)
            out = out + glow(frame.shape, draw, blur_frac=0.05) * 255 * max(0.0, 1 - p * 1.6)

            def smoke(img, s):
                for off in self.puffs:
                    pos = self.c + off * w * 0.15 * (0.6 + p) - (0, p * h * 0.3)
                    cv2.circle(img, tuple(np.int32(pos * s)), int(w * 0.13 * (0.6 + p) * s),
                               (1, 1, 1), -1)
            a = np.clip(glow(frame.shape, smoke, blur_frac=0.03)[..., :1] * 1.5, 0, 1)
            a *= np.clip(min(p / 0.1, (1 - p) / 0.4), 0, 1)
            out = out * (1 - a) + 150 * a

        # rayo
        if t < 0.6:
            q = t / 0.6
            def bolt(img, s):
                cv2.polylines(img, [np.int32(self.bolt * s)], False, (0.6, 1.0, 1.0),
                              max(1, int(w * 0.012 * s)))
                cv2.polylines(img, [np.int32(self.bolt * s)], False, (1, 1, 1),
                              max(1, int(w * 0.004 * s)))
            out = shake(out, int(20 * (1 - q)), self.rng)
            out = out + glow(frame.shape, bolt, blur_frac=0.01, scale=2) * 255 * 1.5 * (1 - q)
            out = out + np.array([60, 230, 255]) * 0.6 * (1 - q)
        if t > self.duration - 0.4:
            a = (self.duration - t) / 0.4
            out = out * a + f * (1 - a)
        return to_u8(out)


POWERS = {"goku": Teleport, "gojo": Domain, "naruto": Clones, "kame": Kamehameha,
          "ssj": SuperSaiyan, "nani": Nani, "nice": NiceGuy, "punch": SeriousPunch,
          "ego": Ego, "sharingan": Sharingan, "reigun": ReiGun, "jojo": ToBeContinued,
          "titan": Titan, "byakugan": Byakugan, "rinnegan": Rinnegan, "geass": Geass,
          "kaneki": Kakugan}
KEYS = {ord(c): name for c, name in zip("1234567890rjayugk", POWERS)}
KEYS[ord("t")] = "goku"


# ---------------------------------------------------------------- principal
def open_virtual_cam(w, h):
    try:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(w, h, FPS, fmt=pyvirtualcam.PixelFormat.BGR)
        print(f"Cámara virtual activa: {cam.device}  -> elígela en Zoom")
        return cam
    except Exception as e:
        print("No se pudo abrir la cámara virtual de OBS:", e)
        print("Instala OBS Studio (trae 'OBS Virtual Camera'). Sigo solo con vista previa.")
        return None


def main():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    if not cap.isOpened() or not cap.read()[0]:
        sys.exit("No se encontró la webcam (¿la está usando Zoom? En Zoom elige la cámara de OBS).")
    # se usa la resolución real de la webcam para no deformar la imagen
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dw, dh = 640, int(640 * H / W)

    video = vision.RunningMode.VIDEO
    hands_det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=model("hand_landmarker.task"), running_mode=video, num_hands=2,
        min_hand_detection_confidence=0.5, min_tracking_confidence=0.5))
    faces = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=model("face_landmarker.task"), running_mode=video, num_faces=1,
        min_face_detection_confidence=0.5, min_tracking_confidence=0.5))
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=model("selfie_segmenter.tflite"), running_mode=video,
        output_confidence_masks=True, output_category_mask=False))

    vcam = open_virtual_cam(W, H)
    effect, effect_t0, cooldown_until = None, 0.0, 0.0
    bg = None
    face, face_seen = None, 0.0
    eyes, mouth, lms = None, None, None
    held, hold, miss = None, 0, 0
    show_hud, show_help = True, False
    start = time.monotonic()
    last_ts = -1

    print("Listo. Sal del cuadro y presiona B para capturar el fondo (recomendado).")
    # la ventana siempre se abre en la pantalla principal
    cv2.namedWindow("Teletransportacion (vista previa)", cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow("Teletransportacion (vista previa)", 60, 60)

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        if frame.shape[1] != W or frame.shape[0] != H:
            frame = cv2.resize(frame, (W, H))
        now = time.monotonic()
        ts = int((now - start) * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts

        small = cv2.cvtColor(cv2.resize(frame, (dw, dh)), cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small)

        # máscara de la persona
        masks = seg.segment_for_video(img, ts).confidence_masks
        mask = masks[-1].numpy_view().squeeze()
        mask = cv2.resize(mask, (W, H))
        mask = cv2.GaussianBlur(mask, (21, 21), 0)

        # fondo: se va actualizando donde no estás tú
        if bg is None:
            bg = frame.copy()
        elif effect is None:
            # margen amplio alrededor de la silueta para que bordes, pelo o
            # brazos no se cuelen en el fondo y dejen un "fantasma"
            body = (mask > 0.03).astype(np.uint8)
            k = max(15, W // 12) | 1
            body = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            free = (body == 0)[..., None]
            bg = np.where(free, cv2.addWeighted(bg, 0.95, frame, 0.05, 0), bg)

        # cara (se recuerda un momento por si la mano la tapa)
        found = faces.detect_for_video(img, ts).face_landmarks
        if found:
            new = np.array([[p.x * W, p.y * H] for p in found[0]])
            # suavizado para que los efectos de ojos no tiemblen
            if lms is not None and len(lms) == len(new) and d(lms[1], new[1]) < 0.05 * W:
                lms = 0.45 * lms + 0.55 * new
            else:
                lms = new
            face, eyes, mouth = face_from_landmarks(lms)
            face_seen = now
        elif now - face_seen > 1.0:
            face, eyes, mouth, lms = None, None, None, None

        res = hands_det.detect_for_video(img, ts)
        hands = [HandPts.make([[p.x * W, p.y * H] for p in lm], [[p.x, p.y, p.z] for p in wl])
                 for lm, wl in zip(res.hand_landmarks, res.hand_world_landmarks)]
        ctx = {
            "shape": (H, W),
            "face": face,
            "thumb_tip": hands[0][4] if hands else None,
            "face_center": (np.array([face[0] + face[2] / 2, face[1] + face[3] / 2])
                            if face else np.array([W / 2, H / 3])),
            "hands_center": (np.mean([p[9] for p in hands], axis=0) if hands else None),
            "hands": hands,
            "eyes": eyes,
            "mouth": mouth,
        }

        # gestos
        gesture = classify(hands, face, H) if effect is None else None
        # se perdonan unos cuadros sueltos sin detectar para que no se corte
        if gesture is not None and gesture == held:
            hold, miss = hold + 1, 0
        elif gesture is None and held and miss < 3:
            miss += 1
        else:
            held, hold, miss = gesture, (1 if gesture else 0), 0

        def launch(name):
            nonlocal effect, effect_t0
            if effect is None and now >= cooldown_until:
                effect, effect_t0 = POWERS[name](ctx), now

        if held and hold >= HOLD_FRAMES[held]:
            launch(held)
            held, hold = None, 0

        out = frame
        if effect is not None:
            t = now - effect_t0
            if t >= effect.duration:
                effect, cooldown_until = None, now + COOLDOWN_SECONDS
            else:
                out = effect.render(t, frame, bg, mask, ctx)

        if vcam is not None:
            vcam.send(out)
            vcam.sleep_until_next_frame()

        # vista previa (en espejo, como en Zoom)
        preview = cv2.flip(out, 1)
        if show_hud:
            if face is not None and effect is None:
                x0, y0, x1, y1 = forehead_zone(face)
                p0, p1 = (int(W - x1), int(y0)), (int(W - x0), int(y1))
                color = (0, 255, 255) if held == "goku" else (120, 120, 120)
                cv2.rectangle(preview, p0, p1, color, 2)
            if effect is not None:
                msg = effect.label + "!"
            elif held:
                msg = f"{POWERS[held].label}... {min(100, 100 * hold // HOLD_FRAMES[held])}%"
            else:
                msg = "Listo"
            msg += "" if vcam else "  (SIN camara virtual)"
            cv2.putText(preview, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            help_lines = [
                "1 Goku: 2 dedos en la frente     2 Gojo: indice y medio cruzados",
                "3 Naruto: sello con 2 manos      4 Kamehameha: palmas abiertas juntas",
                "5 Super Saiyajin: cuernos         6 Kenshiro: apuntar con el indice",
                "7 Nice guy: pulgar arriba         8 Saitama: puno cerca de la camara",
                "9 Isagi EGO: indice en la sien    0 Sharingan: tres dedos arriba",
                "R Rei Gun: pistolita con la mano  J JoJo: pulgar y menique (llamame)",
                "A Titan: puno en la boca          Y Byakugan: V con la mano (paz)",
                "U Rinnegan: signo OK              G Geass: palma tapando un ojo",
                "K Kaneki: palma tapando la boca",
                "B: fondo  tecla: probar  H: ocultar gestos  Q: salir",
            ] if show_help else ["H: ver gestos   B: fondo   Q: salir"]
            for i, line in enumerate(help_lines):
                y = H - 15 - 18 * (len(help_lines) - 1 - i)
                cv2.putText(preview, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(preview, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("Teletransportacion (vista previa)", preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("b"):
            bg = frame.copy()
            print("Fondo capturado.")
        if key in KEYS:
            launch(KEYS[key])
        if key == ord("h"):
            show_help = not show_help

    cap.release()
    if vcam is not None:
        vcam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
