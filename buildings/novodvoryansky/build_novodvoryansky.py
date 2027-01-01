"""
Генератор 3D-модели ЖК «Новодворянський» (вул. Володимира Вернадського, 29-К, Дніпро; OSM way/879673388).

Запуск:  python build_novodvoryansky.py   ->  novodvoryansky.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
         --textures  дополнительно сохраняет атласы в preview/
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Координаты при построении — как у карты: x восток, y север, z вверх; начало — центр контура OSM, z = 0 —
минимальная отметка рельефа под его вершинами. Экспорт (x, y, z) -> (x, z, -y).

Контур OSM — прямоугольник 38.1 × 41.9 м, повёрнут на ~16° (фасад на улицу смотрит на юг-юго-восток, азимут
нормали 164°). Строится в осях u (вдоль южного фасада на восток-северо-восток) и v (на север-северо-запад).

Что по фото (buildings/novodvoryansky/*):
  * 1.png — с севера, сверху (впереди хрущёвка way/60888992): северный фасад башни целиком и узкий восточный;
  * 2.png — с вул. Вернадського (юг): южный фасад, внизу подиум с магазинами («OK wine»), над ним терраса;
  * 3.jpg — рендер застройщика (ЛУН) с юго-востока: тот же южный фасад (совпадает раскладка оранжевых рам),
    подиум с колоннадой магазинов и терраса на его кровле, рама-пергола на крыше.
  Башня-«квадрат» ~32 м: на каждом фасаде четыре коричневые пилястры делят его на пять вертикалей — две
  пары колонок окон в кремовой облицовке и средняя колонка лоджий со стеклянными ограждениями; на углах
  угловые балконы, плиты которых выступают за плоскость обоих фасадов («гребёнка» в силуэте). Поверх окон
  по 2–3 этажа — остеклённые «рамы» ярко-оранжевого цвета в шахматном порядке. Коричневые горизонтальные
  пояса делят башню на блоки; верхние два этажа — сплошное остекление под карнизом, на крыше терраса с
  перголой и стеклянным ограждением.
Оценки (в OSM только контур и 26 этажей): высоты этажей (1–2 этажи — двусветные магазины 6.0 м, далее
3.1 м), положение башни на участке (подиум — остальная часть контура OSM с юга и запада: на фото 2 магазины
выступают к улице и левее башни), ширина колонок, положение поясов и рам на западном и восточном фасадах
(на фото видны только северный и южный), детали кровли.
"""
import io
import json
import math
import struct
import sys
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient

HERE = Path(__file__).parent
OUT = HERE / 'novodvoryansky.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))

ROOT = 'ZhK_Novodvoryansky'
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']
_O = np.array([OX, OY])

# ---- размеры и этажи (оценки по фото, см. README)
LG = 6.0                 # этажи 1–2: двусветные магазины и вестибюль
FH = 3.1                 # типовой этаж
N_LV = 26                # этажей (OSM building:levels)
U_IN, V_IN = 6.0, 10.0   # башня отступает от западного и южного краёв контура OSM (там подиум)
CB = 3.2                 # ширина угловой колонки балконов
PW = 0.8                 # ширина пилястры
PP = 0.32                # вынос пилястры
BO = 1.5                 # вынос угловых балконов
RC = 1.2                 # глубина лоджий средней колонки
BANDS = (6, 16)          # коричневые пояса по низу этих этажей (фото 1: 10 этажей между поясами)
PH = 25                  # с этого этажа — сплошное остекление (25–26)
PPM = 80                 # пикселей на метр в атласах


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def lin(c):
    """sRGB 0..255 -> линейный 0..1."""
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def loc(pts):
    return np.array(pts, float) - _O


# ============================================================================ рельеф
_T = SITE['terrain']
_TH = np.array(_T['h'])


def ground(x, y):
    """Рельеф карты в точке модели (x, y), м от z0 модели (билинейно по сетке site.json)."""
    fx = (np.asarray(x, float) + OX - _T['x0']) / _T['step']
    fy = (np.asarray(y, float) + OY - _T['y0']) / _T['step']
    i = np.clip(np.floor(fx).astype(int), 0, _TH.shape[1] - 2)
    j = np.clip(np.floor(fy).astype(int), 0, _TH.shape[0] - 2)
    tx, ty = np.clip(fx - i, 0, 1), np.clip(fy - j, 0, 1)
    h = (_TH[j, i] * (1 - tx) * (1 - ty) + _TH[j, i + 1] * tx * (1 - ty) + _TH[j + 1, i] * (1 - tx) * ty
         + _TH[j + 1, i + 1] * tx * ty)
    return h - OZ


def gmin(pts):
    p = np.asarray(pts, float)
    return float(ground(p[:, 0], p[:, 1]).min())


def gmax(pts):
    p = np.asarray(pts, float)
    return float(ground(p[:, 0], p[:, 1]).max())


def seg_pts(a, b, step=1.0):
    n = max(2, int(np.linalg.norm(np.asarray(b) - np.asarray(a)) / step) + 1)
    return np.array([np.asarray(a) + (np.asarray(b) - np.asarray(a)) * t for t in np.linspace(0, 1, n)])


# ============================================================================ оси участка
_FP = loc(SITE['footprint'])[:-1]
_iS = int(np.argmin(_FP[:, 1]))                  # южный угол (юго-запад контура)
_nb = [_FP[(_iS - 1) % 4], _FP[(_iS + 1) % 4]]
_east = max(_nb, key=lambda p: p[0])
_north = min(_nb, key=lambda p: p[0])
P_SW = _FP[_iS]
EU = unit(_east - P_SW)                          # u — вдоль южного фасада на восток-северо-восток
EV = np.array([-EU[1], EU[0]])                   # v — на север-северо-запад (перпендикулярно)
W_U = float(np.dot(_east - P_SW, EU))
D_V = float(np.dot(_north - P_SW, EV))


def TP(u, v):
    return P_SW + EU * u + EV * v


# башня: u ∈ [U_IN, W_U], v ∈ [V_IN, D_V]; подиум — остальная часть контура
TU0, TU1, TV0, TV1 = U_IN, W_U, V_IN, D_V
TW, TD = TU1 - TU0, TV1 - TV0
SITE_UV = box(0, 0, W_U, D_V)
TOWER_UV = box(TU0, TV0, TU1, TV1)


def poly_xy(uvpoly):
    return Polygon([TP(u, v) for u, v in np.array(uvpoly.exterior.coords)[:-1]])


F0 = gmax(seg_pts(TP(0, 0), TP(W_U, 0)))         # пол магазинов — у верхней точки тротуара вдоль южного фасада
Z_MIN = gmin(np.vstack([seg_pts(TP(0, 0), TP(W_U, 0)), seg_pts(TP(W_U, 0), TP(W_U, D_V)),
                        seg_pts(TP(W_U, D_V), TP(0, D_V)), seg_pts(TP(0, D_V), TP(0, 0))]))


def zf(k):
    """Отметка пола этажа k (1..N_LV+1; N_LV+1 — кровля)."""
    return F0 if k <= 2 else F0 + LG + (k - 3) * FH


Z_PH = zf(PH)
Z_ROOF = zf(N_LV + 1)
Z_CORN = Z_ROOF + 0.7                            # верх карниза
Z_PERG = Z_CORN + 3.2                            # верх перголы

# фасады башни: (имя, левый угол при взгляде снаружи, направление вдоль фасада, наружная нормаль)
FACES = []
_cw = [(TU0, TV0), (TU1, TV0), (TU1, TV1), (TU0, TV1)]
for _k, _nm in enumerate(('S', 'E', 'N', 'W')):
    _a, _b = np.array(TP(*_cw[_k])), np.array(TP(*_cw[(_k + 1) % 4]))
    _d = unit(_b - _a)
    FACES.append(dict(name=_nm, p0=_a, d=_d, n=np.array([_d[1], -_d[0]]), L=float(np.linalg.norm(_b - _a))))


def bays(L):
    """Вертикали фасада длиной L: список (вид, s0, s1). Виды: corner, win, log (лоджии), pil (пилястра)."""
    bi = (L - 2 * CB - 4 * PW) / 5
    out, s = [('corner', 0.0, CB)], CB
    for k, kind in enumerate(('win', 'win', 'log', 'win', 'win')):
        out.append((kind, s, s + bi))
        s += bi
        if k < 4:
            out.append(('pil', s, s + PW))
            s += PW
    out.append(('corner', s, L))
    return out


BI = (TW - 2 * CB - 4 * PW) / 5          # ширина колонки (клетки атласа)

# оранжевые рамы: фасад -> номер колонки окон (0..3 слева направо снаружи) -> [(нижний этаж, этажей)]
# N и S — по фото 1 и 2 (рендер 3 подтверждает южный), E и W — такой же шахматный порядок (оценка)
FRAMES = {
    'N': {0: [(20, 3), (11, 2)], 1: [(16, 2), (8, 3)], 2: [(20, 2), (12, 2)], 3: [(18, 2), (9, 2)]},
    'S': {0: [(21, 2), (12, 2)], 1: [(17, 3), (8, 2)], 2: [(19, 2), (13, 2)], 3: [(21, 3), (9, 3)]},
    'E': {0: [(22, 2), (10, 3)], 1: [(18, 2), (7, 2)], 2: [(20, 3), (12, 2)], 3: [(16, 2), (9, 2)]},
    'W': {0: [(19, 2), (9, 2)], 1: [(21, 3), (12, 3)], 2: [(17, 2), (7, 2)], 3: [(22, 2), (13, 2)]},
}
FR_W, FR_OUT = 0.44, 0.45    # ширина и вынос оранжевой рамы


# ============================================================================ текстуры
def canvas(wm, hm, col):
    W_, H_ = int(round(wm * PPM)), int(round(hm * PPM))
    return np.ones((H_, W_, 3), np.float32) * np.array(col, np.float32)


def rect(a, x0, y0, x1, y1, col, alpha=1.0):
    """Прямоугольник в метрах (y — от верха клетки вниз)."""
    X0, Y0 = int(round(x0 * PPM)), int(round(y0 * PPM))
    X1, Y1 = max(X0 + 1, int(round(x1 * PPM))), max(Y0 + 1, int(round(y1 * PPM)))
    X0, Y0 = max(0, X0), max(0, Y0)
    a[Y0:Y1, X0:X1] = a[Y0:Y1, X0:X1] * (1 - alpha) + np.array(col, np.float32) * alpha


def noise(a, rng, amp=6.0):
    a += rng.normal(0, amp, a.shape[:2])[..., None]
    return a


def to_img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


C_CREAM = (204, 188, 164)
C_CREAM2 = (196, 180, 156)
C_BEIGE = (190, 160, 128)    # низ башни (фото 1 — тёплый бежевый)
C_FRAME = (58, 50, 46)       # рамы окон
C_SLABW = (222, 222, 218)    # кромки плит
C_BROWN = (78, 56, 46)
C_ORANGE = (232, 106, 34)
C_GRAN = (62, 60, 60)


def glass(a, x0, y0, x1, y1, rng, kind=None):
    """Стекло: отражение неба сверху вниз, иногда шторы или свет внутри."""
    X0, Y0, X1, Y1 = [int(round(t * PPM)) for t in (x0, y0, x1, y1)]
    X0, Y0 = max(0, X0), max(0, Y0)
    h, w = Y1 - Y0, X1 - X0
    if h <= 0 or w <= 0:
        return
    kind = kind or rng.choice(['sky', 'sky', 'sky', 'dark', 'curt', 'sky', 'dark'])
    t = np.linspace(0, 1, h)[:, None, None]
    top, bot = {'sky': ((150, 168, 186), (86, 102, 120)), 'dark': ((96, 108, 122), (58, 66, 78)),
                'curt': ((170, 172, 170), (140, 140, 136))}[kind]
    g = np.array(top, np.float32) * (1 - t) + np.array(bot, np.float32) * t
    g = np.broadcast_to(g, (h, w, 3)).copy() * rng.uniform(0.9, 1.08)
    if kind == 'curt':
        xx = np.arange(w)[None, :, None]
        g *= 1 + 0.05 * np.sin(xx / max(2.0, 0.12 * PPM) * 6.28)
    a[Y0:Y1, X0:X1] = g


def window(a, x0, y0, x1, y1, rng, mull=None, transom=None, fw=0.07):
    """Окно в раме: стекло, рама fw, вертикальные импосты через mull м, фрамуга на transom м от верха."""
    rect(a, x0, y0, x1, y1, C_FRAME)
    glass(a, x0 + fw, y0 + fw, x1 - fw, y1 - fw, rng)
    if mull:
        n = max(1, int(round((x1 - x0) / mull)))
        for i in range(1, n):
            x = x0 + (x1 - x0) * i / n
            rect(a, x - fw / 2, y0, x + fw / 2, y1, C_FRAME)
    if transom:
        rect(a, x0, y0 + transom - fw / 2, x1, y0 + transom + fw / 2, C_FRAME)


def rail_band(a, x0, x1, y_floor, rng, h=1.05):
    """Стеклянное ограждение поверх окна (нарисованное)."""
    rect(a, x0, y_floor - h, x1, y_floor, (170, 190, 188), 0.35)
    rect(a, x0, y_floor - h - 0.05, x1, y_floor - h + 0.02, (90, 90, 92))


def t_win(seed, wm, mirror=False, lower=False):
    """Колонка окон типового этажа: кремовая облицовка, окно в пол с французским ограждением."""
    rng = np.random.default_rng(seed)
    a = canvas(wm, FH, C_BEIGE if lower else C_CREAM)
    noise(a, rng, 3)
    # швы облицовки
    for y in np.arange(0.6, FH, 0.6):
        rect(a, 0, y, wm, y + 0.012, (0, 0, 0), 0.08)
    ww = wm * rng.uniform(0.7, 0.78) if not lower else wm * 0.42
    x0 = 0.18 if not mirror else wm - 0.18 - ww
    if lower:
        x0 = (wm - ww) / 2
        window(a, x0, 0.75, x0 + ww, 2.45, rng, mull=0.9)
    else:
        window(a, x0, 0.32, x0 + ww, FH - 0.22, rng, mull=1.0, transom=0.55)
        if rng.random() < 0.7:
            rail_band(a, x0 + 0.05, x0 + ww - 0.05, FH - 0.22, rng)
        # второе узкое окно
        xs = x0 + ww + 0.22 if not mirror else x0 - 0.22 - 0.5
        if 0 < xs < wm - 0.5 and rng.random() < 0.6:
            window(a, xs, 0.32, xs + 0.5, FH - 0.9, rng)
    rect(a, 0, FH - 0.22, wm, FH, C_SLABW)        # кромка плиты
    rect(a, 0, FH - 0.24, wm, FH - 0.22, (0, 0, 0), 0.25)
    return to_img(a)


def t_loggia(seed, wm):
    """Задняя стена лоджии / углового балкона: двери и окна в пол в тёмных рамах."""
    rng = np.random.default_rng(seed)
    a = canvas(wm, FH, C_CREAM2)
    noise(a, rng, 3)
    n = max(2, int(round(wm / 1.5)))
    wseg = (wm - 0.3) / n
    for i in range(n):
        x = 0.15 + i * wseg
        window(a, x + 0.04, 0.2, x + wseg - 0.04, FH, rng, transom=0.5)
    rect(a, 0, 0, wm, 0.2, (150, 146, 140))       # потолок лоджии (видна полоска)
    return to_img(a)


def t_cw(seed, wm, nf):
    """Витраж внутри оранжевой рамы: стойки ~1.1 м, ригели по перекрытиям и фрамуги."""
    rng = np.random.default_rng(seed)
    hm = nf * FH
    a = canvas(wm, hm, C_FRAME)
    n = max(3, int(round(wm / 1.1)))
    for f in range(nf):
        y0 = f * FH
        for i in range(n):
            x0 = wm * i / n
            k = rng.choice(['sky', 'sky', 'dark', 'sky', 'curt'])
            glass(a, x0 + 0.05, y0 + 0.08, x0 + wm / n - 0.05, y0 + 0.55, rng, k)
            glass(a, x0 + 0.05, y0 + 0.62, x0 + wm / n - 0.05, y0 + FH - 0.32, rng, k)
            glass(a, x0 + 0.05, y0 + FH - 0.26, x0 + wm / n - 0.05, y0 + FH - 0.06, rng, 'dark')
    return to_img(a)


def t_ph(seed, wm):
    """Два верхних этажа: сплошное остекление в коричневых рамах (фото 1)."""
    rng = np.random.default_rng(seed)
    hm = 2 * FH
    a = canvas(wm, hm, C_BROWN)
    for f in range(2):
        y0 = f * FH
        glass(a, 0.12, y0 + 0.25, wm - 0.12, y0 + FH - 0.05, rng)
        rect(a, 0.12, y0 + 0.75, wm - 0.12, y0 + 0.8, C_FRAME)
        rect(a, wm / 2 - 0.03, y0 + 0.25, wm / 2 + 0.03, y0 + FH, C_FRAME)
    return to_img(a)


def t_shop(seed, wm, hm, door=False, sign=None):
    """Двусветная витрина подиума: коричневые колонны, стекло, тёплый свет внутри."""
    rng = np.random.default_rng(seed)
    a = canvas(wm, hm, C_BROWN)
    noise(a, rng, 3)
    x0, x1 = 0.3, wm - 0.3
    rect(a, x0, 0.05, x1, hm, C_FRAME)
    # верхний ярус (антресоль) и нижний
    glass(a, x0 + 0.06, 0.1, x1 - 0.06, hm - 3.3, rng, 'dark')
    lo = hm - 3.2
    t = np.linspace(0, 1, int(round(3.1 * PPM)))[:, None, None]
    Y0 = int(round(lo * PPM))
    X0, X1 = int(round((x0 + 0.06) * PPM)), int(round((x1 - 0.06) * PPM))
    warm = np.array((196, 170, 128), np.float32) * (1 - t) + np.array((120, 100, 80), np.float32) * t
    reflect = np.array((140, 150, 160), np.float32)
    g = np.broadcast_to(warm * 0.55 + reflect * 0.45, (len(t), X1 - X0, 3)).copy() * rng.uniform(0.85, 1.1)
    a[Y0:Y0 + len(t), X0:X1] = g[:a.shape[0] - Y0]
    # полки/товар — пятна
    for _ in range(int(wm * 3)):
        px, py = rng.uniform(x0 + 0.2, x1 - 0.4), rng.uniform(lo + 0.8, hm - 0.5)
        rect(a, px, py, px + rng.uniform(0.15, 0.5), py + rng.uniform(0.2, 0.6),
             tuple(rng.integers(60, 200, 3)), 0.35)
    n = max(1, int(round((x1 - x0) / 1.4)))
    for i in range(1, n):
        x = x0 + (x1 - x0) * i / n
        rect(a, x - 0.035, 0.05, x + 0.035, hm, C_FRAME)
    rect(a, x0, lo - 0.05, x1, lo + 0.05, C_FRAME)
    if door:
        dx = wm / 2
        rect(a, dx - 0.8, hm - 2.4, dx + 0.8, hm, (50, 44, 40))
        glass(a, dx - 0.72, hm - 2.32, dx - 0.04, hm, rng, 'dark')
        glass(a, dx + 0.04, hm - 2.32, dx + 0.72, hm, rng, 'dark')
    if sign:
        col, txtcol = sign
        rect(a, x0 + 0.3, lo - 0.95, x1 - 0.3, lo - 0.3, col)
        img = to_img(a)
        d = ImageDraw.Draw(img)
        cx, cy = (x0 + x1) / 2 * PPM, (lo - 0.62) * PPM
        for k in range(5):        # условные буквы-полоски (без реальных названий)
            bx = cx + (k - 2) * 0.32 * PPM
            d.rectangle([bx - 0.1 * PPM, cy - 0.15 * PPM, bx + 0.1 * PPM, cy + 0.15 * PPM], fill=txtcol)
        return img
    return to_img(a)


def t_lobby(seed, wm, hm, door=False):
    """Первые этажи башни вне подиума (север, восток): бежевая облицовка, высокие окна."""
    rng = np.random.default_rng(seed)
    a = canvas(wm, hm, C_BEIGE)
    noise(a, rng, 3)
    for y in np.arange(0.75, hm, 0.75):
        rect(a, 0, y, wm, y + 0.014, (0, 0, 0), 0.08)
    ww = wm * 0.62
    x0 = (wm - ww) / 2
    window(a, x0, 0.5, x0 + ww, hm - 3.4, rng, mull=1.0)
    if door:
        rect(a, x0, hm - 2.8, x0 + ww, hm, C_FRAME)
        glass(a, x0 + 0.08, hm - 2.72, x0 + ww - 0.08, hm, rng, 'dark')
        rect(a, wm / 2 - 0.04, hm - 2.72, wm / 2 + 0.04, hm, C_FRAME)
    else:
        window(a, x0, hm - 3.0, x0 + ww, hm - 0.6, rng, mull=1.0)
    return to_img(a)


def t_base(seed, wm, hm, gate=False):
    """Цоколь (рельеф к северу понижается на ~5 м): серый камень, въезд в паркинг, продухи."""
    rng = np.random.default_rng(seed)
    a = canvas(wm, hm, (120, 114, 108))
    noise(a, rng, 5)
    for y in np.arange(0.5, hm, 0.5):
        rect(a, 0, y, wm, y + 0.015, (0, 0, 0), 0.15)
    if gate:
        rect(a, 0.4, hm - 3.0, wm - 0.4, hm, (70, 72, 76))
        for y in np.arange(hm - 2.9, hm, 0.18):
            rect(a, 0.45, y, wm - 0.45, y + 0.03, (110, 114, 118))
    else:
        ww = wm * 0.5
        window(a, (wm - ww) / 2, 0.6, (wm + ww) / 2, 1.6, rng, mull=0.8)
    return to_img(a)


def t_pav(seed, wm, hm):
    """Остеклённый выход на крышу / летнее помещение."""
    rng = np.random.default_rng(seed)
    a = canvas(wm, hm, C_FRAME)
    glass(a, 0.06, 0.06, wm - 0.06, hm - 0.06, rng)
    return to_img(a)


class Atlas:
    def __init__(self, name, W_, H_, pad=6):
        self.name, self.W, self.H, self.pad = name, W_, H_, pad
        self.cells = {}
        self.order = []

    def add(self, key, img, wm, hm):
        self.order.append((key, img, wm, hm))

    def pack(self):
        items = sorted(self.order, key=lambda t: -t[1].size[1])
        cnv = np.zeros((self.H, self.W, 3), np.uint8)
        x = y = shelf = 0
        p = self.pad
        for key, img, wm, hm in items:
            w, h = img.size
            if x + w + 2 * p > self.W:
                x, y = 0, y + shelf
                shelf = 0
            assert y + h + 2 * p <= self.H, 'атлас %s мал: %s' % (self.name, key)
            arr = np.pad(np.asarray(img.convert('RGB')), ((p, p), (p, p), (0, 0)), mode='edge')
            cnv[y:y + h + 2 * p, x:x + w + 2 * p] = arr
            self.cells[key] = dict(rect=(x + p, y + p, w, h), w=wm, h=hm, atlas=self.name)
            x += w + 2 * p
            shelf = max(shelf, h + 2 * p)
        self.used = y + shelf
        self.H = -(-self.used // 16) * 16
        self.img = Image.fromarray(cnv[:self.H])

    def uv(self, key, fu, fv):
        x, y, w, h = self.cells[key]['rect']
        return ((x + fu * w) / self.W, (y + fv * h) / self.H)


GLASSY = Atlas('glassy', 2048, 4096)     # витражи, лоджии, верхние этажи, витрины (блестящий материал)
MATTE = Atlas('matte', 2048, 2048)       # кремовая облицовка с окнами, вестибюль, цоколь
CELLS = {}
ATLAS = {'glassy': GLASSY, 'matte': MATTE}
NWV = 6                                  # вариантов колонки окон
H_SHOP = LG - 0.75                       # витрина — до низа карниза подиума
SHOP_W = 4.6


def build_atlases():
    for v in range(NWV):
        MATTE.add('win%d' % v, t_win(100 + v, BI, mirror=bool(v % 2)), BI, FH)
    for v in range(2):
        MATTE.add('low%d' % v, t_win(150 + v, BI, lower=True), BI, FH)
        MATTE.add('lob%d' % v, t_lobby(160 + v, BI, LG), BI, LG)
        MATTE.add('lobc%d' % v, t_lobby(165 + v, CB, LG), CB, LG)
        MATTE.add('base%d' % v, t_base(170 + v, BI, 6.0), BI, 6.0)
        MATTE.add('basec%d' % v, t_base(175 + v, CB, 6.0), CB, 6.0)
    MATTE.add('lobd', t_lobby(168, BI, LG, door=True), BI, LG)
    MATTE.add('baseg', t_base(178, BI, 6.0, gate=True), BI, 6.0)
    for v in range(3):
        GLASSY.add('log%d' % v, t_loggia(200 + v, BI), BI, FH)
        GLASSY.add('lk%d' % v, t_loggia(210 + v, CB), CB, FH)
    for nf in (2, 3):
        for v in range(2):
            GLASSY.add('cw%d_%d' % (nf, v), t_cw(300 + nf * 10 + v, BI, nf), BI, nf * FH)
    for v in range(3):
        GLASSY.add('ph%d' % v, t_ph(400 + v, 1.6), 1.6, 2 * FH)
    signs = [((46, 110, 60), (236, 236, 230)), ((200, 40, 40), (250, 250, 250)), ((30, 30, 34), (230, 200, 120)),
             None, ((236, 232, 224), (40, 40, 44))]
    for v in range(5):
        GLASSY.add('shop%d' % v, t_shop(500 + v, SHOP_W, H_SHOP, sign=signs[v]), SHOP_W, H_SHOP)
    GLASSY.add('shopd', t_shop(520, SHOP_W, H_SHOP, door=True), SHOP_W, H_SHOP)
    GLASSY.add('pav', t_pav(600, 1.5, 3.0), 1.5, 3.0)
    for A in (GLASSY, MATTE):
        A.pack()
        CELLS.update(A.cells)


# ============================================================================ геометрия
class Group:
    """Треугольники одного узла glTF по материалам (координаты Z-up)."""

    def __init__(self, name):
        self.name = name
        self.prims = {}

    def tri(self, m, Pt, uv, col, nref=None):
        Pt = np.asarray(Pt, float)
        n = np.cross(Pt[1] - Pt[0], Pt[2] - Pt[0])
        ln = np.linalg.norm(n)
        if ln < 1e-10:
            return
        if nref is not None and np.dot(n, nref) < 0:
            Pt = Pt[[0, 2, 1]]
            uv = [uv[0], uv[2], uv[1]]
            n = -n
        e = self.prims.setdefault(m, [[], [], [], []])
        e[0].append(Pt)
        e[1].append(np.repeat((n / ln)[None], 3, 0))
        e[2].append(np.asarray(uv, float))
        e[3].append(np.repeat(np.asarray(col, float)[None], 3, 0))

    def quad(self, m, Pt, uv, col=(1, 1, 1), nref=None):
        self.tri(m, [Pt[0], Pt[1], Pt[2]], [uv[0], uv[1], uv[2]], col, nref)
        self.tri(m, [Pt[0], Pt[2], Pt[3]], [uv[0], uv[2], uv[3]], col, nref)

    def ntris(self):
        return sum(len(v[0]) for v in self.prims.values())


NOUV = [(0, 0)] * 4
UP, DOWN = np.array([0, 0, 1.0]), np.array([0, 0, -1.0])


def v3(p2, z):
    return np.array([p2[0], p2[1], z], float)


def panel(g, a, b, z0, z1, cell, fv0=0.0, fv1=1.0, fu0=0.0, fu1=1.0):
    """Вертикальная грань a-b (a слева снаружи) с клеткой атласа; fv — доля клетки сверху вниз."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = unit(b - a)
    nrm = np.array([d[1], -d[0], 0.0])
    A = ATLAS[CELLS[cell]['atlas']]
    g.quad(A.name, [v3(a, z0), v3(b, z0), v3(b, z1), v3(a, z1)],
           [A.uv(cell, fu0, fv1), A.uv(cell, fu1, fv1), A.uv(cell, fu1, fv0), A.uv(cell, fu0, fv0)], nref=nrm)


def tface(g, col, p0, p1, z0, z1, m='trim', toward=None):
    """Однотонная вертикальная полоса p0-p1: лицом наружу при обходе против часовой или к точке toward."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = unit(p1 - p0)
    nr = np.array([d[1], -d[0], 0]) if toward is None else np.array([*(np.asarray(toward) - (p0 + p1) / 2), 0])
    g.quad(m, [v3(p0, z0), v3(p1, z0), v3(p1, z1), v3(p0, z1)], NOUV, lin(col), nref=nr)


def flat(g, m, poly, zf_, up=True, col=(255, 255, 255)):
    """Плоская грань по многоугольнику shapely."""
    polys = [poly] if poly.geom_type == 'Polygon' else [q for q in getattr(poly, 'geoms', []) if q.geom_type == 'Polygon']
    for Pp in polys:
        if Pp.area < 1e-3:
            continue
        Pp = orient(Pp, 1.0)
        rings = [np.array(Pp.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in Pp.interiors]
        verts = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = np.asarray(earcut.triangulate_float64(verts, ends)).reshape(-1, 3)
        for a, b, c in idx:
            g.tri(m, [v3(verts[a], zf_), v3(verts[b], zf_), v3(verts[c], zf_)], [(0, 0)] * 3, lin(col),
                  nref=UP if up else DOWN)


def ring_of(poly):
    return np.array(orient(poly, 1.0).exterior.coords)[:-1]


def slab(g, poly, z0, z1, col, top_col=None, bot_col=None, m='trim', sides=True):
    """Плита по многоугольнику (shapely): бока, верх и низ."""
    polys = [poly] if poly.geom_type == 'Polygon' else list(poly.geoms)
    for Pp in polys:
        if Pp.area < 1e-3:
            continue
        if sides:
            for r in [ring_of(Pp)] + [np.array(orient(Pp, 1.0).interiors[i].coords)[:-1]
                                      for i in range(len(Pp.interiors))]:
                for i in range(len(r)):
                    tface(g, col, r[i], r[(i + 1) % len(r)], z0, z1, m)
        flat(g, m, Pp, z1, True, top_col or col)
        flat(g, m, Pp, z0, False, bot_col or col)


def glass_panel(g, a, b, z0, z1):
    """Стеклянное ограждение (двустороннее, полупрозрачный материал)."""
    g.quad('rail', [v3(a, z0), v3(b, z0), v3(b, z1), v3(a, z1)], NOUV, lin(C_RAIL))


def rail(g, pts, z, h=1.1, closed=False, cap=True):
    """Ограждение по ломаной: стекло и тёмный поручень."""
    pts = [np.asarray(p, float) for p in pts]
    n = len(pts) if closed else len(pts) - 1
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        glass_panel(g, a, b, z, z + h)
        if cap:
            d = unit(b - a)
            nn = np.array([d[1], -d[0]]) * 0.03
            g.quad('trim', [v3(a - nn, z + h), v3(b - nn, z + h), v3(b + nn, z + h), v3(a + nn, z + h)], NOUV,
                   lin(C_HAND), nref=UP)


def tube(g, a, b, w, col, m='trim'):
    """Брус квадратного сечения w между точками a и b (3D), без торцов."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    if np.linalg.norm(d) < 1e-3:
        return
    d = unit(d)
    ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = unit(np.cross(d, ref)) * w / 2
    e2 = unit(np.cross(e1, d)) * w / 2
    cs = [e1 + e2, -e1 + e2, -e1 - e2, e1 - e2]
    c = lin(col)
    for k in range(4):
        o0, o1 = cs[k], cs[(k + 1) % 4]
        g.quad(m, [a + o0, a + o1, b + o1, b + o0], NOUV, c, nref=o0 + o1)


# ---- цвета однотонных деталей (sRGB)
C_PIL = (76, 54, 44)         # коричневые пилястры и пояса
C_BAND = (70, 50, 42)
C_SOFFIT = (214, 212, 206)   # белые кромки и низ плит балконов
C_RAIL = (168, 196, 194)     # стекло ограждений
C_HAND = (60, 60, 62)
C_ROOF = (110, 110, 108)
C_DECK = (128, 104, 84)
C_MACH = (88, 90, 94)
C_PLANT = (74, 106, 58)
C_PAVE = (150, 146, 140)
C_GROUND = (128, 126, 122)


# ============================================================================ башня
def face_pt(f, s, o=0.0):
    """Точка фасада f: s — вдоль от левого угла, o — наружу от плоскости."""
    return f['p0'] + f['d'] * s + f['n'] * o


def on_podium(f):
    """Южный и западный фасады внизу закрыты подиумом: там башня начинается с кровли подиума."""
    return f['name'] in ('S', 'W')


def frame_at(f, col, k):
    """Рама, в которую попадает этаж k колонки окон col: (нижний этаж, этажей) или None."""
    for k0, nf in FRAMES[f['name']].get(col, []):
        if k0 <= k < k0 + nf:
            return k0, nf
    return None


def build_face(g, f, fi):
    L = f['L']
    bl = bays(L)
    z_low = F0 + LG if on_podium(f) else F0
    wcol = -1
    for kind, s0, s1 in bl:
        a, b = face_pt(f, s0), face_pt(f, s1)
        if kind == 'pil':
            # пилястра: три грани, от низа до пояса под верхними этажами
            a1, b1 = face_pt(f, s0, PP), face_pt(f, s1, PP)
            zb = z_low if on_podium(f) else Z_MIN - 0.5
            tface(g, C_PIL, a, a1, zb, Z_PH)
            tface(g, C_PIL, a1, b1, zb, Z_PH)
            tface(g, C_PIL, b1, b, zb, Z_PH)
            continue
        if kind == 'win':
            wcol += 1
        # первые этажи (вне подиума) и цоколь
        if not on_podium(f):
            nm = 'lobc%d' % (fi % 2) if kind == 'corner' else (
                'lobd' if (f['name'] == 'E' and kind == 'log') else 'lob%d' % ((fi + wcol) % 2))
            panel(g, a, b, F0, F0 + LG, nm)
            zb = gmin(seg_pts(a, b, 0.5)) - 0.5
            if zb < F0:
                bn = 'basec%d' % (fi % 2) if kind == 'corner' else (
                    'baseg' if (f['name'] == 'E' and wcol == 3) else 'base%d' % ((fi + wcol) % 2))
                panel(g, a, b, zb, F0, bn, fv0=1.0 - (F0 - zb) / 6.0 if F0 - zb < 6.0 else 0.0)
        # типовые этажи
        k = 3
        while k < PH:
            z0, z1 = zf(k), zf(k + 1)
            if kind == 'corner':
                panel(g, a, b, z0, z1, 'lk%d' % ((k + fi) % 3))
            elif kind == 'log':
                ra, rb = face_pt(f, s0, -RC), face_pt(f, s1, -RC)
                panel(g, ra, rb, z0, z1, 'log%d' % ((k * 3 + fi) % 3))
            else:
                fr = frame_at(f, wcol, k)
                if fr and fr[0] == k:
                    nf = fr[1]
                    panel(g, a, b, zf(k), zf(k + nf), 'cw%d_%d' % (nf, (k + wcol) % 2))
                    build_frame(g, f, s0, s1, zf(k), zf(k + nf))
                    k += nf
                    continue
                nm = ('low%d' % ((k + wcol) % 2)) if k < BANDS[0] else 'win%d' % int((k * 7 + wcol * 3 + fi * 5) % NWV)
                panel(g, a, b, z0, z1, nm)
            k += 1
        if kind == 'log':
            build_loggias(g, f, s0, s1)
    # верхние этажи: сплошное остекление
    n = max(1, int(round(L / 1.6)))
    for i in range(n):
        panel(g, face_pt(f, L * i / n), face_pt(f, L * (i + 1) / n), Z_PH, Z_ROOF, 'ph%d' % ((i + fi) % 3))


def build_frame(g, f, s0, s1, z0, z1):
    """Оранжевая рама вокруг витража в 2–3 этажа: четыре бруса с выносом FR_OUT."""
    e0, e1 = s0 + 0.05, s1 - 0.05
    parts = [(e0, e0 + FR_W, z0, z1), (e1 - FR_W, e1, z0, z1),
             (e0 + FR_W, e1 - FR_W, z0, z0 + FR_W), (e0 + FR_W, e1 - FR_W, z1 - FR_W, z1)]
    for sa, sb, za, zb in parts:
        P = [face_pt(f, sa), face_pt(f, sb), face_pt(f, sb, FR_OUT), face_pt(f, sa, FR_OUT)]
        pg = Polygon(P)
        cen = np.mean(P, 0)
        for i in range(1, 4):                 # задняя грань (i = 0) прилегает к фасаду
            p, q = P[i], P[(i + 1) % 4]
            tface(g, C_ORANGE, p, q, za, zb, toward=(p + q) - cen)
        flat(g, 'trim', pg, zb, True, C_ORANGE)
        flat(g, 'trim', pg, za, False, C_ORANGE)


def build_loggias(g, f, s0, s1):
    """Средняя колонка: лоджии глубиной RC — боковые стенки, плиты с белой кромкой, стеклянные ограждения."""
    a, b = face_pt(f, s0), face_pt(f, s1)
    ra, rb = face_pt(f, s0, -RC), face_pt(f, s1, -RC)
    z_lo = zf(3)
    tface(g, C_PIL, a, ra, z_lo, Z_PH, toward=face_pt(f, (s0 + s1) / 2, -RC / 2))
    tface(g, C_PIL, rb, b, z_lo, Z_PH, toward=face_pt(f, (s0 + s1) / 2, -RC / 2))
    for k in range(3, PH + 1):
        z = zf(k)
        pg = Polygon([ra, rb, b, a])
        slab(g, pg, z - 0.22, z, C_SOFFIT, top_col=(170, 166, 160))
        if k < PH:
            rail(g, [a, b], z)


def corner_poly(fa, fb):
    """Плита углового балкона в плане: L-образная, выступает на BO за оба фасада у угла."""
    Q = fa['p0'] + fa['d'] * fa['L']
    d, n = fa['d'], fa['n']
    return [Q - d * CB, Q - d * CB + n * BO, Q + n * BO + d * BO, Q + d * BO - n * CB, Q - n * CB, Q]


def build_corners(g):
    for i in range(4):
        fa, fb = FACES[i], FACES[(i + 1) % 4]
        P = corner_poly(fa, fb)
        pg = Polygon(P)
        podium_corner = on_podium(fa) or on_podium(fb)
        k_first = 3
        for k in range(k_first, PH + 1):
            z = zf(k)
            band = k in BANDS or k == PH
            if band:
                continue                          # на этих отметках плиту заменяет пояс
            if k == 3 and podium_corner and fa['name'] == 'W':
                continue                          # юго-западный угол — над подиумом
            slab(g, pg, z - 0.24, z, C_SOFFIT, top_col=(168, 164, 158))
            if k < PH:
                rail(g, [P[0], P[1], P[2], P[3], P[4]], z)


def build_bands(g):
    """Коричневые пояса: кольцо вокруг башни с выносом до края угловых балконов; карниз над верхними этажами."""
    ring = Polygon([TP(TU0, TV0), TP(TU1, TV0), TP(TU1, TV1), TP(TU0, TV1)])
    for k in BANDS + (PH,):
        z = zf(k)
        out = ring.buffer(BO + 0.1, join_style=2)
        inner = ring.buffer(-0.5, join_style=2)
        slab(g, out.difference(inner), z - (0.7 if k == PH else 0.5), z + 0.12, C_BAND)
    out = ring.buffer(0.9, join_style=2)
    slab(g, out.difference(ring.buffer(-0.5, join_style=2)), Z_ROOF - 0.1, Z_CORN, C_BAND)


def build_roof(g):
    ring = Polygon([TP(TU0, TV0), TP(TU1, TV0), TP(TU1, TV1), TP(TU0, TV1)])
    flat(g, 'trim', ring.buffer(-0.5, join_style=2), Z_CORN - 0.05, True, C_DECK)
    # стеклянное ограждение террасы на крыше
    r_in = ring_of(ring.buffer(-0.35, join_style=2))
    rail(g, list(r_in), Z_CORN, 1.2, closed=True)
    # пергола: стойки по пилястрам и углам, обвязка, поперечные балки (рендер 3, фото 1)
    r0 = ring_of(ring.buffer(0.2, join_style=2))
    r1 = ring_of(ring.buffer(-3.4, join_style=2))
    for f in FACES:
        ss = [0.0] + [s0 for kind, s0, s1 in bays(f['L']) if kind == 'pil'] + [f['L']]
        for s in ss:
            for off in (0.2, -3.4):
                p = face_pt(f, s, off)
                tube(g, v3(p, Z_CORN), v3(p, Z_PERG), 0.36, C_PIL)
            tube(g, v3(face_pt(f, s, 0.2), Z_PERG - 0.25), v3(face_pt(f, s, -3.4), Z_PERG - 0.25), 0.5, C_PIL)
        # ламели между стойками
        for s in np.arange(0.8, f['L'] - 0.5, 0.8):
            tube(g, v3(face_pt(f, s, 0.2), Z_PERG - 0.1), v3(face_pt(f, s, -3.4), Z_PERG - 0.1), 0.14, C_PIL)
    for r in (r0, r1):
        for i in range(4):
            tube(g, v3(r[i], Z_PERG - 0.25), v3(r[(i + 1) % 4], Z_PERG - 0.25), 0.5, C_PIL)
    # выход на крышу и машинное помещение лифтов
    cx, cy = (TU0 + TU1) / 2, (TV0 + TV1) / 2
    core = Polygon([TP(cx - 6, cy - 4), TP(cx + 6, cy - 4), TP(cx + 6, cy + 4), TP(cx - 6, cy + 4)])
    r = ring_of(core)
    for i in range(4):
        a, b = r[i], r[(i + 1) % 4]
        n = max(1, int(round(np.linalg.norm(b - a) / 1.5)))
        for j in range(n):
            panel(g, a + (b - a) * j / n, a + (b - a) * (j + 1) / n, Z_CORN, Z_CORN + 3.0, 'pav')
    slab(g, core.buffer(0.4, join_style=2), Z_CORN + 3.0, Z_CORN + 3.4, C_BAND)
    mach = Polygon([TP(cx - 3, cy - 2), TP(cx + 3, cy - 2), TP(cx + 3, cy + 2), TP(cx - 3, cy + 2)])
    slab(g, mach, Z_CORN + 3.4, Z_CORN + 5.2, C_MACH)
    # кадки с зеленью вдоль перголы (рендер)
    for f in FACES:
        for s in np.arange(3.0, f['L'] - 2.5, 5.5):
            p = face_pt(f, s, -2.6)
            pl = Point(p).buffer(0.7, 4)
            slab(g, pl, Z_CORN, Z_CORN + 0.6, (96, 92, 88), top_col=C_PLANT)
            slab(g, Point(p).buffer(0.55, 5), Z_CORN + 0.6, Z_CORN + 1.6, C_PLANT)


def build_tower(g):
    for fi, f in enumerate(FACES):
        build_face(g, f, fi)
    build_corners(g)
    build_bands(g)
    build_roof(g)


# ============================================================================ подиум
def build_podium(g):
    pod = SITE_UV.difference(TOWER_UV)
    pxy = orient(poly_xy(pod), 1.0)
    r = ring_of(pxy)
    tower_xy = poly_xy(TOWER_UV)
    z_top = F0 + LG
    zc0 = z_top - 0.75
    k = 0
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        mid = (a + b) / 2
        if tower_xy.buffer(0.05).contains(Point(mid)):
            continue                              # стык с башней
        L = float(np.linalg.norm(b - a))
        n = max(1, int(round(L / SHOP_W)))
        zb = gmin(seg_pts(a, b, 0.5)) - 0.5
        for j in range(n):
            pa, pb = a + (b - a) * j / n, a + (b - a) * (j + 1) / n
            nm = 'shopd' if (j % 4 == 2) else 'shop%d' % ((k * 3 + j) % 5)
            panel(g, pa, pb, F0, zc0, nm)
            if zb < F0:
                tface(g, C_GRAN, pa, pb, zb, F0)
        k += 1
    # карниз-козырёк подиума: плита с выносом 1.2 м по наружным сторонам
    cor = poly_xy(SITE_UV).buffer(1.2, join_style=2).difference(tower_xy).difference(pxy)
    slab(g, cor, zc0, z_top + 0.25, C_BAND, bot_col=C_SOFFIT)
    # наружная полоса карниза над витринами (лицевая грань по контуру подиума)
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        if tower_xy.buffer(0.05).contains(Point((a + b) / 2)):
            continue
        tface(g, C_BAND, a, b, zc0, z_top)
    # терраса на кровле подиума
    flat(g, 'trim', pxy, z_top, True, C_DECK)
    edge = []
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        if tower_xy.buffer(0.05).contains(Point((a + b) / 2)):
            continue
        rail(g, [a, b], z_top + 0.25, 1.1)
        edge.append((a, b))
    # кадки и зонты террасы (рендер 3)
    for s in np.arange(3.0, W_U - 2.0, 6.0):
        p = TP(s, V_IN * 0.45)
        slab(g, Point(p).buffer(0.6, 4), z_top, z_top + 0.55, (96, 92, 88), top_col=C_PLANT)
        slab(g, Point(p).buffer(0.5, 5), z_top + 0.55, z_top + 1.5, C_PLANT)
    # цоколь подиума по периметру
    return edge


# ============================================================================ рельеф
def build_ground(g):
    """Рельеф вокруг (для отдельного просмотра; на карте узел Ground скрывается)."""
    st = 1
    xs = _T['x0'] + np.arange(0, _TH.shape[1], st) * _T['step'] - OX
    ys = _T['y0'] + np.arange(0, _TH.shape[0], st) * _T['step'] - OY
    Z = _TH[::st, ::st] - OZ - 0.03
    col = lin(C_GROUND)
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            Pq = [(xs[i], ys[j], Z[j, i]), (xs[i + 1], ys[j], Z[j, i + 1]), (xs[i + 1], ys[j + 1], Z[j + 1, i + 1]),
                  (xs[i], ys[j + 1], Z[j + 1, i])]
            g.quad('trim', Pq, NOUV, col, nref=UP)


# ============================================================================ экспорт glTF
MATS = {
    'glassy': dict(atlas=GLASSY, rough=0.32, metal=0.35),
    'matte': dict(atlas=MATTE, rough=0.82, metal=0.0),
    'trim': dict(color=(255, 255, 255), rough=0.7, metal=0.0, vcol=True),
    'rail': dict(color=(255, 255, 255), rough=0.15, metal=0.2, vcol=True, alpha=0.38),
}


def to_yup(a):
    a = np.asarray(a, np.float32)
    return np.stack([a[:, 0], a[:, 2], -a[:, 1]], axis=1)


def write_glb(groups, path, extras):
    bin_data = bytearray()
    views, accessors, meshes, nodes, images, textures, gl_mats = [], [], [], [], [], [], []

    def push(b, target=None):
        while len(bin_data) % 4:
            bin_data.append(0)
        off = len(bin_data)
        bin_data.extend(b)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(b)}
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    used = [m for m in MATS if any(m in g.prims for g in groups)]
    for m in used:
        d = MATS[m]
        pbr = {"metallicFactor": d['metal'], "roughnessFactor": d['rough']}
        gm = {"name": m, "pbrMetallicRoughness": pbr}
        if 'atlas' in d:
            buf = io.BytesIO()
            d['atlas'].img.save(buf, 'JPEG', quality=90, optimize=True)
            images.append({"bufferView": push(buf.getvalue()), "mimeType": "image/jpeg", "name": m})
            textures.append({"sampler": 0, "source": len(images) - 1})
            pbr["baseColorTexture"] = {"index": len(textures) - 1}
        else:
            pbr["baseColorFactor"] = [*lin(d['color']).tolist(), d.get('alpha', 1.0)]
        if 'alpha' in d:
            gm["alphaMode"] = "BLEND"
            gm["doubleSided"] = True
        gl_mats.append(gm)

    children = []
    for g in groups:
        prims = []
        for m in used:
            if m not in g.prims:
                continue
            pl, nl, ul, cl = g.prims[m]
            pos = to_yup(np.concatenate(pl).reshape(-1, 3))
            nrm = to_yup(np.concatenate(nl).reshape(-1, 3))
            uv = np.concatenate(ul).reshape(-1, 2).astype(np.float32)
            attrs = [("POSITION", pos, "VEC3"), ("NORMAL", nrm, "VEC3")]
            if 'atlas' in MATS[m]:
                attrs.append(("TEXCOORD_0", uv, "VEC2"))
            if MATS[m].get('vcol'):
                attrs.append(("COLOR_0", np.concatenate(cl).reshape(-1, 3).astype(np.float32), "VEC3"))
            acc = {}
            for key, arr, typ in attrs:
                a = {"bufferView": push(arr.astype(np.float32).tobytes(), 34962), "componentType": 5126,
                     "count": len(arr), "type": typ}
                if key == "POSITION":
                    a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()
                accessors.append(a)
                acc[key] = len(accessors) - 1
            prims.append({"attributes": acc, "material": used.index(m)})
        if not prims:
            continue
        meshes.append({"name": g.name, "primitives": prims})
        nodes.append({"name": g.name, "mesh": len(meshes) - 1})
        children.append(len(nodes) - 1)
    nodes.append({"name": ROOT, "children": children, "extras": extras})
    gltf = {"asset": {"version": "2.0", "generator": "build_novodvoryansky.py"},
            "scene": 0, "scenes": [{"nodes": [len(nodes) - 1]}], "nodes": nodes, "meshes": meshes,
            "materials": gl_mats, "textures": textures, "images": images,
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
            "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(bin_data)}]}
    js = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode()
    js += b" " * (-len(js) % 4)
    while len(bin_data) % 4:
        bin_data.append(0)
    total = 12 + 8 + len(js) + 8 + len(bin_data)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(bin_data), 0x004E4942) + bytes(bin_data))
    return total


# ============================================================================ main
def main():
    build_atlases()
    order = ['ND_Tower', 'Ground']
    groups = {k: Group(k) for k in order}
    build_tower(groups['ND_Tower'])
    build_podium(groups['ND_Tower'])
    build_ground(groups['Ground'])
    size = write_glb([groups[k] for k in order], OUT, {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура OSM way/879673388 и минимальная отметка рельефа под его вершинами (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
    })
    tris = {k: groups[k].ntris() for k in order}
    print('%s: %.0f KB; треугольников: %s; атласы: glassy %dx%d, matte %dx%d' % (
        OUT.name, size / 1024, tris, GLASSY.W, GLASSY.H, MATTE.W, MATTE.H))
    print('контур %.1f × %.1f м, башня %.1f × %.1f м; пол магазинов %.2f (рельеф %.2f..%.2f); '
          'верхние этажи с %.1f, кровля %.1f, карниз %.1f, пергола %.1f м над z0 (%.1f над полом)' % (
              W_U, D_V, TW, TD, F0, Z_MIN, F0, Z_PH, Z_ROOF, Z_CORN, Z_PERG, Z_PERG - F0))
    if '--textures' in sys.argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        GLASSY.img.save(HERE / 'preview' / 'atlas_glassy.jpg', quality=90)
        MATTE.img.save(HERE / 'preview' / 'atlas_matte.jpg', quality=90)


if __name__ == '__main__':
    main()
