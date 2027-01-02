# -*- coding: utf-8 -*-
"""Процедурные текстуры фасадов и крыш (PIL).

Каждая фасадная текстура — один «шаг» фасада (BAY_W м) × один этаж; на стене
повторяется. Стена в текстуре светлая (почти белая), итоговый цвет даёт цвет
вершин (vertex color) — так один набор текстур обслуживает все здания.
UV: u = номер шага по длине стены, v = 1 - (z - z_этажа)/высота_этажа.
"""
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

S = 256

# style -> ширина шага фасада (пролёта), м
BAY_W = {'res': 3.0, 'panel': 3.2, 'brick': 2.8, 'house': 4.0, 'office': 2.0, 'ind': 6.0, 'shop': 4.0,
         'school': 3.4, 'stalinka': 3.2, 'glass': 1.5, 'tower': 3.0}
# style -> (пролётов, этажей) в одной текстуре: окна в ячейках разные, рисунок повторяется реже,
# а у каждого здания свой сдвиг (см. build_scene.wall_band)
CELLS = {'res': (4, 4), 'panel': (4, 4), 'brick': (4, 4), 'house': (2, 2), 'office': (4, 2), 'ind': (2, 1),
         'shop': (4, 1), 'school': (4, 2), 'stalinka': (4, 3), 'glass': (4, 2), 'tower': (4, 4)}
FH_TEX = {'res': 3.0, 'panel': 2.8, 'brick': 3.2, 'house': 3.0, 'office': 3.6, 'ind': 4.5, 'school': 3.6,
          'shop': 4.0, 'stalinka': 3.4, 'glass': 4.2, 'tower': 2.8}

# Маска стёкол для ночного режима просмотрщика: альфа-канал фасадной текстуры, 255 — стена, 128 — стекло.
# Рисуется попутно в _glass_fill и не трогает генератор случайных чисел: дневной рисунок не меняется.
_MASK = {'img': None, 'd': None}


def _mask_begin(w, h):
    _MASK['img'] = Image.new('L', (w, h), 0)
    _MASK['d'] = ImageDraw.Draw(_MASK['img'])


def _save(img, path):
    """Сохранить фасад: с маской стёкол в альфа-канале, если она начата (_mask_begin)."""
    if _MASK['img'] is not None:
        a = 255 - (np.array(_MASK['img'], np.uint16) * 127 // 255).astype(np.uint8)
        img = img.convert('RGB')
        img.putalpha(Image.fromarray(a.astype(np.uint8)))
        _MASK['img'] = _MASK['d'] = None
    img.save(path)


CURTAINS = [(226, 214, 180), (238, 230, 200), (222, 196, 190), (200, 196, 222), (196, 214, 226), (232, 220, 160),
            (210, 220, 190)]


def _wall(rng, base=236, amp=6, w=S, h=S, stains=0.0):
    a = np.full((h, w), base, np.float32) + np.array(rng.normal(0, amp, (h, w)), np.float32)
    if stains:   # крупные пятна и потёки
        k = rng.normal(0, 1, (max(2, h // 32), max(2, w // 32))).astype(np.float32)
        big = np.array(Image.fromarray(k).resize((w, h), Image.BICUBIC), np.float32)
        a += big * stains * 0.4
        for _ in range(int(w / 64 * stains / 3)):
            x = int(rng.integers(0, w))
            ln = int(rng.integers(h // 8, h // 2))
            y0 = int(rng.integers(0, h - ln))
            a[y0:y0 + ln, x:x + int(rng.integers(2, 6))] -= rng.uniform(4, 9)
    a = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.6)).convert('RGB')


def _glass_fill(d, x0, y0, x1, y1, rng, tint=(62, 70, 78), lit=False):
    """Стекло: вертикальный градиент «неба» + диагональный блик."""
    if x1 <= x0 or y1 <= y0:
        return
    if _MASK['d'] is not None:
        _MASK['d'].rectangle([x0, y0, x1, y1], fill=255)
    tint = tuple(int(c + rng.integers(-6, 7)) for c in tint)
    if lit:
        tint = (96, 84, 62)
    k = rng.uniform(0.6, 1.4)
    for y in range(y0, y1 + 1):
        t = (y - y0) / max(1, y1 - y0)
        c = tuple(int(tint[i] + (44 - 34 * t) * k * (0.84, 0.92, 1.0)[i]) for i in range(3))
        d.line([x0, y, x1, y], fill=c)
    if rng.random() < 0.6:   # блик
        w = x1 - x0
        sx = x0 + int(rng.uniform(-0.3, 0.7) * w)
        bw = max(2, int(w * rng.uniform(0.08, 0.2)))
        for y in range(y0, y1 + 1):
            xx = sx + (y1 - y) // 2
            a, b = max(x0, xx), min(x1, xx + bw)
            if b > a:
                t = (y - y0) / max(1, y1 - y0)
                c = tuple(min(255, int(tint[i] + (44 - 34 * t) * k * (0.84, 0.92, 1.0)[i]) + 24) for i in range(3))
                d.line([a, y, b, y], fill=c)


def _window(d, rng, x0, y0, x1, y1, kind=None, fw=None, recess=4):
    """Окно в проёме: откос с тенью, рама, створки, шторы/жалюзи. kind=None — случайный."""
    kind = kind or rng.choice(['pvc', 'pvc', 'pvc', 'pvc3', 'wood', 'old', 'curt', 'curt', 'blind', 'lit'])
    w, h = x1 - x0, y1 - y0
    fw = fw or max(3, int(min(w, h) * 0.05))
    # откос: тень сверху и слева, светлее снизу
    d.rectangle([x0, y0, x1, y1], fill=(150, 150, 148))
    d.rectangle([x0, y0, x1, y0 + recess], fill=(108, 108, 106))
    d.rectangle([x0, y0, x0 + recess, y1], fill=(124, 124, 122))
    x0, y0, x1, y1 = x0 + recess, y0 + recess, x1 - recess // 2, y1 - 1
    frame = {'pvc': (246, 246, 244), 'pvc3': (246, 246, 244), 'curt': (244, 244, 242), 'blind': (244, 244, 242),
             'lit': (240, 240, 236), 'wood': (120, 84, 56), 'old': (214, 210, 196)}[kind]
    if kind == 'old':
        frame = tuple(int(c) for c in rng.choice([(214, 210, 196), (180, 186, 170), (200, 190, 168)]))
    d.rectangle([x0, y0, x1, y1], fill=frame)
    gx0, gy0, gx1, gy1 = x0 + fw, y0 + fw, x1 - fw, y1 - fw
    _glass_fill(d, gx0, gy0, gx1, gy1, rng, lit=(kind == 'lit'))
    if kind == 'curt':
        c = CURTAINS[int(rng.integers(len(CURTAINS)))]
        cw = int((gx1 - gx0) * rng.uniform(0.18, 0.32))
        d.rectangle([gx0, gy0, gx0 + cw, gy1], fill=c)
        d.rectangle([gx1 - cw, gy0, gx1, gy1], fill=tuple(int(v * 0.94) for v in c))
        d.rectangle([gx0, gy0, gx1, gy0 + int((gy1 - gy0) * 0.08)], fill=tuple(int(v * 0.97) for v in c))
    if kind == 'blind':
        down = int((gy1 - gy0) * rng.uniform(0.3, 0.9))
        for y in range(gy0, gy0 + down, 3):
            d.line([gx0, y, gx1, y], fill=(226, 224, 216))
    # переплёты
    if kind in ('pvc', 'curt', 'blind', 'lit'):
        mx = gx0 + int((gx1 - gx0) * rng.choice([0.5, 0.4, 0.6]))
        d.rectangle([mx - fw // 2, y0, mx + fw // 2, y1], fill=frame)
    elif kind == 'pvc3':
        for f in (1 / 3, 2 / 3):
            mx = gx0 + int((gx1 - gx0) * f)
            d.rectangle([mx - fw // 2, y0, mx + fw // 2, y1], fill=frame)
    else:   # деревянные: две створки + фрамуга
        mx = (gx0 + gx1) // 2
        d.rectangle([mx - fw // 2, y0, mx + fw // 2, y1], fill=frame)
        ty = gy0 + int((gy1 - gy0) * 0.27)
        d.rectangle([x0, ty - fw // 2, x1, ty + fw // 2], fill=frame)


def _sill(d, x0, x1, y, col=(206, 206, 204)):
    d.rectangle([x0 - 5, y, x1 + 5, y + 5], fill=col)
    d.line([x0 - 5, y + 6, x1 + 5, y + 6], fill=(150, 150, 150))


def _ac(d, rng, x, y, sc):
    w, h = int(0.8 * sc), int(0.55 * sc)
    d.rectangle([x, y + h, x + w, y + h + 3], fill=(150, 150, 150))   # тень
    d.rectangle([x, y, x + w, y + h], fill=(232, 232, 230))
    cx, cy, r = x + w * 0.68, y + h / 2, h * 0.36
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(176, 178, 180))
    for k in range(4):
        d.line([x + 4, y + 6 + k * (h - 10) // 4, x + int(w * 0.4), y + 6 + k * (h - 10) // 4], fill=(190, 190, 190))


def _sheet(nb, nf):
    return nb * S, nf * S


def _cells(img_w, img_h):
    return [(c * S, r * S) for r in range(img_h // S) for c in range(img_w // S)]


def _facade_windows(out_dir, name, rng, base, amp, stains, win_w, win_h, sill_h, extra=None, seams=None,
                    kinds=None, ac=0.15):
    """Общий фасад с окнами: каждая ячейка — пролёт x этаж, окно по центру."""
    nb, nf = CELLS[name]
    bay, fh = BAY_W[name], FH_TEX[name]
    W, H = _sheet(nb, nf)
    img = _wall(rng, base, amp, W, H, stains)
    _mask_begin(W, H)
    d = ImageDraw.Draw(img)
    pxu, pxv = S / bay, S / fh
    for cx0, cy0 in _cells(W, H):
        if seams:
            seams(d, cx0, cy0)
        w, h = win_w * pxu, win_h * pxv
        x0 = int(cx0 + S / 2 - w / 2 + rng.integers(-2, 3))
        y1 = int(cy0 + S - sill_h * pxv)
        y0 = int(y1 - h)
        if extra:
            extra(d, x0, y0, int(x0 + w), y1)
        _window(d, rng, x0, y0, int(x0 + w), y1, kind=(rng.choice(kinds) if kinds else None))
        _sill(d, x0, int(x0 + w), y1)
        if rng.random() < ac:
            side = rng.random() < 0.5
            ax = x0 - int(0.95 * pxu) if side else int(x0 + w) + int(0.15 * pxu)
            ax = min(max(cx0 + 2, ax), cx0 + S - int(0.8 * pxu) - 2)
            _ac(d, rng, ax, int(y0 + rng.uniform(0.1, 0.5) * h), pxu)
    _save(img, os.path.join(out_dir, 'facade_%s.png' % name))


def _facade_tower(out_dir, rng):
    """tower — советская 10–16-этажка 1970–80-х с облицовкой мелкой плиткой (по фото пользователя,
    Набережна Перемоги 44/1): в пролёте пара окон (широкое + узкое), каждый 4-й пролёт по длине —
    вертикальная полоса лоджий. Пилоны между пролётами — геометрия (build_scene.tower_fins)."""
    nb, nf = CELLS['tower']
    bay, fh = BAY_W['tower'], FH_TEX['tower']
    W, H = _sheet(nb, nf)
    img = _wall(rng, 238, 4, W, H, 7)
    a = np.array(img, np.float32)
    pxu, pxv = S / bay, S / fh
    tw, th = pxu * 0.24, pxv * 0.2          # плитка ~24 x 20 см
    xs, ys = np.arange(W), np.arange(H)
    gx = (np.mod(xs, tw) < 1.2).astype(np.float32)
    gy = (np.mod(ys, th) < 1.2).astype(np.float32)
    grid = np.maximum(gx[None, :], gy[:, None])
    tile = rng.normal(0, 3.5, (int(H / th) + 2, int(W / tw) + 2)).astype(np.float32)   # разнотон плиток
    a += tile[(ys / th).astype(int)][:, (xs / tw).astype(int)][:, :, None]
    a -= grid[:, :, None] * 14
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    _mask_begin(W, H)
    d = ImageDraw.Draw(img)
    for cx0, cy0 in _cells(W, H):
        col = (cx0 // S) % nb
        # межэтажный пояс: чуть темнее, тонкая тень
        d.rectangle([cx0, cy0 + S - 4, cx0 + S, cy0 + S], fill=(214, 212, 206))
        if col == 2:   # лоджия: проём на весь пролёт, экран ограждения снизу
            x0, x1 = int(cx0 + 0.22 * pxu), int(cx0 + S - 0.22 * pxu)
            y0, y1 = int(cy0 + 0.08 * pxv), int(cy0 + S - 0.06 * pxv)
            ys_ = int(y1 - 1.0 * pxv)           # верх экрана
            d.rectangle([x0, y0, x1, ys_], fill=(64, 64, 64))
            d.rectangle([x0, y0, x1, y0 + 10], fill=(40, 40, 40))
            if rng.random() < 0.55:   # остеклена
                k = 3
                for j in range(k):
                    _window(d, rng, x0 + 4 + j * (x1 - x0 - 8) // k, y0 + 10, x0 + 4 + (j + 1) * (x1 - x0 - 8) // k,
                            ys_ - 2, kind=rng.choice(['pvc', 'old', 'curt', 'wood']), fw=5, recess=2)
            else:
                inner_w = int(rng.integers(int((x1 - x0) * 0.25), int((x1 - x0) * 0.45)))
                _window(d, rng, x0 + 14, y0 + 22, x0 + 14 + inner_w, ys_ - 2, fw=5, recess=3)
                _window(d, rng, x1 - 70, y0 + 22, x1 - 14, ys_ - 2, kind='old', fw=5, recess=3)   # дверь
            scr = int(rng.integers(196, 226))
            d.rectangle([x0, ys_, x1, y1], fill=(scr, scr - 2, scr - 6))
            d.rectangle([x0, ys_, x1, ys_ + 4], fill=(150, 150, 148))
            d.rectangle([x0, y1 - 3, x1, y1], fill=(120, 120, 118))
            continue
        # пара окон: широкое + узкое (на части ячеек порядок зеркальный)
        y1 = int(cy0 + S - 0.82 * pxv)
        y0 = int(y1 - 1.42 * pxv)
        ww, wn, gap = 1.3 * pxu, 0.62 * pxu, 0.28 * pxu
        left = cx0 + (S - ww - wn - gap) / 2
        if (cx0 // S + cy0 // S) % 2:
            spans = [(left, left + wn), (left + wn + gap, left + wn + gap + ww)]
        else:
            spans = [(left, left + ww), (left + ww + gap, left + ww + gap + wn)]
        kind = rng.choice(['pvc', 'pvc', 'wood', 'old', 'curt', 'blind', 'lit'])
        for xa, xb in spans:
            _window(d, rng, int(xa), y0, int(xb), y1, kind=kind if rng.random() < 0.7 else None, recess=5)
        _sill(d, int(spans[0][0]), int(spans[1][1]), y1, col=(196, 196, 194))
        if rng.random() < 0.12:
            _ac(d, rng, int(spans[1][1]) + 6 if spans[1][1] + pxu * 0.8 < cx0 + S else int(spans[0][0]) - int(0.85 * pxu),
                int(y0 + 0.3 * (y1 - y0)), pxu)
    _save(img, os.path.join(out_dir, 'facade_tower.png'))


def make_all(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(7)

    # res — штукатурка, окна разных типов
    _facade_windows(out_dir, 'res', rng, 236, 5, 6, 1.45, 1.5, 0.85,
                    seams=lambda d, x, y: d.rectangle([x, y + S - 5, x + S, y + S], fill=(220, 220, 218)))

    # panel — панели со швами
    def panel_seams(d, x, y):
        d.rectangle([x, y, x + 2, y + S], fill=(176, 176, 174))
        d.rectangle([x, y + S - 3, x + S, y + S], fill=(176, 176, 174))
        d.rectangle([x + S // 2, y + S - 3 - 2, x + S // 2 + 1, y + S - 3], fill=(190, 190, 190))
    _facade_windows(out_dir, 'panel', rng, 232, 3, 9, 1.5, 1.45, 0.8, seams=panel_seams, ac=0.2)

    # brick — кладка, перемычки над окнами
    nb, nf = CELLS['brick']
    W, H = _sheet(nb, nf)

    def brick_seams(d, x, y):
        pass
    _facade_windows(out_dir, 'brick', rng, 228, 3, 4, 1.2, 1.55, 0.95,
                    extra=lambda d, x0, y0, x1, y1: d.rectangle([x0 - 6, y0 - 14, x1 + 6, y0], fill=(206, 206, 204)))
    img = Image.open(os.path.join(out_dir, 'facade_brick.png'))
    glass_a = img.getchannel('A')             # маска стёкол: швы кладки её не трогают
    a = np.array(img.convert('RGB'), np.float32)
    for row, y in enumerate(range(0, H, 8)):     # швы кладки только по стене (не по светлым окнам/откосам)
        off = 0 if row % 2 else 12
        m = (a[y, :, 0] > 214) & (a[y, :, 0] < 245)
        a[y, m] *= 0.86
        for x in range(off, W, 24):
            seg = a[y:y + 8, x]
            mm = (seg[:, 0] > 214) & (seg[:, 0] < 245)
            seg[mm] *= 0.88
    rr = np.random.default_rng(3).normal(0, 5, (H // 8 + 1, W // 24 + 2))   # разнотон кирпичей
    yy, xx = np.mgrid[0:H, 0:W]
    var = rr[yy // 8, (xx + (yy // 8 % 2) * 12) // 24]
    wallm = (a[..., 0] > 200) & (a[..., 0] < 245)
    a[wallm] += var[wallm][:, None]
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    img.putalpha(glass_a)
    img.save(os.path.join(out_dir, 'facade_brick.png'))

    # stalinka — штукатурка, высокие окна, сандрики и межэтажный карниз
    def stal_extra(d, x0, y0, x1, y1):
        d.rectangle([x0 - 12, y0 - 20, x1 + 12, y0 - 8], fill=(250, 250, 248))
        d.rectangle([x0 - 12, y0 - 8, x1 + 12, y0 - 5], fill=(170, 170, 168))
        d.rectangle([x0 - 8, y0 - 4, x0 - 2, y1], fill=(248, 248, 246))
        d.rectangle([x1 + 2, y0 - 4, x1 + 8, y1], fill=(248, 248, 246))
    _facade_windows(out_dir, 'stalinka', rng, 232, 4, 7, 1.35, 1.95, 0.9, extra=stal_extra,
                    kinds=['wood', 'wood', 'old', 'pvc', 'curt', 'pvc'], ac=0.1,
                    seams=lambda d, x, y: (d.rectangle([x, y + S - 10, x + S, y + S - 4], fill=(250, 250, 248)),
                                           d.rectangle([x, y + S - 4, x + S, y + S], fill=(176, 176, 174))))

    # house — частный дом: окно с наличником
    _facade_windows(out_dir, 'house', rng, 238, 5, 5, 1.2, 1.3, 0.9, ac=0.1,
                    extra=lambda d, x0, y0, x1, y1: d.rectangle([x0 - 9, y0 - 9, x1 + 9, y1 + 9], fill=(255, 255, 255)),
                    kinds=['pvc', 'pvc', 'wood', 'curt', 'old'])

    # school — большие трёхстворчатые окна
    _facade_windows(out_dir, 'school', rng, 236, 4, 5, 2.4, 1.9, 0.8, kinds=['pvc3', 'pvc3', 'blind', 'old'], ac=0.05)

    # office — ленточное остекление с импостами, глухая полоса перекрытия
    nb, nf = CELLS['office']
    W, H = _sheet(nb, nf)
    img = Image.new('RGB', (W, H), (226, 228, 230))
    _mask_begin(W, H)
    d = ImageDraw.Draw(img)
    for cx0, cy0 in _cells(W, H):
        _glass_fill(d, cx0, cy0, cx0 + S, cy0 + int(S * 0.76), rng, tint=(52, 72, 92))
        d.rectangle([cx0, cy0, cx0 + 5, cy0 + S], fill=(196, 200, 206))
        d.rectangle([cx0, cy0 + int(S * 0.76), cx0 + S, cy0 + int(S * 0.79)], fill=(196, 200, 206))
        if rng.random() < 0.3:
            for y in range(cy0 + 4, cy0 + int(S * 0.76 * rng.uniform(0.3, 0.9)), 4):
                d.line([cx0 + 6, y, cx0 + S, y], fill=(214, 216, 214))
    _save(img, os.path.join(out_dir, 'facade_office.png'))

    # glass — навесная стена (стекло + белая сетка импостов/ригелей), для ТРЦ и т.п.
    nb, nf = CELLS['glass']
    W, H = _sheet(nb, nf)
    img = Image.new('RGB', (W, H), (240, 240, 240))
    _mask_begin(W, H)
    d = ImageDraw.Draw(img)
    for cx0, cy0 in _cells(W, H):
        _glass_fill(d, cx0, cy0, cx0 + S, cy0 + S, rng, tint=(70, 96, 112))
        d.rectangle([cx0, cy0, cx0 + 7, cy0 + S], fill=(246, 246, 246))
        for f in (0.0, 0.62):
            y = cy0 + int(S * f)
            d.rectangle([cx0, y, cx0 + S, y + 7], fill=(246, 246, 246))
    _save(img, os.path.join(out_dir, 'facade_glass.png'))

    # ind — профлист/панели + ленточное окно у верха
    nb, nf = CELLS['ind']
    W, H = _sheet(nb, nf)
    img = _wall(rng, 226, 4, W, H, 8)
    a = np.array(img, np.float32)
    a[:, :] *= (0.94 + 0.06 * (np.sin(np.arange(W) / 6.0) > 0))[None, :, None]
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    _mask_begin(W, H)
    d = ImageDraw.Draw(img)
    for cx0, cy0 in _cells(W, H):
        _window(d, rng, cx0 + 14, cy0 + int(0.1 * S), cx0 + S - 14, cy0 + int(0.36 * S), kind='pvc3', recess=3)
        if rng.random() < 0.5:
            d.rectangle([cx0 + 40, cy0 + int(0.55 * S), cx0 + 110, cy0 + S], fill=(150, 152, 150))
            d.rectangle([cx0 + 40, cy0 + int(0.55 * S), cx0 + 110, cy0 + int(0.55 * S) + 4], fill=(110, 110, 110))
    _save(img, os.path.join(out_dir, 'facade_ind.png'))

    # shop — витрины, двери, вывески разных цветов (первый этаж)
    nb, nf = CELLS['shop']
    W, H = _sheet(nb, nf)
    img = _wall(rng, 236, 4, W, H, 4)
    _mask_begin(W, H)
    d = ImageDraw.Draw(img)
    signs = [(196, 48, 40), (40, 86, 160), (36, 128, 72), (236, 180, 40), (240, 240, 236), (60, 60, 64), (210, 100, 30)]
    for i, (cx0, cy0) in enumerate(_cells(W, H)):
        sc = signs[int(rng.integers(len(signs)))]
        d.rectangle([cx0, cy0 + int(0.06 * S), cx0 + S, cy0 + int(0.19 * S)], fill=sc)
        tc = (250, 250, 250) if sum(sc) < 500 else (40, 40, 40)
        for k in range(int(rng.integers(3, 7))):   # «буквы»
            lx = cx0 + 30 + k * 26
            d.rectangle([lx, cy0 + int(0.09 * S), lx + 16, cy0 + int(0.16 * S)], fill=tc)
        _window(d, rng, cx0 + 10, cy0 + int(0.24 * S), cx0 + S - 10, cy0 + int(0.97 * S), kind='pvc3', fw=6, recess=3)
        if i % 2 == 0:   # дверь
            d.rectangle([cx0 + S // 2 - 26, cy0 + int(0.3 * S), cx0 + S // 2 + 26, cy0 + S], fill=(70, 72, 74))
            _glass_fill(d, cx0 + S // 2 - 20, cy0 + int(0.34 * S), cx0 + S // 2 + 20, cy0 + S - 8, rng)
    _save(img, os.path.join(out_dir, 'facade_shop.png'))

    # остеклённый балкон/лоджия: один пролёт x один этаж; низ — экран, верх — рамы
    img = Image.new('RGB', (S, S), (236, 236, 234))
    d = ImageDraw.Draw(img)
    a = np.array(img, np.float32)
    a[int(S * 0.6):, :] *= (0.93 + 0.07 * (np.sin(np.arange(S) / 3.0) > 0))[None, :, None]
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    _mask_begin(S, S)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, S, 8], fill=(200, 200, 198))
    for k in range(3):
        x0 = k * S // 3
        _window(d, rng, x0 + 2, 8, x0 + S // 3 - 2, int(S * 0.6) - 2, kind=rng.choice(['pvc', 'curt', 'old', 'blind']),
                fw=6, recess=0)
    d.rectangle([0, int(S * 0.6) - 3, S, int(S * 0.6) + 3], fill=(170, 170, 168))
    _save(img, os.path.join(out_dir, 'balcony_glz.png'))

    # plain — стена без окон (цоколь, парапет, торцы)
    _wall(rng, 236, 5, S, S, 5).save(os.path.join(out_dir, 'wall_plain.png'))

    # ---- заборы (RGBA, один пролёт 2.5 м x вся высота; u = длина/2.5, v: 0 верх, 1 низ)
    W_, H_ = 256, 128
    # металлический решётчатый
    img = Image.new('RGBA', (W_, H_), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    col = (52, 58, 55, 255)
    for x in range(4, W_, 10):
        d.rectangle([x, 4, x + 3, H_ - 1], fill=col)
    d.rectangle([0, 6, W_, 12], fill=col)
    d.rectangle([0, H_ - 18, W_, H_ - 12], fill=col)
    d.rectangle([0, 0, 7, H_], fill=col)
    img.save(os.path.join(out_dir, 'fence_metal.png'))
    # сетка-рабица
    img = Image.new('RGBA', (W_, H_), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    col = (150, 156, 150, 255)
    for k in range(-H_, W_ + H_, 10):
        d.line([k, 0, k + H_, H_], fill=col, width=2)
        d.line([k, H_, k + H_, 0], fill=col, width=2)
    d.rectangle([0, 0, 4, H_], fill=(90, 96, 92, 255))
    d.rectangle([0, 0, W_, 2], fill=(90, 96, 92, 255))
    img.save(os.path.join(out_dir, 'fence_mesh.png'))
    # бетонные плиты (типовой «бетонный забор»)
    img = Image.new('RGBA', (W_, H_), (176, 172, 164, 255))
    d = ImageDraw.Draw(img)
    for y in range(10, H_ - 6, 18):
        for x in range(10, W_ - 10, 26):
            d.rectangle([x, y, x + 18, y + 10], fill=(160, 156, 148, 255))
    d.rectangle([0, 0, 6, H_], fill=(140, 136, 130, 255))
    img.save(os.path.join(out_dir, 'fence_concrete.png'))
    # профлист / сплошной металлический
    img = Image.new('RGBA', (W_, H_), (0, 0, 0, 255))
    a = np.zeros((H_, W_, 4), np.uint8)
    wave = (np.sin(np.arange(W_) / W_ * 2 * np.pi * 14) * 0.5 + 0.5)
    for i, c in enumerate((112, 120, 112)):
        a[:, :, i] = (c * (0.8 + 0.25 * wave))[None, :].astype(np.uint8)
    a[:, :, 3] = 255
    a[:, :4, :3] = 70
    Image.fromarray(a).save(os.path.join(out_dir, 'fence_sheet.png'))

    # крыша плоская — битум/гравий
    a = rng.normal(188, 16, (S, S)).astype(np.float32)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    img.convert('RGB').save(os.path.join(out_dir, 'roof_flat.png'))
    # крыша скатная — шум с лёгкими полосами
    a = rng.normal(225, 10, (S, S)).astype(np.float32)
    a += (np.sin(np.arange(S) / S * 2 * np.pi * 16) * 10)[None, :]
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
    img.convert('RGB').save(os.path.join(out_dir, 'roof_pitched.png'))

    _facade_tower(out_dir, np.random.default_rng(11))   # свой генератор: не сдвигает рисунок прочих текстур


if __name__ == '__main__':
    import sys
    make_all(sys.argv[1])
