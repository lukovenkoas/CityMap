"""Сжатие текстур в DDS/BC1 (DXT1) с готовыми mip-уровнями.

BC1 занимает в видеопамяти 0,5 байта на пиксель против 4 у JPG/PNG (браузер распаковывает их в RGBA8),
то есть в 8 раз меньше. Энкодер свой (numpy): конечные точки по главной оси цветов блока 4x4, затем
несколько итераций наименьших квадратов. Качество заметно выше, чем у кодера Pillow
(на тайле земли PSNR ~41 дБ против ~39; тонкая разметка не рассыпается).
Поддерживается всеми десктопными GPU (WEBGL_compressed_texture_s3tc); просмотрщик грузит через DDSLoader.
"""
import struct

import numpy as np
from PIL import Image

_W4 = np.array([0, 1, 1 / 3, 2 / 3], np.float32)   # доля второй конечной точки для индексов 0..3


def _to565(c):
    r = np.clip(np.round(c[..., 0] * 31 / 255), 0, 31).astype(np.uint32)
    g = np.clip(np.round(c[..., 1] * 63 / 255), 0, 63).astype(np.uint32)
    b = np.clip(np.round(c[..., 2] * 31 / 255), 0, 31).astype(np.uint32)
    return (r << 11) | (g << 5) | b


def _from565(v):
    return np.stack([((v >> 11) & 31) * (255 / 31), ((v >> 5) & 63) * (255 / 63), (v & 31) * (255 / 31)], -1).astype(np.float32)


def encode_bc1(img, iters=3):
    """RGB-изображение -> байты BC1 (блоки 4x4, построчно). Края дополняются повтором пикселей."""
    a = np.asarray(img.convert('RGB'), dtype=np.float32)
    h, w = a.shape[:2]
    H, W = -(-h // 4) * 4, -(-w // 4) * 4
    if (H, W) != (h, w):
        a = np.pad(a, ((0, H - h), (0, W - w), (0, 0)), mode='edge')
    B = a.reshape(H // 4, 4, W // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3)
    mean = B.mean(1)
    X = B - mean[:, None]
    cov = np.einsum('nki,nkj->nij', X, X)
    v = np.ones((len(B), 3), np.float32)
    for _ in range(8):                       # степенной метод: главная ось цветов блока
        v = np.einsum('nij,nj->ni', cov, v)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    t = np.einsum('nki,ni->nk', X, v)
    e0 = mean + v * t.max(1, keepdims=True)
    e1 = mean + v * t.min(1, keepdims=True)
    for it in range(iters + 1):
        q0, q1 = _to565(e0), _to565(e1)
        q0, q1 = np.maximum(q0, q1), np.minimum(q0, q1)   # q0 > q1 — режим 4 цветов
        c0, c1 = _from565(q0), _from565(q1)
        pal = c0[:, None] * (1 - _W4[None, :, None]) + c1[:, None] * _W4[None, :, None]
        idx = ((B[:, :, None, :] - pal[:, None]) ** 2).sum(-1).argmin(-1)
        if it == iters:
            break
        wt = _W4[idx]                         # уточнение конечных точек наименьшими квадратами
        a0 = 1 - wt
        A00, A01, A11 = (a0 * a0).sum(1), (a0 * wt).sum(1), (wt * wt).sum(1)
        b0, b1 = np.einsum('nk,nkc->nc', a0, B), np.einsum('nk,nkc->nc', wt, B)
        det = A00 * A11 - A01 * A01
        ok = np.abs(det) > 1e-6
        dd = np.where(ok, det, 1)[:, None]
        e0 = np.where(ok[:, None], np.clip((A11[:, None] * b0 - A01[:, None] * b1) / dd, 0, 255), c0)
        e1 = np.where(ok[:, None], np.clip((A00[:, None] * b1 - A01[:, None] * b0) / dd, 0, 255), c1)
    idx = np.where((q0 == q1)[:, None], 0, idx)
    bits = (idx.astype(np.uint64) << (2 * np.arange(16, dtype=np.uint64))).sum(1).astype(np.uint32)
    out = np.empty((len(B), 2), '<u4')
    out[:, 0] = q0 | (q1 << 16)
    out[:, 1] = bits
    return out.tobytes()


def save_dds(img, path):
    """Сохранить RGB-изображение как DDS/DXT1 с полной цепочкой mip-уровней (уменьшение усреднением)."""
    img = img.convert('RGB')
    w, h = img.size
    levels, cur = [], img
    while True:
        levels.append(encode_bc1(cur))
        if cur.size == (1, 1):
            break
        cur = cur.resize((max(1, cur.size[0] >> 1), max(1, cur.size[1] >> 1)), Image.BOX)
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000   # CAPS HEIGHT WIDTH PIXELFORMAT MIPMAPCOUNT LINEARSIZE
    pf = struct.pack('<II4sIIIII', 32, 0x4, b'DXT1', 0, 0, 0, 0, 0)
    hdr = struct.pack('<IIIIIII', 124, flags, h, w, len(levels[0]), 0, len(levels)) + b'\0' * 44 + pf \
        + struct.pack('<IIIII', 0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)
    with open(path, 'wb') as f:
        f.write(b'DDS ' + hdr)
        for lv in levels:
            f.write(lv)
