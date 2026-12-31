"""Процедурні безшовні текстури для моделі театру (numpy + Pillow).

Кожна функція повертає масив float (N, N, 3) у діапазоні 0..1 (значення вже в sRGB). Безшовність забезпечує
шум, згенерований через FFT (він періодичний за побудовою); стовпчики/рядки візерунків
підібрані кратними розміру текстури.
Вісь рядків зображення (v) на стінах відповідає висоті, тому «потьоки» витягнуті вздовж рядків.
"""
import io

import numpy as np
from PIL import Image


def fnoise(n, beta, aniso=(1.0, 1.0), seed=0):
    """Періодичний шум 1/f^beta. aniso[0] > 1 - плями витягнуті вертикально (вздовж v),
    aniso[1] > 1 - горизонтально (вздовж u)."""
    rng = np.random.default_rng(seed)
    F = np.fft.fft2(rng.standard_normal((n, n)))
    fx = np.fft.fftfreq(n)[None, :] * aniso[1]
    fy = np.fft.fftfreq(n)[:, None] * aniso[0]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0
    F *= f ** -beta
    F[0, 0] = 0
    r = np.real(np.fft.ifft2(F))
    return (r - r.mean()) / (r.std() + 1e-12)


def smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t)[..., None] if np.ndim(t) == 2 else t
    return a * (1 - t) + b * t


def concrete(n=1024, base=(0.70, 0.70, 0.68), seed=1, streak=0.17, stains=0.35, formwork=None):
    blot = fnoise(n, 1.7, seed=seed)
    mid = fnoise(n, 1.1, seed=seed + 1)
    pores = fnoise(n, 0.0, seed=seed + 2)
    streaks = fnoise(n, 1.3, aniso=(14, 1), seed=seed + 3)       # вертикальні потьоки
    dirt = fnoise(n, 2.0, seed=seed + 4)
    lum = 1 + 0.05 * blot + 0.035 * mid + 0.025 * pores - streak * smooth(streaks, 0.3, 2.2)
    lum -= 0.12 * (pores < -2.6)                                   # раковини
    img = np.asarray(base)[None, None] * lum[..., None]
    stain_t = smooth(dirt, 0.6, 2.2) * stains                       # темні зеленкувато-сірі плями
    img = mix(img, img * np.array([0.72, 0.76, 0.70]), stain_t)
    if formwork:                                                    # шви опалубки (горизонтальні)
        rows = np.arange(n)
        seam = (rows % (n // formwork) < 2)[:, None]
        img = np.where(seam[..., None], img * 0.86, img)
    return np.clip(img, 0, 1)


def painted_wall(n=1024, seed=11):
    """Побілений бетон/штукатурка: облущування до сірого бетону, місцями цегла, потьоки бруду."""
    paint = np.array([0.88, 0.89, 0.90])
    base = concrete(n, base=(0.62, 0.62, 0.60), seed=seed, streak=0.05, stains=0.15)
    peel = fnoise(n, 1.9, seed=seed + 5) + 0.25 * fnoise(n, 0.8, seed=seed + 6)
    lum = 1 + 0.025 * fnoise(n, 1.2, seed=seed + 7) - 0.12 * smooth(fnoise(n, 1.3, (16, 1), seed + 8), 0.2, 2.4)
    img = paint[None, None] * lum[..., None]
    # цегла під штукатуркою
    rows, cols = np.mgrid[0:n, 0:n]
    bh, bw = n // 64, n // 16
    off = ((rows // bh) % 2) * (bw // 2)
    mortar = ((rows % bh) < 2) | (((cols + off) % bw) < 2)
    brick_col = np.array([0.55, 0.30, 0.24]) * (1 + 0.12 * fnoise(n, 0.5, seed=seed + 9))[..., None]
    brick = np.where(mortar[..., None], np.array([0.70, 0.67, 0.62]), brick_col)
    m_concrete = smooth(peel, 1.15, 1.35)
    m_brick = smooth(peel, 2.35, 2.5) * smooth(fnoise(n, 1.5, seed=seed + 10), 0.5, 0.9)
    img = mix(img, base, m_concrete)
    img = mix(img, brick, m_brick)
    # тонка темна облямівка навколо облущених ділянок
    edge = smooth(peel, 1.05, 1.15) * (1 - m_concrete)
    img = mix(img, img * 0.82, edge)
    return np.clip(img, 0, 1)


def soffit(n=1024, seed=21):
    """Стеля оболонки: темні дерев'яні дошки, сітка панелей, плями від протікань."""
    rows, cols = np.mgrid[0:n, 0:n]
    boards = 32
    bh = n // boards
    bi = rows // bh
    rng = np.random.default_rng(seed)
    tone = rng.uniform(0.75, 1.2, boards)[bi]
    grain = fnoise(n, 1.0, aniso=(1, 30), seed=seed + 1)            # волокна вздовж дощок
    lum = tone * (1 + 0.10 * grain + 0.05 * fnoise(n, 1.6, seed=seed + 2))
    img = np.array([0.42, 0.33, 0.25])[None, None] * lum[..., None]
    seam = (rows % bh) < 2
    panel = (cols % (n // 8)) < 3
    img = np.where((seam | panel)[..., None], img * 0.55, img)
    leak = fnoise(n, 1.9, seed=seed + 3)
    img = mix(img, np.array([0.52, 0.50, 0.47]) * (1 + 0.1 * grain)[..., None], smooth(leak, 1.3, 2.2) * 0.85)
    img = mix(img, img * 0.6, smooth(-leak, 1.2, 2.4) * 0.6)
    return np.clip(img, 0, 1)


def paving(n=1024, seed=31):
    """Плити різного розміру, рожево-сірий граніт, як на містку (фото 4)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n, 3))
    row_h = n // 8
    joints = np.zeros((n, n), bool)
    palette = np.array([[0.62, 0.55, 0.53], [0.55, 0.53, 0.52], [0.66, 0.60, 0.56], [0.50, 0.47, 0.46]])
    speck = fnoise(n, 0.0, seed=seed + 1)
    for r in range(8):
        y0 = r * row_h
        x = int(rng.integers(0, n // 4))
        widths = []
        while sum(widths) < n:
            widths.append(int(rng.integers(n // 10, n // 4)))
        widths[-1] -= sum(widths) - n
        for w in widths:
            xs = (np.arange(x, x + w) % n)
            col = palette[rng.integers(len(palette))] * rng.uniform(0.92, 1.08)
            img[y0:y0 + row_h, xs] = col
            joints[y0:y0 + row_h, xs[0]] = True
            x += w
        joints[y0:y0 + 2] = True
    img *= (1 + 0.06 * speck + 0.05 * fnoise(n, 1.5, seed=seed + 2))[..., None]
    img[joints] *= 0.55
    img = mix(img, img * np.array([0.8, 0.85, 0.75]), smooth(fnoise(n, 1.8, seed=seed + 3), 1.0, 2.5) * 0.5)
    return np.clip(img, 0, 1)


def corrugated(n=512, seed=41):
    """Хвилястий азбестоцементний шифер з лишайником."""
    cols = np.arange(n)
    wave = np.sin(cols / n * 2 * np.pi * 20)[None, :]
    lum = 1 + 0.12 * wave + 0.04 * fnoise(n, 1.4, seed=seed)
    img = np.array([0.55, 0.56, 0.55])[None, None] * lum[..., None]
    lich = fnoise(n, 1.6, seed=seed + 1)
    img = mix(img, np.array([0.45, 0.47, 0.36]), smooth(lich, 1.0, 2.2) * 0.7)
    rows = np.arange(n)
    img[(rows % (n // 2)) < 2] *= 0.7
    return np.clip(img, 0, 1)


def planks(n=512, seed=51):
    rows, cols = np.mgrid[0:n, 0:n]
    k = 16
    bi = rows // (n // k)
    tone = np.random.default_rng(seed).uniform(0.8, 1.15, k)[bi]
    lum = tone * (1 + 0.12 * fnoise(n, 1.0, aniso=(1, 25), seed=seed + 1))
    img = np.array([0.43, 0.32, 0.23])[None, None] * lum[..., None]
    img[(rows % (n // k)) < 2] *= 0.5
    return np.clip(img, 0, 1)


def painted_steel(n=256, seed=61):
    lum = 1 + 0.05 * fnoise(n, 1.2, aniso=(10, 1), seed=seed) - 0.08 * smooth(fnoise(n, 1.8, seed=seed + 1), 1.2, 2.4)
    img = np.array([0.80, 0.81, 0.83])[None, None] * lum[..., None]
    return np.clip(img, 0, 1)


def water(n=512, seed=71):
    lum = 1 + 0.035 * fnoise(n, 1.5, seed=seed) + 0.03 * fnoise(n, 0.6, aniso=(1, 3), seed=seed + 1)
    img = np.array([0.30, 0.42, 0.45])[None, None] * lum[..., None]
    return np.clip(img, 0, 1)


def to_jpeg(img, quality=85):
    buf = io.BytesIO()
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(buf, "JPEG", quality=quality)
    return buf.getvalue()
