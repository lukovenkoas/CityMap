"""Сколько стоит GLB-модель в просмотрщике: draw calls, треугольники, текстуры и их видеопамять.

    python tools/glb_stats.py buildings/trc/trc.glb [ещё.glb ...]
    python tools/glb_stats.py --budget buildings/new/new.glb      # проверить бюджет уникального здания

Draw calls считаются по примитивам на узлах (с тенями просмотрщик рисует каждый ещё раз в карту теней).
Видеопамять текстур — несжатый RGBA8 с mip-уровнями (так браузер хранит PNG/JPG).
С --budget код выхода 1, если модель вышла за бюджет уникального здания (см. CLAUDE.md).
"""
import json
import struct
import sys
from collections import Counter

# бюджет одного уникального здания (ориентира); дом ЖК «Баку» — исключение, на нём не экономим
BUDGET = {'draw_calls': 30, 'tris': 80_000, 'tex_mpix': 12.0, 'tex_side': 4096}


def img_size(b):
    if b[:8] == b'\x89PNG\r\n\x1a\n':
        return struct.unpack('>II', b[16:24])
    if b[:2] == b'\xff\xd8':
        i = 2
        while i < len(b) - 9:
            if b[i] != 0xFF:
                i += 1
                continue
            m = b[i + 1]
            if m in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack('>HH', b[i + 5:i + 9])
                return w, h
            i += 2 + struct.unpack('>H', b[i + 2:i + 4])[0]
    return 0, 0


def stats(path):
    d = open(path, 'rb').read()
    jl = struct.unpack('<I', d[12:16])[0]
    j = json.loads(d[20:20 + jl])
    binoff = 20 + jl + 8
    acc, bv, meshes = j.get('accessors', []), j.get('bufferViews', []), j.get('meshes', [])

    def tris(pr):
        a = acc[pr['indices']] if 'indices' in pr else acc[pr['attributes']['POSITION']]
        return a['count'] // 3

    calls = t = 0
    for n in j.get('nodes', []):
        if 'mesh' in n:
            prs = meshes[n['mesh']]['primitives']
            calls += len(prs)
            t += sum(tris(p) for p in prs)
    sizes = []
    for im in j.get('images', []):
        if 'bufferView' in im:
            v = bv[im['bufferView']]
            o = binoff + v.get('byteOffset', 0)
            sizes.append(img_size(d[o:o + v['byteLength']]))
    mpix = sum(w * h for w, h in sizes) / 1e6
    return {'file_mb': len(d) / 1e6, 'draw_calls': calls, 'materials': len(j.get('materials', [])), 'tris': t,
            'images': len(sizes), 'tex_mpix': mpix, 'tex_vram_mb': mpix * 4 * 1.33,
            'tex_side': max([max(s) for s in sizes] or [0]), 'sizes': Counter('%dx%d' % s for s in sizes)}


def main(argv):
    check = '--budget' in argv
    files = [a for a in argv if a != '--budget']
    if not files:
        print(__doc__)
        return 2
    bad = False
    for f in files:
        s = stats(f)
        print('%s: %.1f МБ, draw calls %d (с тенями ~%d), материалов %d, треугольников %d, текстур %d '
              '(%.1f Мпикс, ~%.0f МБ видеопамяти, макс. сторона %d)' % (
                  f, s['file_mb'], s['draw_calls'], 2 * s['draw_calls'], s['materials'], s['tris'], s['images'],
                  s['tex_mpix'], s['tex_vram_mb'], s['tex_side']))
        if s['sizes']:
            print('   размеры текстур:', ', '.join('%s×%d' % (k, v) for k, v in s['sizes'].most_common()))
        if check:
            over = [k for k in BUDGET if s[k] > BUDGET[k]]
            if over:
                bad = True
                print('   СВЕРХ БЮДЖЕТА:', ', '.join('%s %s > %s' % (k, round(s[k], 1), BUDGET[k]) for k in over))
            else:
                print('   в бюджете', BUDGET)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
