# -*- coding: utf-8 -*-
"""Минимальный писатель GLB (glTF 2.0 binary) на numpy.

Mesher копит неиндексированные треугольники по материалам. Атрибуты вершины:
POSITION, NORMAL, TEXCOORD_0, COLOR_0 (RGB float) и пользовательский _BID
(индекс объекта в sidecar-JSON; GLTFLoader кладёт его в geometry.attributes._bid).
Координаты на входе — (x восток, y север, z вверх); в glTF пишется (x, z, -y).
"""
import json
import struct
import numpy as np


class Mesher:
    def __init__(self):
        self.b = {}   # material -> dict of lists

    def _bucket(self, mat):
        if mat not in self.b:
            self.b[mat] = {'p': [], 'n': [], 'uv': [], 'c': [], 'id': []}
        return self.b[mat]

    def tri(self, mat, pts, uvs, color, bid, normal=None):
        """pts: 3 точки (x, y, z). normal — подсказка направления: обход разворачивается так, чтобы
        лицевая сторона смотрела в её сторону; сама нормаль берётся из геометрии."""
        a, b, c = (np.asarray(p, dtype=np.float64) for p in pts)
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            return
        n = n / ln
        if normal is not None and np.dot(n, normal) < 0:
            b, c = c, b
            uvs = (uvs[0], uvs[2], uvs[1])
            n = -n
        bk = self._bucket(mat)
        for p, uv in ((a, uvs[0]), (b, uvs[1]), (c, uvs[2])):
            bk['p'].append((p[0], p[2], -p[1]))
            bk['n'].append((n[0], n[2], -n[1]))
            bk['uv'].append(uv)
            bk['c'].append(color)
            bk['id'].append(bid)

    def quad(self, mat, p0, p1, p2, p3, uv0, uv1, uv2, uv3, color, bid, normal=None):
        self.tri(mat, (p0, p1, p2), (uv0, uv1, uv2), color, bid, normal)
        self.tri(mat, (p0, p2, p3), (uv0, uv2, uv3), color, bid, normal)

    def add_arrays(self, mat, pos, nrm, uv, col, bid):
        """Готовые массивы (уже в осях glTF)."""
        bk = self._bucket(mat)
        bk.setdefault('arr', []).append((pos, nrm, uv, col, bid))

    def empty(self):
        return not any(v['p'] or v.get('arr') for v in self.b.values())

    def primitives(self):
        out = []
        for mat, bk in self.b.items():
            parts = []
            if bk['p']:
                parts.append((np.array(bk['p'], np.float32), np.array(bk['n'], np.float32),
                              np.array(bk['uv'], np.float32), np.array(bk['c'], np.float32),
                              np.array(bk['id'], np.float32)))
            parts += bk.get('arr', [])
            if not parts:
                continue
            cat = [np.concatenate([p[i] for p in parts]).astype(np.float32) for i in range(5)]
            out.append((mat, cat))
        return out


def write_glb(fn, meshes, mat_colors=None, indexed=None):
    """meshes: list of (name, Mesher). indexed: list of (name, mat, pos, nrm, uv, idx) — индексированные сетки."""
    mat_colors = mat_colors or {}
    bin_ = bytearray()
    views, accs = [], []

    def add_view(arr, target=None):
        while len(bin_) % 4:
            bin_.append(0)
        off = len(bin_)
        bin_.extend(arr.tobytes())
        v = {'buffer': 0, 'byteOffset': off, 'byteLength': arr.nbytes}
        if target:
            v['target'] = target
        views.append(v)
        return len(views) - 1

    def add_acc(arr, typ, comp=5126, minmax=False, target=34962):
        v = add_view(np.ascontiguousarray(arr), target)
        a = {'bufferView': v, 'componentType': comp, 'count': int(arr.shape[0]), 'type': typ}
        if minmax:
            a['min'] = [float(x) for x in arr.min(axis=0)]
            a['max'] = [float(x) for x in arr.max(axis=0)]
        accs.append(a)
        return len(accs) - 1

    materials, mat_index = [], {}

    def mat_id(name):
        if name not in mat_index:
            c = mat_colors.get(name, (0.8, 0.8, 0.8))
            materials.append({'name': name, 'pbrMetallicRoughness': {
                'baseColorFactor': [c[0], c[1], c[2], 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.9}})
            mat_index[name] = len(materials) - 1
        return mat_index[name]

    gl_meshes, nodes = [], []
    for name, m in meshes:
        prims = []
        for mat, (p, n, uv, c, bid) in m.primitives():
            prims.append({'attributes': {
                'POSITION': add_acc(p, 'VEC3', minmax=True), 'NORMAL': add_acc(n, 'VEC3'),
                'TEXCOORD_0': add_acc(uv, 'VEC2'), 'COLOR_0': add_acc(c, 'VEC3'),
                '_BID': add_acc(bid.reshape(-1), 'SCALAR')}, 'material': mat_id(mat)})
        if prims:
            gl_meshes.append({'name': name, 'primitives': prims})
            nodes.append({'name': name, 'mesh': len(gl_meshes) - 1})
    for name, mat, p, n, uv, idx in (indexed or []):
        prim = {'attributes': {'POSITION': add_acc(p.astype(np.float32), 'VEC3', minmax=True),
                               'NORMAL': add_acc(n.astype(np.float32), 'VEC3'),
                               'TEXCOORD_0': add_acc(uv.astype(np.float32), 'VEC2')},
                'indices': add_acc(idx.astype(np.uint32).reshape(-1), 'SCALAR', comp=5125, target=34963),
                'material': mat_id(mat)}
        gl_meshes.append({'name': name, 'primitives': [prim]})
        nodes.append({'name': name, 'mesh': len(gl_meshes) - 1})

    while len(bin_) % 4:
        bin_.append(0)
    gltf = {'asset': {'version': '2.0', 'generator': 'CityMap tools/glb.py'},
            'scene': 0, 'scenes': [{'nodes': list(range(len(nodes)))}], 'nodes': nodes,
            'meshes': gl_meshes, 'materials': materials, 'accessors': accs, 'bufferViews': views,
            'buffers': [{'byteLength': len(bin_)}]}
    js = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    while len(js) % 4:
        js += b' '
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(fn, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, total))
        f.write(struct.pack('<II', len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack('<II', len(bin_), 0x004E4942))
        f.write(bin_)
