import json
import pathlib
import struct

root = pathlib.Path('.')
files = list((root / 'processed').rglob('*.glb')) + [root / 'buildings/home/model.glb'] + list((root / 'buildings').rglob('*.glb'))
bad = []
for path in files:
    try:
        data = path.read_bytes()
        if len(data) < 20 or data[:4] != b'glTF':
            raise ValueError('bad header')
        version, total = struct.unpack_from('<II', data, 4)
        if version != 2 or total != len(data):
            raise ValueError(f'header version={version} total={total} actual={len(data)}')
        json_len, json_type = struct.unpack_from('<II', data, 12)
        if json_type != 0x4E4F534A:
            raise ValueError('first chunk is not JSON')
        json.loads(data[20:20 + json_len])
    except Exception as exc:
        bad.append((str(path), str(exc)))
print(f'checked={len(files)} bad={len(bad)}')
for item in bad:
    print(item)
if bad:
    raise SystemExit(1)
