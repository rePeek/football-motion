"""GLB sampling, reference-frame conversion and FK for ProtoMotions data preparation.
Use prepare_motion.py as the command-line entry point (Blender Python).
"""
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from mathutils import Matrix, Quaternion
from amp_pipeline import WEIGHT_MAP

C = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])  # glTF -> AMP
TYPES = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def rotation(q):
    return np.array(Quaternion((q[3], *q[:3])).to_matrix())


def quaternion(m):
    q = Matrix(m.tolist()).to_quaternion().normalized()
    return [q.x, q.y, q.z, q.w]


class GLB:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        if struct.unpack_from('<III', raw) != (0x46546c67, 2, len(raw)):
            raise ValueError('Invalid GLB')
        size, kind = struct.unpack_from('<II', raw, 12)
        assert kind == 0x4e4f534a
        self.doc = json.loads(raw[20:20 + size])
        offset = 20 + size
        size, kind = struct.unpack_from('<II', raw, offset)
        assert kind == 0x004e4942
        self.bin = bytearray(raw[offset + 8:offset + 8 + size])

    def array(self, index):
        a = self.doc['accessors'][index]
        if 'sparse' in a:
            raise ValueError('Sparse accessor unsupported')
        v = self.doc['bufferViews'][a['bufferView']]
        dtype = np.dtype(TYPES[a['componentType']])
        width = WIDTH[a['type']]
        result = np.ndarray((a['count'], width), dtype=dtype, buffer=self.bin,
                            offset=v.get('byteOffset', 0) + a.get('byteOffset', 0),
                            strides=(v.get('byteStride', width * dtype.itemsize), dtype.itemsize)).copy()
        if a.get('normalized'):
            result = result.astype(float) / np.iinfo(dtype).max
        return result

    def add(self, array, kind, component=5126):
        array = np.asarray(array, dtype=TYPES[component]).reshape(-1, WIDTH[kind])
        self.bin.extend(b'\0' * (-len(self.bin) % 4))
        view = {'buffer': 0, 'byteOffset': len(self.bin), 'byteLength': array.nbytes}
        self.bin.extend(array.tobytes())
        self.doc.setdefault('bufferViews', []).append(view)
        a = {'bufferView': len(self.doc['bufferViews']) - 1, 'componentType': component,
             'count': len(array), 'type': kind}
        if kind != 'MAT4':
            a.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        self.doc.setdefault('accessors', []).append(a)
        return len(self.doc['accessors']) - 1

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError('Refusing to overwrite ' + str(path))
        self.bin.extend(b'\0' * (-len(self.bin) % 4))
        self.doc['buffers'] = [{'byteLength': len(self.bin)}]
        encoded = json.dumps(self.doc, separators=(',', ':')).encode()
        encoded += b' ' * (-len(encoded) % 4)
        raw = struct.pack('<III', 0x46546c67, 2, 28 + len(encoded) + len(self.bin))
        raw += struct.pack('<II', len(encoded), 0x4e4f534a) + encoded
        raw += struct.pack('<II', len(self.bin), 0x004e4942) + self.bin
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def target(skeleton):
    names = [b['name'] for b in skeleton['bones']]
    parents = [names.index(b['parent']) if b['parent'] else -1 for b in skeleton['bones']]
    offsets = np.array([b['offset'] for b in skeleton['bones']])
    positions = offsets.copy()
    for i, parent in enumerate(parents):
        if parent >= 0:
            positions[i] += positions[parent]
    return names, parents, offsets, positions


def motion(path, sk):
    g = GLB(path)
    d = g.doc
    names, parents, offsets, positions = target(sk)
    nodes = d['nodes']
    source_names = {n.get('name'): i for i, n in enumerate(nodes)}
    skin = d['skins'][0]
    inverse = g.array(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
    inv_bind = dict(zip(skin['joints'], inverse))
    if len(d.get('animations', [])) != 1:
        raise ValueError('Expected exactly one animation')
    animation = d['animations'][0]
    channels = []
    end = 0.
    for ch in animation['channels']:
        sampler = animation['samplers'][ch['sampler']]
        mode = sampler.get('interpolation', 'LINEAR')
        if mode not in ('LINEAR', 'STEP') or ch['target']['path'] not in ('translation', 'rotation', 'scale'):
            raise ValueError('Unsupported animation interpolation/channel')
        times = g.array(sampler['input']).ravel()
        if len(times) < 1 or (np.diff(times) <= 0).any():
            raise ValueError('Invalid sample times')
        channels.append((ch['target'], times, g.array(sampler['output']), mode))
        end = max(end, float(times[-1]))
    times = np.linspace(0, end, round(end * 100) + 1)
    fps = (len(times) - 1) / end if end else 100.
    rotations, roots, raw_roots = [], [], []
    for time in times:
        trs = [{'translation': n.get('translation', [0, 0, 0]), 'rotation': n.get('rotation', [0, 0, 0, 1]),
                'scale': n.get('scale', [1, 1, 1])} for n in nodes]
        for channel, ts, values, mode in channels:
            a = max(0, np.searchsorted(ts, time, side='right') - 1)
            b = min(a + 1, len(ts) - 1)
            alpha = 0 if a == b or mode == 'STEP' else float(np.clip((time - ts[a]) / (ts[b] - ts[a]), 0, 1))
            if channel['path'] == 'rotation':
                qa = Quaternion((values[a, 3], *values[a, :3]))
                qb = Quaternion((values[b, 3], *values[b, :3]))
                q = qa.slerp(qb, alpha)
                value = [q.x, q.y, q.z, q.w]
            else:
                value = values[a] * (1 - alpha) + values[b] * alpha
            trs[channel['node']][channel['path']] = value
        world = {}
        def fk(i, parent):
            n = nodes[i]
            if 'matrix' in n:
                raise ValueError('Matrix nodes unsupported')
            t = trs[i]
            if not np.allclose(t['scale'], 1, atol=1e-4):
                raise ValueError('Non-unit scale requires affine retargeting')
            local = np.eye(4)
            local[:3, :3] = rotation(t['rotation'])
            local[:3, 3] = t['translation']
            world[i] = parent @ local
            for child in n.get('children', []):
                fk(child, world[i])
        children = {c for n in nodes for c in n.get('children', [])}
        for i in range(len(nodes)):
            if i not in children:
                fk(i, np.eye(4))
        global_rot = []
        reverse = {v: k for k, v in WEIGHT_MAP.items() if k != 'player'}
        for name in names:
            if name.endswith('hand'):
                global_rot.append(global_rot[parents[len(global_rot)]])
            else:
                i = source_names[reverse[name]]
                global_rot.append(C @ world[i][:3, :3] @ inv_bind[i][:3, :3] @ C.T)
        local_rot = [global_rot[i] if p < 0 else global_rot[p].T @ global_rot[i] for i, p in enumerate(parents)]
        roots.append(C @ world[source_names['body']][:3, 3])
        raw_roots.append(world[source_names['body']][:3, 3])
        rotations.append([quaternion(r) for r in local_rot])
    q = np.array(rotations)
    for i in range(1, len(q)):
        q[i][(q[i] * q[i - 1]).sum(axis=1) < 0] *= -1
    data = dict(local_rotation=q, root_translation=np.asarray(roots),
                source_pelvis_xyz_gltf=np.asarray(raw_roots), fps=fps, node_names=names,
                parent_indices=parents, local_translation=offsets)
    manifest = {
        'source': str(path), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        'source_animation_extras': animation.get('extras', {}), 'rig_version': sk['rig_version'],
        'frames': len(times), 'fps': fps, 'training_eligible': False,
        'status': 'unprojected_no_contact_correction', 'touch_metadata_valid': False,
        'root_motion': 'full scene FK including player @ body; no ground shift applied'
    }
    return data, manifest


