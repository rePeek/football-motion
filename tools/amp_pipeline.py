#!/usr/bin/env python3
"""Non-destructive AMP asset preparation. Python 3, standard library only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

RIG = 'football_player_protomotions_amp36_v1'
# Topology is a contract; transforms and dynamics must come from the supplied XML.
PARENTS = {'pelvis': None, 'torso': 'pelvis', 'head': 'torso',
           'right_upper_arm': 'torso', 'right_lower_arm': 'right_upper_arm',
           'right_hand': 'right_lower_arm', 'left_upper_arm': 'torso',
           'left_lower_arm': 'left_upper_arm', 'left_hand': 'left_lower_arm',
           'right_thigh': 'pelvis', 'right_shin': 'right_thigh', 'right_foot': 'right_shin',
           'left_thigh': 'pelvis', 'left_shin': 'left_thigh', 'left_foot': 'left_shin'}
WEIGHT_MAP = {'player': 'pelvis', 'body': 'pelvis', 'middle': 'torso', 'neck': 'head',
              'left_shoulder': 'left_upper_arm', 'right_shoulder': 'right_upper_arm',
              'left_elbow': 'left_lower_arm', 'right_elbow': 'right_lower_arm',
              'left_thigh': 'left_thigh', 'right_thigh': 'right_thigh',
              'left_knee': 'left_shin', 'right_knee': 'right_shin',
              'left_ankle': 'left_foot', 'right_ankle': 'right_foot'}


def sim_to_amp(v):
    return [-v[1], v[0], v[2]]


def amp_to_sim(v):
    return [v[1], -v[0], v[2]]


def gltf_to_amp(v):
    # glTF Y-up -> legacy SimCore Z-up -> AMP Z-up.
    return [v[2], v[0], v[1]]


def numbers(value, default):
    result = [float(x) for x in (value or default).split()]
    if not all(math.isfinite(x) for x in result):
        raise ValueError('Non-finite XML transform')
    return result


def skeleton_from_xml(path):
    expected_dofs = 36
    rig_version = RIG
    raw = Path(path).read_bytes()
    root = ET.fromstring(raw)
    if root.find('.//include') is not None:
        raise ValueError('MJCF include requires a compiled-model importer')
    defaults = {'main': {}}
    def collect_defaults(element, inherited):
        values = {k: dict(v) for k, v in inherited.items()}
        for child in element:
            if child.tag != 'default':
                values.setdefault(child.tag, {}).update(child.attrib)
        defaults[element.get('class', 'main')] = values
        for child in element.findall('default'):
            collect_defaults(child, values)
    for element in root.findall('default'):
        collect_defaults(element, {})
    body_classes = {}
    world = root.find('worldbody')
    if world is None:
        raise ValueError('Missing worldbody')
    bodies = {}
    def visit(element, parent):
        for body in element.findall('body'):
            name = body.get('name')
            if name in bodies:
                raise ValueError('Duplicate body: ' + str(name))
            bodies[name] = (body, parent)
            body_classes[name] = body.get('childclass', body_classes.get(parent, 'main'))
            visit(body, name)
    visit(world, None)
    if set(bodies) != set(PARENTS):
        raise ValueError('Expected exactly the 15 AMP bodies; got ' + str(sorted(bodies)))
    bones, dofs = [], 0
    dof_joint_names, dof_body_ids, dof_offsets = [], [], [0]
    for name, parent in PARENTS.items():
        body, actual_parent = bodies[name]
        if parent != actual_parent:
            raise ValueError('Unexpected parent for ' + name)
        # PoseLib SkeletonTree offsets do not encode rotated rest frames.
        if any(k in body.attrib for k in ('euler', 'axisangle', 'xyaxes', 'zaxis')):
            raise ValueError('Unsupported rest orientation on ' + name)
        quat = numbers(body.get('quat'), '1 0 0 0')
        if quat != [1, 0, 0, 0]:
            raise ValueError('Non-identity rest orientation on ' + name)
        pos = numbers(body.get('pos'), '0 0 0')
        if len(pos) != 3:
            raise ValueError('Invalid position on ' + name)
        joints = []
        start_dof = dofs
        for joint in body.findall('joint'):
            class_name = joint.get('class', body_classes[name])
            if class_name not in defaults:
                raise ValueError('Unknown default class: ' + class_name)
            attributes = dict(defaults[class_name].get('joint', {}))
            attributes.update(joint.attrib)
            kind = attributes.get('type', 'hinge')
            attributes['type'] = kind
            if kind not in ('free', 'ball', 'hinge'):
                raise ValueError('Unsupported joint type: ' + kind)
            if kind != 'free':
                dofs += 3 if kind == 'ball' else 1
                dof_joint_names.append(attributes.get('name'))
            joints.append(attributes)
        if dofs != start_dof:
            dof_body_ids.append(len(bones))
            dof_offsets.append(dofs)
        if body.find('freejoint') is not None:
            joints.insert(0, {**body.find('freejoint').attrib, 'type': 'free'})
        bones.append({'name': name, 'parent': parent,
                      'offset': [0, 0, 0] if parent is None else pos,
                      'joints': joints})
    if dofs != expected_dofs:
        raise ValueError(f'Expected {expected_dofs} articulated DOFs, got {dofs}')
    actuators = []
    actuator_root = root.find('actuator')
    if actuator_root is not None:
        for motor in actuator_root:
            if motor.tag != 'motor':
                raise ValueError('Only motor actuators are supported')
            class_name = motor.get('class', 'main')
            if class_name not in defaults:
                raise ValueError('Unknown actuator default class: ' + class_name)
            attributes = dict(defaults[class_name].get('motor', {}))
            attributes.update(motor.attrib)
            actuators.append(attributes)
        driven = [a.get('joint') for a in actuators]
        if len(driven) != expected_dofs or len(set(driven)) != expected_dofs or set(driven) != set(dof_joint_names):
            raise ValueError(f'Expected exactly one motor for each of {expected_dofs} hinge joints')
    return {'rig_version': rig_version, 'units': 'metres', 'up_axis': 'Z', 'forward_axis': 'X',
            'body_count': 15, 'actuated_dof_count': expected_dofs,
            'source': {'file': Path(path).name, 'sha256': hashlib.sha256(raw).hexdigest()},
            'initial_placement': numbers(bodies['pelvis'][0].get('pos'), '0 0 0'),
            'joint_angle_unit': root.find('compiler').get('angle', 'degree') if root.find('compiler') is not None else 'degree',
            'dof_body_ids': dof_body_ids, 'dof_offsets': dof_offsets,
            'joint_order': dof_joint_names,
            'actuators': actuators,
            'actuator_to_joint_index': [dof_joint_names.index(a['joint']) for a in actuators],
            'bones': bones}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def generate(xml, output):
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be empty (protect existing assets)')
    data = skeleton_from_xml(xml)
    save_json(out / 'skeleton.json', data)
    names = list(PARENTS)
    rows = []
    for b in data['bones']:
        parent = -1 if b['parent'] is None else names.index(b['parent'])
        rows.append('    {"%s", %d, {%s}},' % (b['name'], parent, ', '.join(map(str, b['offset']))))
    (out / 'skeleton.hpp').write_text(
        '// Generated from XML; do not edit.\n#pragma once\n#include <array>\n'
        'namespace football_amp {\nstruct Bone { const char* name; int parent; std::array<double, 3> offset; };\n'
        'inline constexpr std::array<Bone, 15> bones = {{\n' + '\n'.join(rows) + '\n}};\n'
        'inline constexpr std::array<double, 3> initial_placement = {' +
        ', '.join(map(str, data['initial_placement'])) + '};\n}\n')


def read_glb(path):
    raw = Path(path).read_bytes()
    if len(raw) < 20 or struct.unpack_from('<III', raw) != (0x46546c67, 2, len(raw)):
        raise ValueError('Invalid GLB: ' + str(path))
    length, kind = struct.unpack_from('<II', raw, 12)
    if kind != 0x4e4f534a:
        raise ValueError('Missing GLB JSON')
    return json.loads(raw[20:20 + length])


def inventory(root, output):
    """Track sources, never infer authored/procedural classification from filenames."""
    root = Path(root).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Refusing to overwrite an existing inventory')
    records = []
    for path in sorted(root.rglob('*.glb')):
        doc = read_glb(path)
        nodes = doc.get('nodes', [])
        records.append({'file': str(path.relative_to(root)),
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'nodes': [n.get('name') for n in nodes],
                        'skins': len(doc.get('skins', [])),
                        'animations': [{'name': a.get('name'), 'channels': len(a.get('channels', [])),
                                        'extras': a.get('extras', {})} for a in doc.get('animations', [])],
                        'extras': doc.get('extras', {}),
                        'classification': 'unreviewed', 'training_eligible': False})
    save_json(output, {'schema': 'amp_migration_inventory_v1', 'target_rig': RIG,
                       'source_root': str(root), 'assets': records,
                       'weight_mapping': WEIGHT_MAP,
                       'root_motion_rule': 'T_pelvis = T_player @ T_body; preserve XYZ',
                       'status': 'inventory_only_not_retargeted'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    gen = sub.add_parser('generate')
    gen.add_argument('--xml', required=True)
    gen.add_argument('--output', required=True)
    inv = sub.add_parser('inventory')
    inv.add_argument('--root', default='.')
    inv.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'generate':
        generate(args.xml, args.output)
    else:
        inventory(args.root, args.output)


if __name__ == '__main__':
    main()
