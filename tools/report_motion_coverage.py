#!/usr/bin/env python3
"""R1: filename-based capability coverage, NOT training acceptance or true dedup."""
import collections
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
LABELS={'movement':'Movement','ballcontrol':'Ball Control','pass':'Pass','highpass':'High Pass',
        'shot':'Shot','trap':'Trap','sliding':'Sliding','trip':'Trip / Recovery',
        'deflect':'Deflect','interfere':'Interfere','autogen':'Movement'}
EXCLUDED_PREFIXES={'celebration','special'}
CATEGORY_DIRS={'Movement':'movement','Ball Control':'ball_control','Pass':'pass',
               'High Pass':'high_pass','Shot':'shot','Trap':'trap','Sliding':'sliding',
               'Trip / Recovery':'trip_recovery','Deflect':'deflect','Interfere':'interfere'}


def source_name(source):
    name=re.sub(r'^\d+_','',Path(source).name)
    return name.split('_animations_',1)[-1]


def category(source):
    return LABELS.get(source_name(source).split('_',1)[0],'Unknown')


def family(source):
    # A filename pair is NOT proof of geometric equivalence or unique ability.
    name=source_name(source)
    name=re.sub(r'\.anim_(?:m|mi|mir|mirr|mirro|mirror)\.glb$','.anim.glb',name)
    return name.replace('__mirror.glb','.glb')


def counts(rows):
    result=dict(collections.Counter(r['status'] for r in rows))
    for status in ('kinematic_candidate','old_fidelity_conflict','unresolved'):result.setdefault(status,0)
    result.update(total=len(rows),mirror_hint=sum(r['mirror_hint'] for r in rows),
                  procedural_hint=sum(r['procedural_hint'] for r in rows),
                  kinematic_pass_rate=result['kinematic_candidate']/len(rows) if rows else 0.)
    families=collections.defaultdict(list)
    for row in rows:families[row['filename_family']].append(row)
    result['filename_families']=len(families)
    result['families_with_candidate']=sum(any(r['status']=='kinematic_candidate' for r in group) for group in families.values())
    result['families_without_candidate']=sum(all(r['status']!='kinematic_candidate' for r in group) for group in families.values())
    return result


def build(root=ROOT):
    root=Path(root)
    raw=sorted((root/'data/raw').glob('*.glb'))
    rows=[]
    for path in sorted((root/'data/interim').rglob('*.npz')):
        metadata=json.loads(path.with_suffix('.json').read_text())
        source=metadata['source'];state=metadata['review_status'];key=str(path.relative_to(root))
        name=metadata.get('category',category(source))
        if source_name(source).split('_',1)[0] in EXCLUDED_PREFIXES:continue
        if path.parent.name!=CATEGORY_DIRS[name]:raise ValueError('Category directory mismatch')
        rows.append({'source':source,'category':name,'status':state,
            'category_source':metadata.get('category_source','filename_hint_unverified'),
            'selected_npz':key if state=='kinematic_candidate' else None,
            'mirror_hint':'mirror' in Path(source).name,'procedural_hint':source_name(source).startswith('autogen_'),
            'current_npz':key,'current_motion':str(path.with_suffix('.motion').relative_to(root)),
            'filename_family':family(source),'training_eligible':False})
    rows.sort(key=lambda r:r['source'])
    cats=sorted({r['category'] for r in rows})
    tags={tag:counts([r for r in rows if tag in source_name(r['source']).lower().split('_')]) for tag in ('walk','sprint','turn','jump','header','idle','dribble')}
    return {'target':'ASE LLC','classification':'user_confirmed_autogen_and_filename_hints',
        'raw_inventory_total':len(raw),
        'excluded_sources':[str(p.relative_to(root)) for p in raw if source_name(p).split('_',1)[0] in EXCLUDED_PREFIXES],
        'notes':['Counts include mirrors and procedural variants.','Filename families are not geometric deduplication or unique capability counts.',
                 'Some raw filenames truncate mirror suffixes; mirror_hint=False does not prove non-mirrored.',
                 'Kinematic screening does not establish training acceptance.','Old-fidelity conflicts are not rejected as retargeting inputs.','Prior two-iteration Mimic smoke is not ASE training or tracking acceptance.'],
        'total':counts(rows),'by_category':{c:counts([r for r in rows if r['category']==c]) for c in cats},
        'overlapping_filename_tags':tags,'motions':rows}


def main():
    report=build()
    (ROOT/'docs/motion_coverage.json').write_text(json.dumps(report,indent=2)+'\n')
    total=report['total']
    lines=['# 当前动作数据','',
        f"原始GLB {report['raw_inventory_total']}条；当前{total['total']}条，按10类保存在data/interim。",
        f"运动学候选{total['kinematic_candidate']}条，旧保真冲突{total['old_fidelity_conflict']}条，未解决{total['unresolved']}条。尚无正式训练验收动作。",
        '','autogen全部属于Movement（用户确认）；其余类别来自文件名，尚未逐条核实。Celebration和Special已排除，原始GLB保留。','',
        '| 目录 | 总数 | 候选 | 旧保真冲突 | 未解决 |','|---|---:|---:|---:|---:|']
    for name,row in report['by_category'].items():
        lines.append(f"| {CATEGORY_DIRS[name]} | {row['total']} | {row['kinematic_candidate']} | {row['old_fidelity_conflict']} | {row['unresolved']} |")
    lines+=['','## 文件与约束','',
        '- 每条只有一套同名NPZ、motion及各自JSON，无实验后缀和备份。来源、哈希、处理状态及诊断证据在同名JSON；motion_coverage.json是可重新生成的当前索引。',
        '- 原生AMP：15刚体、36 DoF，XYZ hinge坐标及其导数，不是exp-map。训练前用pack_hinge_library.py打包官方.pt，省略会触发上游exp-map插值的lrs缓存。',
        '- 接地offset只作整片平移以保留腾空；supported仅适用于确认全程支撑的片段。',
        '- 原生限位保持不变。旧5°/1cm保真门槛仅作诊断，冲突不等于动作物理不可行；诊断证据保存在对应JSON。',
        '- 运动学检查不代表接触、无滑步或物理跟踪验收。两轮Mimic试跑也不代表ASE训练完成。',
        '','## 下一步','',
        '复核源到目标的坐标与静止姿态映射；分层检查全身接触与滑步，再分别进行Mimic跟踪评估和ASE小规模训练。优先补齐滑铲、高传等覆盖缺口，不追求旧保真门槛100%通过。',
        '','重新生成统计：`uv run --locked python tools/report_motion_coverage.py`。']
    (ROOT/'docs/motion_coverage.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'total':report['total'],'by_category':report['by_category']},indent=2))


if __name__=='__main__':main()
