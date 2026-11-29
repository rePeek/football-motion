#!/usr/bin/env python3
"""Blender GUI playlist for original problematic GLBs (never modifies sources).
blender --factory-startup --python tools/review_raw_glb.py -- --subset remaining
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def playlist(root=ROOT, subset='remaining'):
    root=Path(root)
    rows=json.loads((root/'docs/motion_coverage.json').read_text())['motions']
    if subset=='remaining':rows=[r for r in rows if r['status']!='kinematic_candidate']
    elif subset=='conflicts':rows=[r for r in rows if r['status']=='old_fidelity_conflict']
    else:raise ValueError('Unknown subset')
    files=[(root/r['source']).resolve() for r in rows]
    if not all(p.is_file() for p in files):raise ValueError('Missing original source GLB')
    return sorted(files)


def main():
    import bpy
    from mathutils import Vector
    if hasattr(bpy.context.preferences,'use_preferences_save'):
        bpy.context.preferences.use_preferences_save=False
    bpy.context.preferences.view.show_splash=False
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subset',choices=['remaining','conflicts'],default='remaining')
    parser.add_argument('--smoke-test',action='store_true')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    paths=playlist(subset=args.subset)
    loaded=[];last_tick=time.monotonic();keymaps=[];line_records=[]

    def view_context():
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type=='VIEW_3D':return window,area
        return None,None

    def playing():
        return any(w.screen.is_animation_playing for w in bpy.context.window_manager.windows)

    def play_toggle():
        if bpy.app.background:return
        window,area=view_context()
        if window:
            with bpy.context.temp_override(window=window,area=area):bpy.ops.screen.animation_play()

    def purge_unused():
        for collection in (bpy.data.meshes,bpy.data.armatures,bpy.data.actions,bpy.data.materials,bpy.data.textures,bpy.data.images):
            for block in list(collection):
                if block.users==0:collection.remove(block)

    def update_lines(scene,depsgraph=None):
        for rig,line,names in line_records:
            evaluated=rig.evaluated_get(depsgraph) if depsgraph else rig
            points=[evaluated.matrix_world@evaluated.pose.bones[name].head for name in names]
            line.data.vertices.foreach_set('co',[v for p in points for v in p])
            line.data.update()

    bpy.app.handlers.frame_change_post.append(update_lines)

    def load(index):
        nonlocal loaded,last_tick
        scene=bpy.context.scene
        resume=playing()
        if resume:play_toggle()
        before=set(bpy.data.objects);actions=set(bpy.data.actions)
        try:
            bpy.ops.import_scene.gltf(filepath=str(paths[index]))
        except Exception as exc:
            for obj in set(bpy.data.objects)-before:bpy.data.objects.remove(obj,do_unlink=True)
            scene.raw_review_status=f'Import failed: {exc}'
            if resume:play_toggle()
            return
        new_objects=list(set(bpy.data.objects)-before)
        new_actions=list(set(bpy.data.actions)-actions)
        line_records.clear()
        for obj in loaded:
            if obj.name in bpy.data.objects:bpy.data.objects.remove(obj,do_unlink=True)
        loaded=new_objects;purge_unused()
        # These source GLBs contain a 3-vertex rig-binding placeholder, not a
        # player skin. Keep the original armature visible instead of hiding extras.
        for obj in loaded:
            if obj.type=='ARMATURE':
                obj.show_in_front=True;obj.data.display_type='STICK'
                names=[b.name for b in obj.pose.bones];ids={name:i for i,name in enumerate(names)}
                edges=[(ids[b.parent.name],ids[b.name]) for b in obj.pose.bones if b.parent]
                mesh=bpy.data.meshes.new('ReviewParentChildLines')
                mesh.from_pydata([(0,0,0)]*len(names),edges,[])
                line=bpy.data.objects.new('ReviewParentChildLines',mesh)
                scene.collection.objects.link(line);line.show_in_front=True
                line_records.append((obj,line,names))
                # Also remove this display-only geometry when switching clips.
                loaded.append(line)
        ranges=[a.frame_range for a in new_actions]
        scene.frame_start=math.floor(min(r[0] for r in ranges)) if ranges else 1
        scene.frame_end=max(scene.frame_start+1,math.ceil(max(r[1] for r in ranges))) if ranges else 100
        scene.frame_set(scene.frame_start)
        bpy.context.view_layer.update();update_lines(scene)
        scene.raw_review_status=f'{index+1}/{len(paths)} | {paths[index].name}'
        scene.render.fps=100
        scene.sync_mode='FRAME_DROP'
        window,area=view_context()
        if window and not bpy.app.background:
            region=next(r for r in area.regions if r.type=='WINDOW')
            with bpy.context.temp_override(window=window,area=area,region=region):
                bpy.ops.view3d.view_all(center=False)
            area.spaces.active.region_3d.view_rotation=Vector((3,-4,2)).to_track_quat('Z','Y')
            area.spaces.active.show_region_ui=True
            area.spaces.active.overlay.show_extras=True
        last_tick=time.monotonic()
        print('RAW_REVIEW',scene.raw_review_status,flush=True)
        if resume:play_toggle()

    def changed(scene,context):load(scene.raw_review_index)

    class RawReviewItem(bpy.types.PropertyGroup):
        source: bpy.props.StringProperty()

    class RAW_UL_playlist(bpy.types.UIList):
        def draw_item(self,context,layout,data,item,icon,active_data,active_propname,index):
            layout.label(text=item.name,icon='ARMATURE_DATA')

    class RAW_OT_step(bpy.types.Operator):
        bl_idname='raw_review.step'
        bl_label='Switch original GLB'
        delta: bpy.props.IntProperty(default=1)
        def execute(self,context):
            s=context.scene;s.raw_review_index=max(0,min(len(paths)-1,s.raw_review_index+self.delta))
            return {'FINISHED'}

    class RAW_OT_auto(bpy.types.Operator):
        bl_idname='raw_review.auto'
        bl_label='Start auto review'
        def execute(self,context):
            nonlocal last_tick
            context.scene.raw_review_auto=True;last_tick=time.monotonic()
            if not playing():play_toggle()
            return {'FINISHED'}

    class RAW_PT_review(bpy.types.Panel):
        bl_label='Original GLB Review'
        bl_idname='RAW_PT_review'
        bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='Football'
        def draw(self,context):
            s=context.scene;layout=self.layout
            layout.label(text=f'{args.subset}: {len(paths)} original GLBs')
            layout.template_list('RAW_UL_playlist','',s,'raw_review_items',s,'raw_review_index',rows=12)
            row=layout.row(align=True)
            row.operator('raw_review.step',text='Previous').delta=-1
            row.operator('raw_review.step',text='Next').delta=1
            row=layout.row(align=True)
            row.operator('screen.animation_play',text='Play / Pause')
            row.operator('raw_review.auto',text='Auto review')
            layout.prop(s,'raw_review_auto',text='Auto advance')
            layout.prop(s,'raw_review_seconds',text='Seconds / clip')
            layout.label(text=f'Clip {s.raw_review_index+1} / {len(paths)}')
            layout.label(text=paths[s.raw_review_index].name)
            layout.label(text='PageUp / PageDown: switch')
            layout.label(text='Space: play / pause')
            if s.raw_review_status.startswith('Import failed'):layout.label(text=s.raw_review_status,icon='ERROR')

    for cls in (RawReviewItem,RAW_UL_playlist,RAW_OT_step,RAW_OT_auto,RAW_PT_review):bpy.utils.register_class(cls)
    bpy.types.Scene.raw_review_items=bpy.props.CollectionProperty(type=RawReviewItem)
    bpy.types.Scene.raw_review_index=bpy.props.IntProperty(default=0,min=0,max=len(paths)-1,update=changed)
    bpy.types.Scene.raw_review_auto=bpy.props.BoolProperty(default=False)
    bpy.types.Scene.raw_review_seconds=bpy.props.FloatProperty(default=5,min=1,max=120)
    bpy.types.Scene.raw_review_status=bpy.props.StringProperty()
    scene=bpy.context.scene
    # Start this tool in a NEW --factory-startup process, never in an unsaved project.
    for obj in list(bpy.data.objects):bpy.data.objects.remove(obj,do_unlink=True)
    for path in paths:
        item=scene.raw_review_items.add();item.name=path.name;item.source=str(path)
    # glTF animation keyframe times are converted using the scene FPS on import.
    scene.render.fps=100;scene.render.fps_base=1
    load(0)
    if args.smoke_test:
        assert any(obj.type=='MESH' for obj in loaded),'No original mesh loaded'
        scene.raw_review_index=1
        assert any(obj.type=='ARMATURE' for obj in loaded),'No original rig loaded'
        assert len(scene.raw_review_items)==len(paths)
        assert scene.frame_end>scene.frame_start
        assert not scene.raw_review_status.startswith('Import failed')
        print('RAW_REVIEW_SMOKE_OK',len(paths),flush=True)
        return
    if bpy.app.background:return
    config=bpy.context.window_manager.keyconfigs.addon
    if config:
        km=config.keymaps.new(name='3D View',space_type='VIEW_3D')
        for key,delta in [('PAGE_UP',-1),('PAGE_DOWN',1)]:
            item=km.keymap_items.new('raw_review.step',key,'PRESS');item.properties.delta=delta
            keymaps.append((km,item))

    def timer():
        nonlocal last_tick
        now=time.monotonic();s=bpy.context.scene
        if not s.raw_review_auto or not playing():last_tick=now
        elif now-last_tick>=s.raw_review_seconds:
            if s.raw_review_index+1<len(paths):s.raw_review_index+=1
            else:
                s.raw_review_auto=False
                if playing():play_toggle()
        return .25
    bpy.app.timers.register(timer,first_interval=.25)


if __name__=='__main__':main()
