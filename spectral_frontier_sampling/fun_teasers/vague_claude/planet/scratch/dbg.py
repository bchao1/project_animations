import sys; sys.argv=['x']
sys.path.insert(0,'.')
import scene as SC, bpy
from bpy_extras.object_utils import world_to_camera_view
SC.setup('preview','CPU'); S=SC.build()
for t in (12.5,13.25,13.5):
    SC.apply(S,t); bpy.context.view_layer.update()
    sc=bpy.context.scene
    for n in ('star','star_core','bg','moon'):
        o=bpy.data.objects[n]
        print(t,n,[round(v,2) for v in o.matrix_world.translation], [round(v,3) for v in world_to_camera_view(sc,S['cam'],o.matrix_world.translation)], o.hide_render, tuple(round(c,2) for c in o.color), [round(v,1) for v in o.scale])
