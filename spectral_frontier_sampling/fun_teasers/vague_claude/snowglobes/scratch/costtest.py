import sys, time, os
sys.argv = ['x']; sys.path.insert(0, '.')
import bpy, scene as SC
SC.setup('preview', 'CPU')
sc = bpy.context.scene
sc.render.resolution_x, sc.render.resolution_y = 960, 540
sc.render.threads_mode = 'FIXED'; sc.render.threads = 64
S = SC.build()
def run(tag, t=9.3):
    SC.apply(S, t)
    sc.render.filepath = f'scratch/cost/{tag}.png'
    t0 = time.time(); bpy.ops.render.render(write_still=True); print('COST', tag, round(time.time() - t0, 2), flush=True)
os.makedirs('scratch/cost', exist_ok=True)
cy = sc.cycles
cy.samples = 128; run('warm')
run('base128')
cy.samples = 96; cy.adaptive_threshold = 0.03; run('s96')
cy.samples = 128; cy.adaptive_threshold = 0.02
for b in S['dust']: b['o'].hide_render = True
run('nodust_static')
