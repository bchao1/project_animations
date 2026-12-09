import sys, time, numpy as np
sys.path.insert(0, '..'); sys.path.insert(0, '.')
from PIL import Image
import flake as F
g = F.Grid(1101, 4.3)
ims = []
for n, sh in [(64,0),(64,.5),(64,1),(66,1),(72,1),(82,1),(92,1),(102,1),(112,1),(122,1),(144,1),(164,1),(194,1),(256,1)]:
    t0=time.time(); st = F.stage(n, sh); Hw = F.wedge_height(st); h = g.height(Hw); t1=time.time()
    V,Fc,T = F.mesh_arrays(g, h); t2=time.time()
    print(n, sh, len(F.features(st)), 'wedge+gather %.2fs mesh %.2fs'%(t1-t0,t2-t1), V.shape, Fc.shape)
    gy, gx = np.gradient(h*40)
    nz = 1/np.sqrt(1+gx**2+gy**2)
    shade = np.clip((0.4*(-gx)+0.4*gy+nz)*nz,0,1)*(h>1e-4)
    im = (shade*255).astype(np.uint8)
    ims.append(Image.fromarray(im[::-1]).resize((300,300), Image.LANCZOS))
sheet = Image.new('L',(300*7,600))
for k,im in enumerate(ims): sheet.paste(im,((k%7)*300,(k//7)*300))
sheet.save('scratch/check2d.png')
Image.fromarray((np.clip(h/h.max(),0,1)*255).astype(np.uint8)[::-1]).save('scratch/check2d_full.png')
