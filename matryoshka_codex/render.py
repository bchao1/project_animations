"""Render Night Garden with a CPU-only OpenGL context and encode it with FFmpeg."""

import argparse
import ctypes as ct
from math import cos, pi, sin, sqrt, tan
from pathlib import Path
import subprocess
import sys

import moderngl as gl
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

from art import paint
from score import END, GARDEN, GROWTH, build as build_score

SIDES = (64, 66, 68, 72, 74, 86, 90, 112, 126, 160, 214, 256)
HEIGHTS = np.sqrt(np.array(SIDES) / SIDES[-1]) * 2.35
FPS = 60


def smooth(x):
    x = min(1, max(0, x))
    return x*x*(3-2*x)


def blend(a, b, t):
    return a + (b-a)*t


def ramp(t, start, end):
    return smooth((t-start)/(end-start))


def software_device():
    ptr, integer = ct.c_void_p, ct.c_int
    egl = ct.CDLL('libEGL.so.1')
    egl.eglGetProcAddress.argtypes = [ct.c_char_p]
    egl.eglGetProcAddress.restype = ptr
    address = egl.eglGetProcAddress
    query = ct.CFUNCTYPE(ct.c_uint, integer, ct.POINTER(ptr), ct.POINTER(integer))(address(b'eglQueryDevicesEXT'))
    describe = ct.CFUNCTYPE(ct.c_char_p, ptr, integer)(address(b'eglQueryDeviceStringEXT'))
    devices, count = (ptr*32)(), integer()
    if not query(len(devices), devices, ct.byref(count)):
        raise RuntimeError('No Mesa EGL devices found')
    for i in range(count.value):
        if b'EGL_MESA_device_software' in (describe(devices[i], 0x3055) or b''):
            return i
    raise RuntimeError('No software EGL device found')


def camera_matrix(eye, target, aspect):
    forward = target-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 1, 0))
    right /= np.linalg.norm(right)
    view = np.eye(4)
    view[:3, :3] = np.stack((right, np.cross(right, forward), -forward))
    view[:3, 3] = -view[:3, :3] @ eye
    focal = 1/tan(34*pi/360)
    near, far = .08, 80
    projection = np.array([[focal/aspect,0,0,0], [0,focal,0,0],
                           [0,0,(far+near)/(near-far),2*far*near/(near-far)], [0,0,-1,0]])
    return (projection @ view).T.astype('f4').tobytes()


def lathe(start, end, inward_cap):
    profile = PchipInterpolator(
        [0,.017,.052,.116,.21,.32,.44,.50,.56,.635,.69,.775,.85,.92,.97,1.0],
        [.207,.230,.249,.26,.274,.270,.250,.224,.191,.151,.167,.168,.154,.119,.077,.001])
    height = np.linspace(start,end,70)
    theta = np.linspace(-pi,pi,144)
    vertices, indices = [], []
    for y in height:
        r, slope = float(profile(y)), float(profile.derivative()(y))
        n = sqrt(1+slope*slope)
        for a in theta:
            vertices.append((r*sin(a),y,r*cos(a),sin(a)/n,-slope/n,cos(a)/n,.5+a/(2*pi),y))
    stride=len(theta)
    for j in range(len(height)-1):
        for i in range(stride-1):
            a=j*stride+i
            indices.extend((a,a+stride,a+1,a+1,a+stride,a+stride+1))
    if inward_cap:
        y = start if start else end
        sign = -1 if start else 1
        radius = float(profile(y))
        base=len(vertices)
        # The broad dark interior and pale end-grain lip become visible when the lid lifts.
        for a in theta:
            vertices.extend(((radius*sin(a),y,radius*cos(a),0,sign,0,.5+a/(2*pi),-1),
                             (radius*.84*sin(a),y+sign*.004,radius*.84*cos(a),0,sign,0,.5+a/(2*pi),-2)))
        center=len(vertices)
        vertices.append((0,y+sign*.026,0,0,sign,0,0,-2))
        for i in range(stride-1):
            a=base+i*2
            indices.extend((a,a+1,a+2,a+1,a+3,a+2,a+1,center,a+3))
    return np.asarray(vertices,'f4'), np.asarray(indices,'u4')


def backdrop():
    y,x=np.mgrid[-1:1:540j,-1.78:1.78:960j].astype('f4')
    haze=np.exp(-((x+.37)/1.23)**2-((y-.18)/.78)**2)
    rim=np.exp(-((x-1.1)/1.19)**2-((y+.25)/1.28)**2)
    rgb=np.array([6,12,19])+haze[...,None]*[22,24,32]+rim[...,None]*[7,20,16]
    rng=np.random.default_rng(128)
    for i in range(50):
        a,b=rng.uniform(-1.8,1.8),rng.uniform(-.9,1.05)
        if abs(a)<.40 and -.65<b<.55:
            continue
        radius=rng.uniform(.013,.081)
        r=np.sqrt((x-a)**2+(y-b)**2)/radius
        soft=np.exp(-r**3*1.3)*rng.uniform(.07,.23)
        rgb+=soft[...,None]*([196,138,84] if i%3 else [89,159,172])
    rgb+=rng.normal(0,.48,size=x.shape)[...,None]
    return np.ascontiguousarray(rgb.clip(0,255).astype('u1'))


SCREEN_VS = '''#version 330
out vec2 uv;
void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); uv=p; gl_Position=vec4(p*2.0-1.0,0,1); }
'''
SCREEN_FS = '''#version 330
uniform sampler2D wall;
uniform float time;
uniform float fade;
in vec2 uv; out vec4 color;
void main(){vec2 p=uv+vec2(.016*sin(time*.26),.008*cos(time*.25)); color=vec4(texture(wall,p).rgb*fade,1);}
'''
DOLL_VS = '''#version 330
uniform mat4 vp;
uniform vec4 place;
uniform float angle;
in vec3 point; in vec3 normal; in vec2 texcoord;
out vec3 pos; out vec3 nrm; out vec2 uv;
vec3 turn(vec3 v){float s=sin(angle),c=cos(angle);return vec3(c*v.x+s*v.z,v.y,-s*v.x+c*v.z);}
void main(){pos=turn(point)*place.w+place.xyz; nrm=turn(normal); uv=texcoord; gl_Position=vp*vec4(pos,1);}
'''
DOLL_FS = '''#version 330
uniform sampler2D paint0;
uniform sampler2D paint1;
uniform vec3 eye;
uniform float mix_paint, detail, spark, fade;
in vec3 pos; in vec3 nrm; in vec2 uv; out vec4 color;
void main(){
  vec3 n=normalize(nrm); vec3 v=normalize(eye-pos);
  vec3 art=mix(texture(paint0,uv).rgb,texture(paint1,uv).rgb,mix_paint);
  vec3 wood=vec3(.46,.251,.162)+.035*sin(vec3(1,.76,.7)*(uv.x*186+5*sin(uv.y*29)+3*sin(uv.x*115)));
  art=mix(wood,art,detail);
  if(uv.y<0.) art=mix(vec3(.25,.132,.085),vec3(.66,.415,.222),smoothstep(-2.0,-1.0,uv.y));
  vec3 albedo=pow(max(art,vec3(.01)),vec3(2.0));
  vec3 key=normalize(vec3(-.48,.80,.74)), back=normalize(vec3(.74,.44,-.83));
  vec3 lit=albedo*(vec3(.25,.31,.42)+vec3(1.02,.79,.62)*max(dot(n,key),0.)+vec3(.28,.53,.64)*max(dot(n,back),0.));
  float spec=pow(max(dot(normalize(key+v),n),0.),48.0);
  float rim=pow(1.-max(dot(n,v),0.),2.8);
  lit+=vec3(.29,.187,.102)*spec+vec3(.069,.110,.13)*rim*max(dot(n,back)+.20,0.);
  float trim=exp(-abs(uv.y-.50)*110.)+exp(-abs(uv.y-.10)*86.);
  lit+=vec3(.67,.31,.091)*spark*trim*.58;
  color=vec4(pow(clamp(lit,0.,1.),vec3(.5))*fade,1);
}
'''
FLOOR_VS = '''#version 330
uniform mat4 vp; in vec2 point; out vec2 world;
void main(){world=point*45.; gl_Position=vp*vec4(world.x,-.016,world.y,1);}
'''
FLOOR_FS = '''#version 330
uniform sampler2D wall;
uniform vec2 size;
uniform float time, fade;
in vec2 world; out vec4 color;
void main(){
   float pool=exp(-.017*world.x*world.x-.17*(world.y+.18)*(world.y+.18));
   float grain=sin(world.y*53.+sin(world.x*1.4)*2.)*sin(world.y*17.7+world.x*.82);
   float side=exp(-.069*(world.x+2.)*(world.x+2.)-.27*world.y*world.y);
   vec3 c=vec3(.026,.049,.067)+pool*vec3(.096,.057,.028)+side*vec3(.049,.033,.020)+grain*pool*.010;
   vec2 p=gl_FragCoord.xy/size+vec2(.016*sin(time*.26),.008*cos(time*.25));
   float ground=exp(-.011*pow(max(0.,-world.y-1.0),2.));
   color=vec4(mix(texture(wall,p).rgb,c,ground)*fade,1);
}
'''
SHADOW_VS = '''#version 330
uniform mat4 vp; uniform vec3 footprint;
in vec2 point; out vec2 uv;
void main(){uv=point;vec2 p=footprint.xy+point*vec2(footprint.z,footprint.z*.54);gl_Position=vp*vec4(p.x,-.012,p.y,1);}
'''
SHADOW_FS = '''#version 330
uniform float fade;
in vec2 uv; out vec4 color;
void main(){float d=dot(uv,uv); color=vec4(vec3(.015,.012,.016)*fade,.65*exp(-d*3.4)*(1.-smoothstep(.50,1.,d)));}
'''


def scene(t):
    steps=sum(t >= beat for beat in GROWTH)
    inside = ramp(t,11.80,12.63)*(1-ramp(t,13.38,14.30))
    opening = ramp(t,11.40,12.55)*(1-ramp(t,13.65,14.42))
    stage = min(11,steps)
    paint_mix = 0
    height = HEIGHTS[stage]
    if stage:
        beat = GROWTH[stage-1]
        paint_mix = ramp(t,beat,beat+.33)
        height = blend(HEIGHTS[stage-1],height,ramp(t,beat,beat+.23))
    camera_size = HEIGHTS[0]
    for i, beat in enumerate(GROWTH):
        camera_size += (HEIGHTS[i+1]-HEIGHTS[i])*ramp(t,beat+.14,beat+.64)
    spark = max((1-ramp(t,b,b+.23) if t>=b else 0) for b in GROWTH)
    detail = blend(.40,1.0,ramp(t,.25,4.6))
    yaw = -.28 + .29*ramp(t,0,4.75) + .23*ramp(t,10.45,11.55) - .23*ramp(t,13.65,14.5)

    spacing=np.array([.56*(a+b)/2+.090 for a,b in zip(HEIGHTS,HEIGHTS[1:])])
    x=np.concatenate(([0],np.cumsum(spacing)))
    x -= (x[-1]+.28*HEIGHTS[-1]-.28*HEIGHTS[0])*.5
    reveal=ramp(t,14.35,17.50)
    center_x = x[-1]*reveal
    stage_z = -.34*reveal
    dolls=[]
    if t>14.35:
        for i, at in enumerate(GARDEN):
            u=ramp(t,at-.20,at+.50)
            if u<=0:
                continue
            a=(at+.27-t)/.46
            hop = (sin(pi*min(1,max(0,1-a)))**2)*.13 if 0<a<1 else 0
            z=blend(-1.10,.14+.38*cos(pi*i/12),u)
            shimmer=.26*ramp(t,17.35+.07*i,17.55+.07*i)*(1-ramp(t,17.58+.07*i,17.98+.07*i))
            dolls.append((float(x[i]),hop,z,float(HEIGHTS[i]*blend(.58,1,u)),.17*(1-i/10),i,i,0,1,shimmer,0))
    dolls.append((float(center_x),0,stage_z,float(height),yaw,max(0,stage-1),stage,paint_mix,detail,spark,.59*height*opening))
    # The inner figure stays below the lifted lid and slides back into the lower shell.
    if inside>.04:
        dolls.append((float(center_x),height*blend(-.18,.43,inside),stage_z+.075*inside,
                      float(.56*height),-.12,7,7,0,1,.25*inside,0))

    dist=blend(camera_size*2.44,camera_size*2.06,ramp(t,0,4.6))
    target_y=camera_size*.55
    dist += .65*ramp(t,10.7,12.25)+1.82*opening
    target_y += .59*opening
    # Pull back to the complete row and give its smaller left end more depth.
    dist = blend(dist,12.2,reveal)
    target_y = blend(target_y,1.05,reveal)
    target_x = (1-reveal)*center_x
    orbit = blend(.11-.14*ramp(t,0,4.6),-.023,reveal)
    eye=np.array([target_x+dist*sin(orbit),target_y+dist*blend(.095,.18,reveal),dist*cos(orbit)])
    target=np.array([target_x,target_y,0.])
    fade= .5+.5*cos(pi*min(1,max(0,(t-19.25)/1.25)))
    return dolls,eye,target,fade


class Renderer:
    def __init__(self,width,height):
        self.ctx=ctx=gl.create_standalone_context(backend='egl',device_index=software_device())
        if 'llvmpipe' not in ctx.info['GL_RENDERER'].lower():
            raise RuntimeError('A CPU-only Mesa context is required')
        self.width,self.height=width,height
        self.screen=ctx.program(vertex_shader=SCREEN_VS,fragment_shader=SCREEN_FS)
        self.wall=ctx.texture((960,540),3,backdrop().tobytes())
        self.wall.repeat_x=self.wall.repeat_y=False
        self.screen_vao=ctx.vertex_array(self.screen,[])
        self.floor=ctx.program(vertex_shader=FLOOR_VS,fragment_shader=FLOOR_FS)
        self.floor['size']=(width,height)
        self.shadow=ctx.program(vertex_shader=SHADOW_VS,fragment_shader=SHADOW_FS)
        patch=ctx.buffer(np.array([[-1,-1],[1,-1],[-1,1],[1,1]],'f4').tobytes())
        self.floor_vao=ctx.vertex_array(self.floor,[(patch,'2f','point')])
        self.shadow_vao=ctx.vertex_array(self.shadow,[(patch,'2f','point')])
        self.doll=ctx.program(vertex_shader=DOLL_VS,fragment_shader=DOLL_FS)
        self.doll['paint0']=1
        self.doll['paint1']=2
        self.halves=[]
        for a,b in [(0,.499),(.501,1.0)]:
            v,i=lathe(a,b,True)
            self.halves.append(ctx.vertex_array(self.doll,[(ctx.buffer(v.tobytes()),'3f 3f 2f','point','normal','texcoord')],ctx.buffer(i.tobytes())))
        self.paints=[]
        for i in range(len(SIDES)):
            tex=ctx.texture((1024,1024),3,paint(i).tobytes())
            tex.repeat_x=True
            tex.repeat_y=False
            tex.build_mipmaps()
            self.paints.append(tex)
        self.fbo=ctx.simple_framebuffer((width,height),components=3)
        ctx.enable(gl.BLEND)
        ctx.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA

    def frame(self,t):
        ctx=self.ctx
        dolls,eye,target,fade=scene(t)
        vp=camera_matrix(eye,target,self.width/self.height)
        self.fbo.use()
        self.fbo.clear(0,0,0,1)
        self.wall.use(0)
        ctx.disable(gl.DEPTH_TEST)
        self.screen['time']=t
        self.screen['fade']=fade
        self.screen_vao.render(gl.TRIANGLES,vertices=3)
        ctx.enable(gl.DEPTH_TEST)
        for p in (self.floor,self.shadow,self.doll):
            p['vp'].write(vp)
        self.floor['fade']=fade
        self.floor['time']=t
        self.floor_vao.render(gl.TRIANGLE_STRIP)
        self.shadow['fade']=fade
        ctx.depth_mask=False
        for x,y,z,h,*_ in dolls:
            self.shadow['footprint']=(x,z,.48*h)
            self.shadow_vao.render(gl.TRIANGLE_STRIP)
        ctx.depth_mask=True
        self.doll['eye']=tuple(eye)
        self.doll['fade']=fade
        for x,y,z,h,yaw,a,b,u,detail,spark,lift in dolls:
            self.doll['angle']=yaw
            self.doll['mix_paint']=u
            self.doll['detail']=detail
            self.doll['spark']=spark
            self.paints[a].use(1)
            self.paints[b].use(2)
            for i,mesh in enumerate(self.halves):
                self.doll['place']=(x,y+i*lift,z,h)
                mesh.render(gl.TRIANGLES)
        return self.fbo.read(components=3,alignment=1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size',default='1920x1080')
    parser.add_argument('--fps',type=int,default=FPS)
    parser.add_argument('--stills',type=float,nargs='*')
    parser.add_argument('--output',type=Path,default=Path('media/Night_Garden_v1_1080p60.mp4'))
    options=parser.parse_args()
    width,height=map(int,options.size.split('x'))
    render=Renderer(width,height)
    print(render.ctx.info['GL_RENDERER'],flush=True)
    if options.stills:
        out=Path('scratch/stills')
        out.mkdir(parents=True,exist_ok=True)
        for t in options.stills:
            image=Image.frombytes('RGB',(width,height),render.frame(t)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            image.save(out/f'{t:05.2f}.jpg',quality=94)
        return
    options.output.parent.mkdir(parents=True,exist_ok=True)
    if options.output.exists():
        raise FileExistsError(options.output)
    audio=Path('media/night_garden.wav')
    audio.parent.mkdir(exist_ok=True)
    build_score(audio)
    ffmpeg=Path(sys.executable).parent/'ffmpeg'
    temp=options.output.with_suffix('.partial.mp4')
    cmd=[str(ffmpeg),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',options.size,
         '-r',str(options.fps),'-i','-','-i',str(audio),'-vf','vflip,format=yuv420p',
         '-c:v','libx264','-preset','fast','-crf','16','-threads:v','8','-c:a','aac','-b:a','192k',
         '-movflags','+faststart','-t',str(END),str(temp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for i in range(round(END*options.fps)):
            encoder.stdin.write(render.frame(i/options.fps))
            if i%(options.fps*2)==0:
                print(f'{i/options.fps:g} / {END:g} s',flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('FFmpeg did not finish')
    temp.rename(options.output)
    print(options.output,flush=True)


if __name__=='__main__':
    main()
