import subprocess, numpy as np, sys
f=sys.argv[1]
W,H=480,270
p=subprocess.run(["ffmpeg","-v","error","-i",f,"-vf","fps=4,scale=480:270","-f","rawvideo","-pix_fmt","gray","-"],capture_output=True).stdout
a=np.frombuffer(p,np.uint8).reshape(-1,H,W)
out=[]
for i,fr in enumerate(a):
    rows=np.where((fr>30).sum(1)>2)[0]
    top=rows.min()*4 if len(rows) else -1; bot=rows.max()*4 if len(rows) else -1
    out.append((i/4,top,bot))
print(f, "max bottom px", max(o[2] for o in out), "min top px", min(o[1] for o in out if o[1]>=0))
print(" ".join(f"{t:.1f}:{b}" for t,_,b in out[::4]))
