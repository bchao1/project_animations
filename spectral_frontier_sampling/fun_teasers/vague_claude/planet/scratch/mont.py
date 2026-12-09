import sys, glob, os
from PIL import Image, ImageDraw
d=sys.argv[1]; fs=sorted(glob.glob(os.path.join(d,'still_*.png')))
ims=[Image.open(f).convert('RGB') for f in fs]
w,h=ims[0].size; cols=int(sys.argv[2]) if len(sys.argv)>2 else 2
rows=(len(ims)+cols-1)//cols
M=Image.new('RGB',(w*cols,h*rows))
for k,(im,f) in enumerate(zip(ims,fs)):
    M.paste(im,((k%cols)*w,(k//cols)*h)); ImageDraw.Draw(M).text(((k%cols)*w+5,(k//cols)*h+5),os.path.basename(f)[14:19],fill=(255,255,0))
M.save(os.path.join(d,'mont.jpg'),quality=88)
