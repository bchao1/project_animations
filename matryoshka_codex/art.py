"""Original painted-lacquer designs in the doll's cylindrical UV space."""

from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw

SIZE = 1024
PALETTES = (
    ('#572c2a', '#bc6351', '#efb880'), ('#592b30', '#c56753', '#ffc08e'),
    ('#713a34', '#d48053', '#f8ba79'), ('#683e37', '#df8659', '#f9d49d'),
    ('#714634', '#dfa15e', '#f8d39b'), ('#663142', '#ce7978', '#f4b597'),
    ('#512e49', '#b6698c', '#ffd2ad'), ('#3e3e5b', '#95a8c7', '#f4c79b'),
    ('#234651', '#76ada5', '#f3cd8c'), ('#184956', '#80bfad', '#f5ce88'),
    ('#19464e', '#7eb9a8', '#ffca8e'), ('#173e45', '#e38263', '#ffd098'),
)


def paint(stage):
    base, petal, gold = PALETTES[stage]
    image = Image.new('RGB', (SIZE, SIZE), base)
    d = ImageDraw.Draw(image)

    def box(x, y, rx, ry):
        return ((x-rx)*SIZE, (y-ry)*SIZE, (x+rx)*SIZE, (y+ry)*SIZE)

    def oval(x, y, rx, ry, fill, outline=None, width=1):
        d.ellipse(box(x,y,rx,ry), fill=fill, outline=outline, width=width)

    def line(points, fill, width=2):
        d.line([(x*SIZE,y*SIZE) for x,y in points], fill=fill, width=width, joint='curve')

    def polygon(points, color):
        d.polygon([(x*SIZE,y*SIZE) for x,y in points], fill=color)

    def flower(x, y, r, color, n=6):
        for k in range(n):
            angle=k*2*pi/n
            oval(x+0.57*r*cos(angle),y+0.77*r*sin(angle),0.37*r,0.58*r,color)
        oval(x,y,0.28*r,0.43*r,gold)

    # Ring inlays wrap across the seam and continue around the back.
    d.rectangle((0, .034*SIZE, SIZE, .142*SIZE), fill='#3f2529')
    d.rectangle((0, .855*SIZE, SIZE, SIZE), fill='#30292a')
    for y in (.045, .096, .416, .494, .508, .857, .897, .955):
        line([(0,y),(1,y)], gold if y in (.096,.494,.897) else petal, 4 if y in (.494,.897) else 2)
    oval(.5,.263,.139,.171,'#42282f',gold,7)
    oval(.5,.273,.118,.138,'#f4c99c',petal,4)
    oval(.5,.225,.108,.083,'#382931')
    oval(.474,.258,.063,.076,'#f4c99c')
    oval(.534,.265,.061,.074,'#f4c99c')
    for side in (-1,1):
        x=.5 + .044*side
        d.arc(box(x, .288, .024, .024), 200, 339, fill='#743e39', width=3)
        oval(x,.308,.011,.015,'#34232a')
        oval(x-.003,.303,.0031,.0043,'#ffead4')
        oval(.5+.071*side,.335,.020,.013,'#d98172')
        if stage>2:
            for k in range(3):
                oval(.5+side*(.065+.008*k),.326+k%2*.009,.0017,.0023,'#9c514e')
    line([(.497,.323),(.494,.335),(.501,.337)], '#ac6a58', 2)
    d.arc(box(.5,.347,.023,.017), 10, 168, fill='#853c41', width=3)
    # The apron holds a moth in a painted wreath.
    oval(.5,.682,.133,.165,'#273539',petal,5)
    oval(.5,.682,.121,.151,'#213135',gold,3)
    for sign in (-1,1):
        stem=[(.5+sign*.106*sin(pi*k/44),.819-.255*k/44) for k in range(45)]
        line(stem, '#b8835d', 3)
        for k in range(3,min(20,4+stage*2),2):
            for offset in (0,17):
                a,b=stem[k+offset]
                polygon([(a,b),(a+sign*.018,b-.017),(a+sign*.016,b+.003),(a,b+.01)], '#739b81')
    flower(.5,.761,.035,petal,5)
    if stage>=2:
        for sign in (-1,1):
            flower(.5+sign*.079,.713,.022,petal,5)
            flower(.5+sign*.064,.618,.019,gold,6)
    if stage>=6:
        for sign in (-1,1):
            wing=[(.5,.674),(.5+sign*.064,.639),(.5+sign*.062,.671),(.5+sign*.041,.697),(.5,.706)]
            polygon(wing, '#c26b57')
            polygon([(.5,.681),(.5+sign*.050,.649),(.5+sign*.036,.68),(.5,.704)], petal)
            line([(.5,.684),(.5+sign*.046,.657),(.5+sign*.032,.684)], gold, 3)
            line([(.5,.674),(.5+sign*.017,.647),(.5+sign*.024,.648)], gold)
        oval(.5,.686,.007,.027,gold)
    if stage>=4:
        rng=np.random.default_rng(21)
        for j in range(28+3*stage):
            y=float(rng.uniform(.539,.833)); x=float(rng.uniform(0,1))
            if abs(x-.5)<.14:
                continue
            flower(x,y,.008 if j%3 else .014,petal,5)
        for j in range(28):
            x=j/28
            polygon([(x,.047),(x+.006,.065),(x,.081),(x-.006,.065)], petal)
    if stage>=8:
        for j in range(96):
            x=j/96
            oval(x,.477,.0018,.0031,gold)
            oval(x,.918,.0022,.0045,petal)
        for x,y in ((.455,.572),(.542,.574),(.448,.735),(.552,.735),(.5,.626)):
            line([(x-.006,y),(x+.006,y)],gold)
            line([(x,y-.009),(x,y+.009)],gold)
    return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
