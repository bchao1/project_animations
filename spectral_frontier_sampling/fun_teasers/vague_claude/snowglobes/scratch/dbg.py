import sys; sys.argv=['x']; sys.path.insert(0,'.')
import scene as SC, math
print('XS', [round(x,2) for x in SC.XS], 'XC', SC.XC, 'WROW', SC.WROW)
for t in (14.0, 16, 20):
    print(t, SC.camera_pose(t))
