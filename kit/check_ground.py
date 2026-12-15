"""Exercise actual ground contacts in each public scenario before a practice score."""
import numpy as np
import mujoco as mj
import runner as r

def check(s):
    m=r.scene(r.ASSETS/'g1_23dof.xml',s)
    d=mj.MjData(m)
    if np.count_nonzero(m.geom_type==mj.mjtGeom.mjGEOM_PLANE)!=1:
        raise RuntimeError("Expected exactly one floor")
    d.qpos[2]=.73
    mj.mj_forward(m,d)
    contacts=[float(c.friction[0]) for c in d.contact if 0 in m.geom_bodyid[[c.geom1,c.geom2]]]
    if not contacts or not np.allclose(contacts,s['friction'],rtol=0,atol=1.e-6):
        raise RuntimeError("Check surface and foot friction")
    return round(float(np.median(contacts)),6)
if __name__=='__main__':
    suite=r.read(r.ROOT/'practice.json')
    for sc in suite['scenarios']:
        print(suite['round'],sc['label'],'contact friction',check(sc),'PASS')
