"""Writes quetzal.glb: 1.7 million triangles of procedural plumage for the web viewer.

    python examples/pack/make_quetzal.py quetzal.glb
    npx quetzalli pack quetzal.glb --light forest --no-floor --azimuth 49 --elevation 3 --fov 21 --aperture 0.006
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from make_materials import glb
from examples.assets import bird as _b

# coarser barbs than in the studio renderer: wider, fewer, without a rachis
_o = _b.barbs
_b.barbs = lambda V, C, M, K, seed=0: _o(V, C, M, max(4, int(K * .9)), seed, width=1.7, rachis=0)
from examples.assets import quetzal as q, forest as f
B=q.perched(14,2,7); (b,w)=f.perch(3); mo=f.moss_on(b,w,2600,size=(.8,2.0))
pb=lambda c,m,r,**k:dict(pbrMetallicRoughness=dict(baseColorFactor=[*c,1],metallicFactor=m,roughnessFactor=r),doubleSided=True,**k)
thin=lambda a:dict(KHR_materials_diffuse_transmission=dict(diffuseTransmissionFactor=a))
w1=(1,1,1)
MATS=[dict(name='core',**pb(w1,0,.8)),
 dict(name='green',**pb(w1,1,.42,extensions=dict(KHR_materials_iridescence=dict(iridescenceFactor=.75,iridescenceIor=1.5,iridescenceThicknessMaximum=195)))),
 dict(name='soft',**pb(w1,0,.7,extensions=thin(.25))), dict(name='eyes',**pb(w1,0,.04)), dict(name='moss',**pb(w1,0,.7,extensions=thin(.3))),
 dict(name='black',**pb(w1,0,.45)), dict(name='bill',**pb(w1,0,.3))]
MAT=dict(green=1,wing_green=1,train=1,red=2,white=2,black=5,core=0,bill=6,eyes=3)
P=[(o.V,o.F,None,MAT[k],np.clip(o.C,0,1)) for k,o in B.items()]+[(b[0],b[1],None,0,np.clip(b[3],0,1)),(mo[0],mo[1],None,4,np.clip(mo[3],0,1))]
def near(p,r=4.2):
    V,F,u,m,C=p; k=(np.abs(V[F][...,2]).max(1)<r); F=F[k]; i,j=np.unique(F,return_inverse=True); return V[i],j.reshape(-1,3),u,m,C[i]
P[-2:]=[near(p) for p in P[-2:]]
print(f'{sum(len(p[1]) for p in P):,} triangles')
glb(sys.argv[1] if len(sys.argv) > 1 else 'quetzal.glb',P,MATS)
