"""Writes materials.glb, a small scene with every material that the web viewer supports.

    python examples/pack/make_materials.py materials.glb
    npx quetzalli pack materials.glb
"""
import io, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from quetzalli import geometry as G
from PIL import Image


def glb(path,prims,mats,images=()):
    b=bytearray(); bv=[]; ac=[]
    def add(a,t,ty,mm=False):
        a=np.ascontiguousarray(a,t)
        while len(b)%4: b.append(0)
        bv.append(dict(buffer=0,byteOffset=len(b),byteLength=a.nbytes)); b.extend(a.tobytes())
        d=dict(bufferView=len(bv)-1,componentType={np.float32:5126,np.uint32:5125}[t],count=len(a),type=ty)
        if mm: d['min'],d['max']=a.min(0).tolist(),a.max(0).tolist()
        ac.append(d); return len(ac)-1
    ms=[]
    for V,F,uv,m,C in prims:
        F=np.asarray(F); N=G.vertex_normals(V,F)
        if uv is not None and len(uv)==len(F)*3: V=np.asarray(V)[F.ravel()]; N=N[F.ravel()]; C=None if C is None else C[F.ravel()]; F=np.arange(len(V)).reshape(-1,3)
        at=dict(POSITION=add(V,np.float32,'VEC3',True),NORMAL=add(N,np.float32,'VEC3'))
        if uv is not None: at['TEXCOORD_0']=add(uv,np.float32,'VEC2')
        if C is not None: at['COLOR_0']=add(C,np.float32,'VEC3')
        ms.append(dict(primitives=[dict(attributes=at,indices=add(F.ravel(),np.uint32,'SCALAR'),material=m)]))
    im=[]
    for i in images:
        o=io.BytesIO(); i.save(o,'PNG' if i.mode=='RGBA' else 'JPEG',quality=92); d=o.getvalue()
        while len(b)%4: b.append(0)
        bv.append(dict(buffer=0,byteOffset=len(b),byteLength=len(d))); b.extend(d); im.append(dict(bufferView=len(bv)-1,mimeType='image/png' if i.mode=='RGBA' else 'image/jpeg'))
    while len(b)%4: b.append(0)
    j=dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=list(range(len(ms))))],nodes=[dict(mesh=i) for i in range(len(ms))],meshes=ms,materials=mats,accessors=ac,bufferViews=bv,buffers=[dict(byteLength=len(b))])
    if im: j.update(images=im,textures=[dict(source=i) for i in range(len(im))])
    s=json.dumps(j).encode(); s+=b' '*(-len(s)%4)
    open(path,'wb').write(b'glTF'+struct.pack('<II',2,28+len(s)+len(b))+struct.pack('<I',len(s))+b'JSON'+s+struct.pack('<I',len(b))+b'BIN\0'+bytes(b))


if __name__=='__main__':
    y,x=np.mgrid[0:512,0:512]/512
    ck=((x*8).astype(int)+(y*8).astype(int))%2; img=Image.fromarray((np.where(ck[...,None]>0,[200,60,40],[235,225,205])).astype(np.uint8))
    h=np.sin(x*np.pi*40)*np.sin(y*np.pi*40); gx,gy=np.gradient(h,axis=1)*18,np.gradient(h,axis=0)*18; n=np.stack([-gx,gy,1+0*gx],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True); nm=Image.fromarray(((n*.5+.5)*255).astype(np.uint8))
    lf=np.zeros((256,256,4),np.uint8); yy,xx=np.mgrid[-1:1:256j,-1:1:256j]; lf[...,:3]=(50,120,40); lf[...,3]=((xx*2.2)**2+yy**2<.85)*255; lf=Image.fromarray(lf)
    P=lambda **k:k; pb=lambda c,m,r,**k:dict(pbrMetallicRoughness=dict(baseColorFactor=[*c,1],metallicFactor=m,roughnessFactor=r,**k))
    M=[pb((1,.72,.3),1,.18),dict(**pb((1,1,1),0,0.0),extensions=dict(KHR_materials_transmission=dict(transmissionFactor=1),KHR_materials_volume=dict(thicknessFactor=1,attenuationDistance=2.,attenuationColor=[.75,.93,.98]))),
       pb((1,1,1),0,.45,baseColorTexture=dict(index=0)),dict(**pb((.9,.9,.92),1,.25),normalTexture=dict(index=1)),dict(**pb((.55,.01,.02),0,.5),extensions=dict(KHR_materials_clearcoat=dict(clearcoatFactor=1,clearcoatRoughnessFactor=.03))),
       dict(**pb((.35,.35,.35),1,.2),extensions=dict(KHR_materials_iridescence=dict(iridescenceFactor=1,iridescenceIor=1.45,iridescenceThicknessMaximum=430))),dict(**pb((1,1,1),0,.6,baseColorTexture=dict(index=2)),alphaMode='MASK',doubleSided=True),
       dict(**pb((0,0,0),0,1),emissiveFactor=[1,.5,.15],extensions=dict(KHR_materials_emissive_strength=dict(emissiveStrength=9))),pb((.05,.12,.35),0,.12)]
    S=lambda c,m,uv=True:(lambda s:(s[0]*.5+c,s[1],s[2],m,None))(G.sphere(1,segments=128,rings=64))
    pr=[S((-1.2,.5,0),0),S((0,.5,0),1),S((1.2,.5,0),2),S((-1.2,.5,-1.25),3),S((0,.5,-1.25),4),S((1.2,.5,-1.25),5)]
    q=G.quad((-.45,0,1.05),(.25,0,1.05),(.25,.9,.85),(-.45,.9,.85)); pr.append((q[0]+(-1.3,0,-.05),q[1],q[2]*[1,-1]+[0,1],6,None))
    t=G.torus(.3,.07); pr.append((t[0]+(.9,.08,1.),t[1],None,7,None)); b=G.box((.55,.55,.55),(0,.275,1.05),bevel=.05); pr.append((b[0],b[1],None,8,None))
    glb(sys.argv[1] if len(sys.argv)>1 else 'materials.glb',pr,M,[img,nm,lf])
