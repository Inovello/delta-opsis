"""Does IteraCompute's Agent-Venus file decode to the original weights, and what would vLLM make of it? A few experts, read by HTTP range (about 20 MB), compared with inclusionAI's BF16 original. numpy only.
SQNR in dB: 20 dB = 10% error, 0 dB = the error is as large as the weights themselves."""
import json, struct, urllib.request, concurrent.futures as cf
import numpy as np
UA={"User-Agent":"Mozilla/5.0"}
class Repo:
    def __init__(s,repo,sha,ix): s.u=f"https://huggingface.co/{repo}/resolve/{sha}/"; s.ix=json.load(open(ix))["weight_map"]; s.h={}
    def rng(s,f,a,b): return urllib.request.urlopen(urllib.request.Request(s.u+f,headers={**UA,"Range":f"bytes={a}-{b}"}),timeout=120).read()
    def head(s,f):
        if f not in s.h: n=struct.unpack("<Q",s.rng(f,0,7))[0]; s.h[f]=(n,json.loads(s.rng(f,8,7+n)))
        return s.h[f]
    def part(s,k,e):
        """expert e of a stacked tensor [256, ...] -> raw bytes, shape of the rest, type"""
        f=s.ix[k]; n,h=s.head(f); v=h[k]; a,b=v["data_offsets"]; step=(b-a)//v["shape"][0]; o=8+n+a+e*step
        return s.rng(f,o,o+step-1),v["shape"][1:],v["dtype"]
I=Repo("IteraCompute/Agent-Venus-35BA3B-NVFP4","203cc1cda17955e7299407efa61d964f47494ac7","itera/model.safetensors.index.json")
O=Repo("inclusionAI/Agent-Venus-35BA3B","f24ab44072b4ab86b52c4c4ea2d2571aaf64b403","venus/model.safetensors.index.json")
E2M1=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
def f8_table():
    t=np.zeros(256,np.float32)
    for i in range(256):
        s=-1 if i&128 else 1; e=i>>3&15; m=i&7
        t[i]=np.nan if (i&127)==127 else s*(m/8*2**-6 if e==0 else (1+m/8)*2.0**(e-7))
    return t
F8=f8_table(); POS=F8[:127]
def to_f8(x): # nearest E4M3 value (positive), saturating
    j=np.searchsorted(POS,x); j=np.clip(j,1,126); return np.where(x-POS[j-1]<=POS[j]-x,POS[j-1],POS[j])
def nib(b,shape): b=np.frombuffer(b,np.uint8).reshape(shape); return E2M1[np.stack([b&15,b>>4],-1).reshape(shape[0],-1)]
def db(w,q): return 10*np.log10((w**2).sum()/((w-q)**2).sum())
def one(L,e):
    p=f"model.language_model.layers.{L}.mlp.experts."; o,sh,_=O.part(p+"gate_up_proj",e); w=(np.frombuffer(o,np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(sh)
    pk,sh,_=I.part(p+"gate_up_proj.weight_packed",e); q=nib(pk,sh); sc,ss,_=I.part(p+"gate_up_proj.weight_scale",e); s=F8[np.frombuffer(sc,np.uint8)].reshape(ss); g=np.frombuffer(I.part(p+"gate_up_proj.weight_global_scale",e)[0],np.float32)
    N=w.shape[0]//2; S=np.repeat(s,16,1); G=np.r_[np.full(N,g[0]),np.full(N,g[1])][:,None]
    proper=q*S/G; vllm=q*S/g[0]
    gs=min(g); s2=np.where(G[:, :1]==gs,s,to_f8(s*(gs/G))); fixed=q*np.repeat(s2,16,1)/gs
    baked=q*np.repeat(to_f8(s2/gs),16,1)     # what flashinfer_b12x does: global scale multiplied into the FP8 block scale
    r=lambda a:(db(w[:N],a[:N]),db(w[N:],a[N:]))
    return L,e,g[0]/g[1],r(proper),r(vllm),r(fixed),r(baked),float((s2/gs).min()),float(np.median(s2/gs))
ks=[(L,e) for L in (0,7,20,39) for e in (0,100)]
for f in {R.ix[f"model.language_model.layers.{L}.mlp.experts.{x}"] for L,_ in ks for R,x in ((I,"gate_up_proj.weight_packed"),)}: I.head(f)
with cf.ThreadPoolExecutor(8) as ex: rows=list(ex.map(lambda t:one(*t),ks))
print("layer expert gate/up-scale | gate, up SQNR dB:  as the file means it |  as vLLM reads it (gate's scale for both)  |  repaired (one shared scale)  |  repaired, then flashinfer_b12x's baking | smallest and median baked scale")
for L,e,r,a,b,c,d,m,md in rows: print(f"{L:5d} {e:6d} {r:8.2f}      | "+"  |  ".join(f"{x[0]:6.1f} {x[1]:6.1f}" for x in (a,b,c,d))+f"  | {m:.4f} {md:.4f}")
A=np.array([[*a,*b,*c,*d] for _,_,_,a,b,c,d,_,_ in rows]); print("mean",np.round(A.mean(0),1))
json.dump([list(map(float,(L,e,r,*a,*b,*c,*d))) for L,e,r,a,b,c,d,_,_ in rows],open("weight_check.json","w"))
