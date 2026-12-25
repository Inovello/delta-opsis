"""Do gate and up share one global scale per expert in IteraCompute's Agent-Venus file? Reads only the 40 + 40 tiny weight_global_scale tensors (about 120 KB) by HTTP range."""
import json, struct, urllib.request, concurrent.futures as cf
R="IteraCompute/Agent-Venus-35BA3B-NVFP4"; S="203cc1cda17955e7299407efa61d964f47494ac7"
def rng(f,a,b): return urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/{R}/resolve/{S}/{f}",headers={"User-Agent":"Mozilla/5.0","Range":f"bytes={a}-{b}"}),timeout=60).read()
ix=json.load(open("itera/model.safetensors.index.json"))["weight_map"]; H={}
def head(f): n=struct.unpack("<Q",rng(f,0,7))[0]; return f,n,json.loads(rng(f,8,7+n))
with cf.ThreadPoolExecutor(8) as ex:
    for f,n,h in ex.map(head,sorted(set(ix.values()))): H[f]=(n,h)
def get(k):
    f=ix[k]; n,h=H[f]; a,b=h[k]["data_offsets"]; v=rng(f,8+n+a,8+n+b-1); return k,h[k]["shape"],struct.unpack(f"<{len(v)//4}f",v)
ks=[k for k in ix if k.endswith("weight_global_scale") and "experts" in k]; eq=ne=0; mx=0; lo=1e9; hi=0
with cf.ThreadPoolExecutor(8) as ex:
    for k,s,v in ex.map(get,ks):
        lo=min(lo,*v); hi=max(hi,*v)
        if s==[256,2]:
            for i in range(256):
                a,b=v[2*i:2*i+2]; eq+=a==b; ne+=a!=b; mx=max(mx,abs(a/b-1))
print("tensors",len(ks),"| experts with equal gate and up scale:",eq,"different:",ne,"largest relative difference",round(mx,4),"| all scales from",lo,"to",hi)
k="model.language_model.layers.5.mlp.experts.gate_up_proj.weight_packed"; print(k,H[ix[k]][1][k], "shards:",sorted({ix[x] for x in ix if "mlp.experts" in x}))
