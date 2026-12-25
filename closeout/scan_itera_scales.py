"""In one Hugging Face repo, do the gate and up halves of each expert share one NVFP4 global scale? Reads only the file headers and the small scale tensors, by HTTP range.
  python scan_itera_scales.py REPO REVISION"""
import json,struct,sys,urllib.request,concurrent.futures as cf
H={"User-Agent":"generic-client"}; rid,sha=sys.argv[1:3]; b=f"https://huggingface.co/{rid}/resolve/{sha}/"
import time
def raw(f,r=None):
    for t in range(6):
        try: return _raw(f,r)
        except Exception as e: err=e; time.sleep(1+t)
    raise SystemExit(f'{rid}: network {err!r}'[:150])
def _raw(f,r=None): return urllib.request.urlopen(urllib.request.Request(b+f,headers={**H,**({"Range":f"bytes={r[0]}-{r[1]}"} if r else {})}),timeout=12).read()
ix=json.loads(raw("model.safetensors.index.json"))["weight_map"]
ks=[k for k in ix if 'weight_global_scale' in k and 'experts' in k and not k.startswith('mtp') and 'down' not in k]
print(rid,'expert scale tensors',len(ks),ks[:2],flush=True)
if not ks or 'gate_up_proj' not in ks[0]: sys.exit()
def head(f): n=struct.unpack("<Q",raw(f,(0,7)))[0]; return f,n,json.loads(raw(f,(8,7+n)))
with cf.ThreadPoolExecutor(4) as ex:
    hd={f:(n,h) for f,n,h in ex.map(head,sorted({ix[k] for k in ks}))}
    def one(k):
        n,h=hd[ix[k]]; a,z=h[k]['data_offsets']; return struct.unpack(f"<{(z-a)//4}f",raw(ix[k],(8+n+a,8+n+z-1)))
    V=list(ex.map(one,ks))
r=[max(v[i]/v[i+1],v[i+1]/v[i]) for v in V for i in range(0,len(v),2)]; d=[x for x in r if x!=1]
print(rid,'experts',len(r),'differ',len(d),'max ratio',round(max(r),3),flush=True)
