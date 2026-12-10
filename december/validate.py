"""Evaluate the prescribed modes on identical pairs of the official val split."""
import argparse,hashlib,json,os,time
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from benchmark import DEVICE,G,MODES,Head,Stem,arrays,batch_images,sync
from audit import CACHE,OUT,ROOT,NAMES
from score import Scores
from cache_images import read_raster

CONFIG=[("optical","clean"),("sar","clean"),("fusion","clean"),("optical","haze"),
        ("fusion","haze"),("optical","contrast"),("fusion","contrast"),("optical","cloud"),
        ("fusion","cloud"),("held","clean"),("fusion","swapped")]

def decode(z,limit=20):
    p=z[:,0].sigmoid()
    local=F.max_pool2d(p[:,None],3,1,1)[:,0]
    scores,loc=(p*(p==local)).flatten(1).topk(limit,dim=1)
    rows=torch.arange(len(z),device=z.device)[:,None]
    y=loc//G;x=loc%G
    t=z.permute(0,2,3,1)[rows,y,x]
    ctr=(torch.stack([x,y],-1)+t[:,:,1:3])/G
    wh=t[:,:,3:5].clamp(-8,4).exp()/(2*G)
    angle=.5*torch.atan2(t[:,:,6],t[:,:,5])
    u=torch.stack([angle.cos(),angle.sin()],-1)*wh[:,:,:1]
    v=torch.stack([-angle.sin(),angle.cos()],-1)*wh[:,:,1:]
    corners=ctr[:,:,None,:]+torch.stack([u+v,u-v,-u-v,-u+v],2)
    prob,cls=t[:,:,7:].softmax(-1).max(-1)
    return corners,cls,scores*prob,scores

class Text:
    def __init__(self,prompts=None):
        from transformers import CLIPModel,CLIPProcessor
        model=os.getenv("CLIP","openai/clip-vit-base-patch32")
        revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268" if model=="openai/clip-vit-base-patch32" else None
        self.net=CLIPModel.from_pretrained(model,revision=revision).to(DEVICE).eval()
        proc=CLIPProcessor.from_pretrained(model,revision=revision,use_fast=False)
        inputs=proc(text=prompts or ["an overhead image of a "+c for c in NAMES],padding=True,return_tensors="pt").to(DEVICE)
        self.text=F.normalize(self.net.get_text_features(**inputs),dim=-1)
    def predict(self,rgb,box):
        n,k=box.shape[:2];ctr=box.mean(2)
        radius=((box.amax(2)-box.amin(2)).amax(-1)*.65).clamp(min=.025)
        g=torch.linspace(-1,1,224,device=DEVICE);yy,xx=torch.meshgrid(g,g,indexing="ij")
        coords=(ctr[:,:,None,None]+radius[:,:,None,None,None]*torch.stack([xx,yy],-1))*2-1
        images=rgb.repeat_interleave(k,0)
        crops=F.grid_sample(images,coords.reshape(-1,224,224,2),align_corners=False)
        return self.classify(crops,n,k)
    def classify(self,crops,n,k):
        mean=crops.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
        std=crops.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
        feat=torch.cat([self.net.get_image_features(pixel_values=x) for x in ((crops-mean)/std).split(48)])
        logits=F.normalize(feat,dim=-1)@self.text.T
        return logits.reshape(n,k,-1).max(-1)
    def native(self,images,box):
        crops=[]
        g=torch.linspace(-1,1,224,device=DEVICE);yy,xx=torch.meshgrid(g,g,indexing="ij")
        grid=torch.stack([xx,yy],-1)
        for pixels,p in zip(images,box):
            image=torch.from_numpy(pixels).permute(2,0,1)[None].to(DEVICE).float()/255
            ctr=p.mean(1);rad=((p.amax(1)-p.amin(1)).amax(-1)*.65).clamp(min=.025)
            coords=2*(ctr[:,None,None]+rad[:,None,None,None]*grid)-1
            crops.append(F.grid_sample(image.expand(len(p),-1,-1,-1),coords,align_corners=False))
        return self.classify(torch.cat(crops),*box.shape[:2])

@torch.inference_mode()
def run(args):
    d=arrays("val");p=sorted((CACHE/("pilot_checkpoints" if args.pilot else "checkpoints")).glob("epoch_*.pt"))[-1]
    ck=torch.load(p,weights_only=True,map_location=DEVICE);stem=Stem().to(DEVICE)
    weights_sha=hashlib.sha256(p.read_bytes()).hexdigest()
    ids=np.arange(len(d["names"]))
    if args.available:
        mask=np.ones(len(ids),bool)
        for s in ("optical","sar"):mask &= np.fromfile(CACHE/f"val_{s}.progress",np.uint8).astype(bool)
        ids=ids[mask]
    if args.limit:ids=ids[:args.limit]
    dest=OUT/(args.tag or "official");dest.mkdir(exist_ok=True,parents=True)
    (dest/"scene_ids.txt").write_text("\n".join(d["names"][ids]))
    order=np.random.default_rng(42).permutation(ids)
    swapped=np.arange(len(d["names"]));swapped[order]=np.roll(order,1)
    clean_ids=set((OUT/"val_unique_to_split.txt").read_text().splitlines())
    for mode,cond in CONFIG:
        f=dest/f"{mode}_{cond}.json"
        if f.exists() and not args.available and not args.limit:
            previous=json.loads(f.read_text())
            if previous.get("weights_sha256")==weights_sha and previous.get("images")==len(ids):
                continue
        model=Head(mode).to(DEVICE).eval();model.load_state_dict(ck[mode])
        text=Text() if mode=="held" else None
        def originals(ix):
            out=[]
            for k in ix:
                with Image.open(ROOT/f"optical/images/val/{d['names'][k]}.jpg") as im:
                    out.append(np.array(im.convert("RGB")))
            return out
        def forward(ix,rasters=None,native_pixels=None):
            if rasters is None:
                a,b=batch_images(d,ix,cond,swapped[ix] if cond=="swapped" else None)
            else:
                a,b=batch_images(rasters,[0],cond)
            with torch.autocast(DEVICE,dtype=torch.float16,enabled=DEVICE!="cpu"):
                x=stem(a) if mode!="sar" else None;y=stem(b) if mode!="optical" else None
                box,cls,score,obj=decode(model(x,y))
            if text is not None:
                sim,cls=text.native(native_pixels if native_pixels is not None else originals(ix),box)
                score=obj*(sim+1)/2
            return [z.cpu().numpy() for z in (box,cls,score,obj)]
        ms=[];end_ms=[]
        forward(ids[:1])
        for k in ids[np.linspace(0,len(ids)-1,min(len(ids),25)).astype(int)]:
            raw=originals([k]) if text is not None else None
            sync();t=time.perf_counter();forward([k],native_pixels=raw);sync();ms.append((time.perf_counter()-t)*1000)
            sync();t=time.perf_counter();rasters={};raw=None
            for sen,code in [("optical","RGB"),("sar","L")]:
                scene=d["names"][swapped[k] if sen=="sar" and cond=="swapped" else k]
                path=ROOT/f"{sen}/images/val/{scene}.jpg"
                if text is not None and sen=="optical":raw=originals([k])
                a=read_raster(path,code)
                rasters[sen]=a.reshape(1,112,112,-1)
            forward([k],rasters,native_pixels=raw);sync();end_ms.append((time.perf_counter()-t)*1000)
        sc=Scores(); geo=Scores(); independent=Scores(); top5=Scores()
        size=8 if mode=="held" else 64
        for start in range(0,len(ids),size):
            ix=ids[start:start+size];bb,cc,ss,oo=forward(ix)
            for i,k in enumerate(ix):
                lo,hi=d["offsets"][k:k+2];good=d["good"][lo:hi]
                ref=d["pts"][lo:hi][good];rc=d["classes"][lo:hi][good]
                valid=oo[i]>=.10;box=bb[i][valid];c=cc[i][valid];s=ss[i][valid]
                sc.add(ref,rc,box,c,s)
                if mode=="fusion" and cond=="clean":
                    subset=valid.copy();subset[5:]=False
                    top5.add(ref,rc,bb[i][subset],cc[i][subset],ss[i][subset])
                if d["names"][k] in clean_ids:independent.add(ref,rc,box,c,s)
                geo.add(ref,rc*0,box,c*0,oo[i][valid])
        obj=dict(mode=mode,condition=cond,images=len(ids),epoch=ck["epoch"],weights_sha256=weights_sha,latency_ms=ms,end_to_end_ms=end_ms,
                 classes=sc.report(),distinct_label_classes=independent.report(),distinct_label_scenes=sum(k in clean_ids for k in d["names"][ids]),geometry=geo.report()[NAMES[0]])
        obj["max_candidates"]=20
        if mode=="held":obj["text_raster"]="native optical JPEG"
        if mode=="fusion" and cond=="clean":obj["top5_classes"]=top5.report()
        tmp=f.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj,indent=2));tmp.replace(f)
        print(f,len(ids),obj["geometry"]["tp"],flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--available",action="store_true")
    ap.add_argument("--limit",type=int);ap.add_argument("--tag")
    ap.add_argument("--pilot",action="store_true")
    run(ap.parse_args())
