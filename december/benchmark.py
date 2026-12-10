"""Compact paired detector for a full official M4-SAR benchmark on Apple silicon."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from audit import CACHE, OUT, NAMES

G=16
MODES=("optical","sar","fusion","held")
HELD=(1,5)
DEVICE=os.environ.get("DEVICE","cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
BATCH=64
EPOCHS=3

def sync():
    if DEVICE=="mps":torch.mps.synchronize()
    elif DEVICE=="cuda":torch.cuda.synchronize()

class Stem(nn.Module):
    """Fixed DINOv2-S patch filters with overlapping patches at small scale."""
    def __init__(self):
        super().__init__()
        path=os.environ.get("DINO_WEIGHTS")
        if not path:
            from huggingface_hub import hf_hub_download
            path=hf_hub_download("facebook/dinov2-small","model.safetensors",revision="ed25f3a31f01632728cabb09d1542f84ab7b0056")
        w=load_file(path)
        kernel=w["embeddings.patch_embeddings.projection.weight"][:32]
        self.register_buffer("kernel",kernel)
        self.register_buffer("bias",w["embeddings.patch_embeddings.projection.bias"][:32])
    def forward(self,x):
        return F.conv2d(F.pad(x,(3,4,3,4)),self.kernel,self.bias,stride=7)

class Head(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode in ("fusion","held"):
            self.gate=nn.Conv2d(64,32,1)
            nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
        self.layers=nn.Sequential(nn.Conv2d(32,40,3,padding=1),nn.GroupNorm(5,40),nn.SiLU(),
            nn.Conv2d(40,40,3,padding=2,dilation=2),nn.GroupNorm(5,40),nn.SiLU(),
            nn.Conv2d(40,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,13,1))
        self.layers[-1].bias.data[0]=-3
    def forward(self,a,b):
        if self.mode=="optical":x=a
        elif self.mode=="sar":x=b
        else:x=a+self.gate(torch.cat([a,b],1)).sigmoid()*(b-a)
        return self.layers(x).float()

def arrays(split):
    raw=np.load(CACHE/f"{split}.npz")
    arrays={k:raw[k] for k in raw.files}
    for s in ("optical","sar"):
        arrays[s]=np.load(CACHE/f"{split}_{s}.npy",mmap_mode="r")
    return arrays

def batch_images(arr,ids,degrade=None,radar_ids=None):
    a,b=[torch.from_numpy(np.array(arr[s][radar_ids if s=="sar" and radar_ids is not None else ids])).permute(0,3,1,2).to(DEVICE).float()/255 for s in ("optical","sar")]
    if degrade=="haze":a=.45*a+.55
    if degrade=="contrast":a=(a-a.mean((2,3),keepdim=True))*.25+a.mean((2,3),keepdim=True)
    if degrade=="cloud":a[:,:,28:84,28:84]=.94
    return (a-.5)*4,((b-.5)*4).expand(-1,3,-1,-1)

def grid_targets(d):
    off=d["offsets"]; t=d["targets"]; cls=d["classes"];good=d["good"]
    images=np.repeat(np.arange(len(off)-1),np.diff(off))
    allow=np.ones(len(off)-1,bool);allow[images[np.isin(cls,HELD)]]=False
    ok=good & ((t[:,:2]>=0)&(t[:,:2]<1)).all(1)&(t[:,2:4]>0).all(1)
    im=images[ok]; t=t[ok]; c=cls[ok]
    ctr=t[:,:2]*G; ix=ctr.astype(int)
    target=np.zeros((len(off)-1,8,G,G),np.float16)
    # A cell can encode one object. Keep the smaller one on collisions.
    cell=im*G*G+ix[:,1]*G+ix[:,0]
    ordered=np.lexsort((np.arange(len(cell)),t[:,2]*t[:,3],cell))
    idx=ordered[np.r_[True,np.diff(cell[ordered])!=0]]
    vals=np.column_stack([np.ones(len(t)),ctr-ix,np.log(t[:,2:4]*G),t[:,4:6],c]).astype(np.float16)
    target[im[idx],:,ix[idx,1],ix[idx,0]]=vals[idx]
    return target,allow

def loss(z,t,allow):
    pos=t[:,0:1]
    normal=(pos*allow).sum().clamp_min(1)
    ce=F.binary_cross_entropy_with_logits(z[:,:1],pos,reduction="none")
    obj=(((1-torch.exp(-ce))**2)*ce*allow).sum()/normal
    geo=(F.smooth_l1_loss(z[:,1:7],t[:,1:7],reduction="none")*pos*allow).sum()/normal
    cls=F.cross_entropy(z[:,7:],t[:,7].long(),reduction="none")[:,None]
    return obj+geo+(cls*pos*allow).sum()/normal

def train(epochs=EPOCHS, pilot=False):
    torch.manual_seed(42); np.random.seed(42)
    stem=Stem().to(DEVICE).eval()
    heads={}
    for m in MODES:
        torch.manual_seed(42);heads[m]=Head(m).to(DEVICE)
        if m!="optical":heads[m].layers.load_state_dict(heads["optical"].layers.state_dict())
    optim=torch.optim.AdamW([p for h in heads.values() for p in h.parameters()],lr=.001)
    d=arrays("train"); grid,allow=grid_targets(d)
    ids0=np.arange(len(allow))
    if pilot:
        ready=[np.fromfile(CACHE/f"train_{s}.progress",np.uint8).astype(bool) for s in ("optical","sar")]
        ids0=ids0[ready[0]&ready[1]]
    else:
        assert all((CACHE/f"train_{s}.ready").exists() for s in ("optical","sar"))
    folder=CACHE/("pilot_checkpoints" if pilot else "checkpoints");folder.mkdir(exist_ok=True)
    stats=[]
    start=0
    checkpoints=sorted(folder.glob("epoch_*.pt"))
    if checkpoints:
        ck=torch.load(checkpoints[-1],weights_only=True,map_location=DEVICE)
        start=ck["epoch"];optim.load_state_dict(ck["optim"])
        for m in MODES:heads[m].load_state_dict(ck[m])
        stats=ck["history"]
    for ep in range(start,epochs):
        order=np.random.default_rng(42+ep).permutation(ids0)
        nsteps=(len(order)+BATCH-1)//BATCH
        sums=np.zeros(4);t0=time.perf_counter();optim.zero_grad()
        for step,i in enumerate(range(0,len(order),BATCH)):
            ids=order[i:i+BATCH];a,b=batch_images(d,ids)
            t=torch.from_numpy(grid[ids]).to(DEVICE).float()
            allowed=torch.from_numpy(allow[ids]).to(DEVICE).view(-1,1,1,1).float()
            with torch.autocast(DEVICE,dtype=torch.float16,enabled=DEVICE!="cpu"):
                x,y=stem(a),stem(b)
                losses=[loss(heads[m](x,y),t,allowed if m=="held" else 1.) for m in MODES]
            divisor=1 if step==nsteps-1 and nsteps%2 else 2
            (sum(losses)/divisor).backward()
            if step%2==1 or step==nsteps-1:
                for h in heads.values():
                    nn.utils.clip_grad_norm_(h.parameters(),5.)
                optim.step();optim.zero_grad()
            sums+=np.array([v.item() for v in losses])
            if step%100==0:print("epoch",ep+1,"step",step,"of",nsteps,flush=True)
        stats.append(dict(epoch=ep+1,loss=(sums/nsteps).tolist(),seconds=time.perf_counter()-t0))
        assert np.isfinite(sums).all()
        ck={m:h.state_dict() for m,h in heads.items()}
        ck.update(epoch=ep+1,optim=optim.state_dict(),history=stats)
        p=folder/f"epoch_{ep+1:02}.pt";torch.save(ck,p.with_suffix(".tmp"));p.with_suffix(".tmp").replace(p)
        (OUT/("pilot_training.json" if pilot else "training.json")).write_text(json.dumps(dict(device=DEVICE,epochs=stats,train=len(ids0),held_train=int(allow[ids0].sum()),modes=MODES,accumulation=2),indent=2))
    print("finished",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--epochs",type=int,default=EPOCHS)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args();train(args.epochs,args.pilot)
