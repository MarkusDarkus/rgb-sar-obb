"""CLIP on the same reference boxes, sampling from original optical JPEGs."""
import json
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from audit import CACHE,OUT,ROOT
from benchmark import DEVICE
from validate import Text

@torch.inference_mode()
def main():
    src=np.load(CACHE/"val.npz");d={k:src[k] for k in src.files}
    clip=Text();cm=np.zeros((6,6),int)
    grid=torch.linspace(-1,1,224,device=DEVICE)
    yy,xx=torch.meshgrid(grid,grid,indexing="ij");unit=torch.stack([xx,yy],-1)
    crops=[];labels=[];total=0
    def flush():
        if not crops:return
        x=torch.cat(crops);true=np.concatenate(labels)
        mean=x.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
        std=x.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
        feat=torch.cat([clip.net.get_image_features(pixel_values=z) for z in ((x-mean)/std).split(48)])
        predicted=(F.normalize(feat,dim=-1)@clip.text.T).argmax(-1).cpu().numpy()
        np.add.at(cm,(true,predicted),1);crops.clear();labels.clear()
    for i,k in enumerate(d["names"]):
        lo,hi=d["offsets"][i:i+2]
        with Image.open(ROOT/f"optical/images/val/{k}.jpg") as im:
            a=np.array(im.convert("RGB"))
        image=torch.from_numpy(a).permute(2,0,1)[None].to(DEVICE).float()/255
        idx=np.flatnonzero(d["good"][lo:hi])+lo
        for start in range(0,len(idx),24):
            ids=idx[start:start+24];p=torch.from_numpy(d["pts"][ids]).to(DEVICE)
            ctr=p.mean(1);rad=((p.amax(1)-p.amin(1)).amax(-1)*.65).clamp(min=.025)
            coords=2*(ctr[:,None,None]+rad[:,None,None,None]*unit)-1
            sampled=F.grid_sample(image.expand(len(ids),-1,-1,-1),coords,align_corners=False)
            crops.append(sampled);labels.append(d["classes"][ids]);total+=len(ids)
            if sum(len(x) for x in labels)>=64:flush()
        if i%2000==0:print(i,total,flush=True)
    flush();assert cm.sum()==190154
    (OUT/"oracle_native.json").write_text(json.dumps(dict(total=int(cm.sum()),correct=int(cm.trace()),
                                confusion=cm.tolist(),input_size="native"),indent=2))
if __name__=="__main__":main()
