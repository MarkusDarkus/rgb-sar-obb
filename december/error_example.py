"""Show a validation scene chosen by labels before inspecting any predictions."""
import json
import numpy as np
import torch
from PIL import Image,ImageDraw
from audit import CACHE,OUT,ROOT
from benchmark import DEVICE,Head,Stem,arrays,batch_images
from validate import decode
from score import Scores

@torch.inference_mode()
def main():
    d=arrays("val");ids=set((OUT/"val_unique_to_split.txt").read_text().splitlines())
    for i,k in enumerate(d["names"]):
        lo,hi=d["offsets"][i:i+2]
        if k in ids and 1<=hi-lo<=3 and (d["classes"][lo:hi]==3).all():break
    else:raise ValueError("No matching validation scene")
    ck=torch.load(CACHE/"checkpoints/epoch_03.pt",weights_only=True,map_location=DEVICE)
    stem=Stem().to(DEVICE);head=Head("fusion").to(DEVICE).eval();head.load_state_dict(ck["fusion"])
    a,b=batch_images(d,[i])
    with torch.autocast(DEVICE,dtype=torch.float16,enabled=DEVICE!="cpu"):
        pts,cls,score,obj=decode(head(stem(a),stem(b)))
    keep=(obj[0]>=.1).cpu().numpy()
    pts=pts[0].cpu().numpy()[keep];cls=cls[0].cpu().numpy()[keep];score=score[0].cpu().numpy()[keep]
    gt=d["pts"][lo:hi];gtclass=d["classes"][lo:hi]
    s=Scores();s.add(gt,gtclass,pts,cls,score)
    refs=Image.open(ROOT/f"optical/images/val/{k}.jpg").convert("RGB").resize((450,450))
    pred=refs.copy();rad=Image.open(ROOT/f"sar/images/val/{k}.jpg").convert("RGB").resize((450,450))
    for image,polys,col in [(refs,gt,"#05e2dc"),(pred,pts,"#ffc441")]:
        draw=ImageDraw.Draw(image)
        for p in polys:
            v=[tuple(x) for x in p*450];draw.line(v+[v[0]],fill=col,width=3)
    montage=Image.new("RGB",(1370,450),"white")
    for j,image in enumerate([refs,rad,pred]):montage.paste(image,(j*460,0))
    montage.save(OUT/"error_example.jpg",quality=95)
    report=s.report()["playground"]
    (OUT/"error_example.json").write_text(json.dumps(dict(scene=str(k),objects=len(gt),all_predictions=len(pts),
        assigned_playground=int((cls==3).sum()),matched=report["tp"]),indent=2))
if __name__=="__main__":main()
