"""Rank oriented proposals against an arbitrary English phrase with CLIP."""
import argparse, os, json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from transformers import AutoModel,CLIPModel,CLIPProcessor
os.environ.setdefault("DINO","facebook/dinov2-small")
from encode import encode,DEVICE,DINO
from pilot import Detector,boxes


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rgb",required=True)
    ap.add_argument("--sar",required=True)
    ap.add_argument("--query",required=True)
    ap.add_argument("--top",type=int,default=5)
    ap.add_argument("--weights",default="weights/gate.dino.pth")
    ap.add_argument("--output",default="data/search")
    args=ap.parse_args()
    if args.top<1 or not args.query.strip():
        ap.error("expected nonempty query and positive top")
    rgb,sar=[Image.open(p).convert("RGB") for p in (args.rgb,args.sar)]
    if rgb.size!=sar.size or rgb.size!=(900,900):
        ap.error("expected co-registered, normalized 900 x 900 PNG images")
    vision=AutoModel.from_pretrained(DINO).to(DEVICE).eval()
    pair=torch.stack([encode(vision,im) for im in [rgb,sar]]).float()
    net=Detector("gate")
    net.load_state_dict(torch.load(args.weights,weights_only=True,map_location="cpu"))
    prob=net(pair).sigmoid().numpy()
    valid=Image.fromarray(np.asarray(rgb).any(-1)).resize((384,384),Image.Resampling.NEAREST)
    found=list(boxes(prob*np.asarray(valid)))
    name=os.getenv("CLIP","openai/clip-vit-base-patch32")
    clip=CLIPModel.from_pretrained(name).to(DEVICE).eval()
    processor=CLIPProcessor.from_pretrained(name,use_fast=False)
    ranked=[]
    for i in range(0,len(found),12):
        batch=found[i:i+12]
        crops=[]
        for score,p in batch:
            x,y=np.mean(p,axis=0)
            radius=max(12,np.ptp(p,axis=0).max()*.65)
            crops.append(rgb.crop((x-radius,y-radius,x+radius,y+radius)))
        inputs=processor(text=[args.query],images=crops,return_tensors="pt",truncation=True).to(DEVICE)
        out=clip(**inputs)
        similarities=(out.image_embeds@out.text_embeds.T).flatten().tolist()
        ranked.extend(dict(cosine=c,objectness=s,corners_px=p) for c,(s,p) in zip(similarities,batch))
    ranked.sort(key=lambda r:-r["cosine"])
    draw=ImageDraw.Draw(rgb)
    for i,r in enumerate(ranked[:args.top],1):
        poly=list(map(tuple,r["corners_px"]))
        draw.line(poly+[poly[0]],fill="#ffcf42",width=3)
        draw.text(poly[0],str(i),font_size=19,stroke_width=2,stroke_fill="black")
    dest=Path(args.output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    rgb.save(dest.with_suffix(".jpg"),quality=92)
    dest.with_suffix(".json").write_text(json.dumps(dict(query=args.query,proposals=len(found),
        candidates=ranked[:args.top]),indent=2))
    print(len(found),"proposals; scores are similarities, not probabilities.")


if __name__=="__main__":
    main()
