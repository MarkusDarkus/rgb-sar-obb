import json
import os
import torch
import numpy as np
from PIL import Image
from transformers import AutoModelForImageTextToText
from prepare import DATA

MODEL=os.getenv("MODEL","HuggingFaceTB/SmolVLM-256M-Instruct")
REV="d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
DINO=os.getenv("DINO")
DEVICE="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def encode(vision,im):
    tiles=[]
    for y in range(0,900,300):
        row=[]
        for x in range(0,900,300):
            patch=im.crop((x,y,x+300,y+300)).resize((512,512))
            row.append(torch.tensor(np.asarray(patch)).permute(2,0,1)/127.5-1)
        pixels=torch.stack(row).to(DEVICE)
        if DINO:
            pixels=torch.nn.functional.interpolate(pixels,size=(448,448),mode="bilinear")
            mean=pixels.new_tensor([.485,.456,.406])[None,:,None,None]
            std=pixels.new_tensor([.229,.224,.225])[None,:,None,None]
            out=vision(((pixels+1)/2-mean)/std,output_hidden_states=True)
            z=torch.cat([torch.nn.functional.layer_norm(a[:,1:],(384,))
                         for a in [out.hidden_states[6],out.last_hidden_state]],-1).cpu()
        else:
            z=vision(pixels).last_hidden_state.cpu()
        tiles.append(torch.cat(list(z.reshape(3,32,32,-1)),1))
    return torch.cat(tiles,0).half()


if __name__=="__main__":
    from transformers import AutoModel
    vision=AutoModel.from_pretrained(DINO).to(DEVICE).eval() if DINO else AutoModelForImageTextToText.from_pretrained(MODEL,revision=REV).model.vision_model.to(DEVICE).eval()
    for line in (DATA/"instructions.jsonl").read_text().splitlines():
        r=json.loads(line)
        pair=torch.stack([encode(vision,Image.open(DATA/r[k])) for k in ("rgb","sar")])
        torch.save(pair,DATA/(r["tile"]+(".dino.pt" if DINO else ".pt")))
        print(DEVICE,r["tile"],pair.shape,flush=True)
