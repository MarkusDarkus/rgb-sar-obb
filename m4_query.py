"""Rank each held-out scene's proposals for all six independent CLIP prompts."""
import json
import os
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from transfer import NAMES, DEVICE
from m4_features import ROOT
from m4_train import split
from prepare import DATA, RESULT
from metrics import evaluate


@torch.no_grad()
def main():
    _, groups = split()
    test = groups["test"]
    truth = {c:{} for c in NAMES}
    for r in map(json.loads,(DATA/"m4_instructions.jsonl").read_text().splitlines()):
        if r["tile"] in test:
            truth[r["query"][11:-1]][r["tile"]] = r["corners_900"]
    name = os.getenv("CLIP","openai/clip-vit-base-patch32")
    net = CLIPModel.from_pretrained(name).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(name,use_fast=False)
    prompts = ["an overhead image of a "+c for c in NAMES]
    report = {}
    for mode in ("gate","rgb"):
        preds = json.loads((DATA/f"m4_{mode}.json").read_text())
        ranked = {c:[] for c in NAMES}
        for k in test:
            rgb = Image.open(ROOT/f"optical/images/train/{k}.jpg").convert("RGB").resize((900,900))
            points = [p for tile,s,p in preds if tile==k]
            for i in range(0,len(points),16):
                batch = points[i:i+16]
                crops = []
                for p in batch:
                    x,y = np.mean(p,axis=0)
                    radius = max(12,np.ptp(p,axis=0).max()*.65)
                    crops.append(rgb.crop((x-radius,y-radius,x+radius,y+radius)))
                inp = proc(text=prompts,images=crops,padding=True,return_tensors="pt").to(DEVICE)
                for p,vec in zip(batch,net(**inp).logits_per_image.tolist()):
                    for c,s in zip(NAMES,vec):
                        ranked[c].append((k,s,p))
        report[mode] = {c:evaluate(truth[c],ranked[c]) for c in NAMES}
        (RESULT/"m4_queries.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
