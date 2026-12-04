"""Perturb SAR only, keeping joint validity, detector and thresholds fixed."""
import json
import numpy as np
import torch
from PIL import Image
from metrics import evaluate
from pilot import Detector, boxes
from prepare import DATA, RESULT


@torch.no_grad()
def main():
    model = Detector("gate").eval()
    model.load_state_dict(torch.load("weights/gate.dino.pth", weights_only=True))
    truth = {r["tile"]: r["corners_px"] for r in
             map(json.loads, (DATA/"instructions.jsonl").read_text().splitlines())
             if r["split"] == "test"}
    first, second = truth
    cache = {k: torch.load(DATA/f"{k}.dino.pt", weights_only=True).float() for k in truth}
    preds = {k: [] for k in ("aligned", "swapped", "shifted", "rgb_duplicate")}
    for k, other in ((first, second), (second, first)):
        a, b = cache[k]
        mask = Image.open(DATA/f"{k}_valid.png").convert("L")
        valid = np.asarray(mask.resize((384,384), Image.Resampling.NEAREST))/255
        for name, radar in zip(preds, (b, cache[other][1], b.roll(4, 1), a)):
            score = model(torch.stack((a, radar))).sigmoid().numpy()*valid
            preds[name].extend((k, s, p) for s, p in boxes(score))
    scores = {m: evaluate(truth, p) for m, p in preds.items()}
    (RESULT/"control.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
