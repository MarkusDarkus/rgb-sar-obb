"""Learn class-agnostic geometry on M4-SAR. Hold out entire filename blocks."""
import json
import torch
from centers import Centers, targets, decode, objective
from m4_features import CACHE
from prepare import DATA, RESULT
from metrics import evaluate


def split():
    rows = {}
    for line in (DATA/"m4_instructions.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows.setdefault(row["tile"], []).extend(row["corners_900"])
    assert len(rows) == 96
    blocks = {"train": [3,4,5,6], "val": [2], "test": [0,1,7]}
    groups = {s: [k for i,k in enumerate(sorted(rows)) if i//12 in b]
              for s,b in blocks.items()}
    return rows, groups


def main():
    torch.set_num_threads(6)
    rows, groups = split()
    # Keep test images off the training path.
    def load(k):
        return torch.load(CACHE/f"{k}.pt", weights_only=True)
    cache = {k: (load(k),targets(rows[k])) for k in groups["train"]+groups["val"]}
    report = {"groups":groups}
    for mode in ("gate","rgb"):
        torch.manual_seed(42)
        model = Centers(mode)
        opt = torch.optim.AdamW(model.parameters(),lr=0.0005)
        history = []
        path = DATA/f"m4_{mode}.pth"
        for epoch in range(16):
            for j in torch.randperm(len(groups["train"])):
                x,y = cache[groups["train"][j]]
                opt.zero_grad()
                objective(model(x.float()),y).backward()
                opt.step()
            with torch.no_grad():
                history.append(sum(float(objective(model(cache[k][0].float()),cache[k][1]))
                                   for k in groups["val"])/len(groups["val"]))
            if history[-1] == min(history):
                torch.save(model.state_dict(),path)
            print(mode,epoch,history[-1],flush=True)
        model.load_state_dict(torch.load(path,weights_only=True))
        truth = {k: rows[k] for k in groups["test"]}
        with torch.no_grad():
            pred = [(k,s,p) for k in truth for s,p in decode(model(load(k).float()))]
        (DATA/f"m4_{mode}.json").write_text(json.dumps(pred))
        report[mode] = dict(val_loss=history,geometry50=evaluate(truth,pred),
                            geometry75=evaluate(truth,pred,.75))
        (RESULT/"m4_fit.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
