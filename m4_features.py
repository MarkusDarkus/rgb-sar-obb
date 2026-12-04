from transfer import DATA, DINO, DEVICE, AutoModel, encode, Image, torch

ROOT = DATA / "m4/M4-SAR"
CACHE = DATA / "m4_features"


def main():
    CACHE.mkdir(exist_ok=True)
    net = AutoModel.from_pretrained(DINO).to(DEVICE).eval()
    for file in sorted((ROOT/"optical/images/train").glob("*.jpg")):
        pair = [Image.open(ROOT/s/"images/train"/file.name).convert("RGB").resize((900,900))
                for s in ("optical", "sar")]
        torch.save(torch.stack([encode(net, im) for im in pair]), CACHE/(file.stem+".pt"))


if __name__ == "__main__":
    main()
