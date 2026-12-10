
import argparse
import copy
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

OUT = Path(__file__).parent / "models"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def find_root(p: Path) -> Path:
    """Kaggle zips are often nested (chest_xray/chest_xray/...). Find the folder holding train/ and test/."""
    for c in [p, *p.rglob("*")]:
        if c.is_dir() and (c / "train").is_dir() and (c / "test").is_dir():
            return c
    raise SystemExit(f"No train/ + test/ folders found under {p}")


def patient_id(path: str) -> str:
    """Kaggle names: person12_bacteria_34.jpeg (pneumonia), IM-0115-0001.jpeg / NORMAL2-IM-1427-0001.jpeg (normal)."""
    s = Path(path).stem
    m = re.match(r"(person\d+)_", s)
    if m:
        return "pneu_" + m.group(1)
    m = re.search(r"IM-(\d+)", s)
    if m:
        return "norm_" + m.group(1)
    return s  # unknown pattern: treat each file as its own group


def gradcam(model, x, device):
    """Grad-CAM on layer4[-1]. Returns (cam in [0,1] at 224x224, P(pneumonia))."""
    store = {}
    def fwd(_m, _i, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))
    h = model.layer4[-1].register_forward_hook(fwd)
    model.zero_grad()
    logit = model(x.to(device))[0, 0]
    (logit if logit > 0 else -logit).backward()  # score of the predicted class
    h.remove()
    w = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * store["a"]).sum(1))[0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cv2.resize(cam, (224, 224)), torch.sigmoid(logit).item()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).squeeze(1).cpu()); ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def report(name, p, y, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print(f"{name} @thr={thr:.2f}: acc={accuracy_score(y, pred):.3f} prec={precision_score(y, pred):.3f} "
          f"recall={recall_score(y, pred):.3f} specificity={tn / (tn + fp):.3f} "
          f"f1={f1_score(y, pred):.3f} auc={roc_auc_score(y, p):.3f}")
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir"); ap.add_argument("--kaggle", action="store_true")
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3, help="stop if val AUC does not improve for N epochs")
    ap.add_argument("--num_workers", type=int, default=0, help="keep 0 on Windows")
    ap.add_argument("--max_per_class", type=int, default=0, help="limit images per class for a fast trial run")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if a.kaggle:
        import kagglehub
        a.data_dir = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
    if not a.data_dir:
        raise SystemExit("Provide --data_dir or --kaggle (see header of this file).")
    root = find_root(Path(a.data_dir)); print("Dataset root:", root)

    # No horizontal flip: it swaps the heart side, which never occurs in real chest X-rays.
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    eval_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                  transforms.Normalize(MEAN, STD)])  # must match ImageEngine.tf
    full_train = datasets.ImageFolder(root / "train", train_tf)
    full_eval = datasets.ImageFolder(root / "train", eval_tf)
    test_ds = datasets.ImageFolder(root / "test", eval_tf)
    assert full_train.class_to_idx == {"NORMAL": 0, "PNEUMONIA": 1}, full_train.class_to_idx

    # The official 'val' folder has only 16 images -> carve 10% validation from train,
    # split BY PATIENT so images of one person never sit in both train and val.
    targets = np.array(full_train.targets)
    idx = np.arange(len(targets))
    if a.max_per_class:
        idx = np.concatenate([np.where(targets == c)[0][:a.max_per_class] for c in (0, 1)])
    groups = np.array([patient_id(full_train.samples[i][0]) for i in idx])
    print(f"unique patients/groups in training pool: {len(set(groups))}")
    tr_rel, va_rel = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42).split(idx, groups=groups))
    tr_i, va_i = idx[tr_rel], idx[va_rel]
    train_ds, val_ds = Subset(full_train, tr_i), Subset(full_eval, va_i)
    kw = dict(batch_size=a.batch_size, num_workers=a.num_workers)
    tr_dl, va_dl = DataLoader(train_ds, shuffle=True, **kw), DataLoader(val_ds, **kw)
    te_dl = DataLoader(test_ds, **kw)
    print(f"train={len(tr_i)} val={len(va_i)} test={len(test_ds)}  "
          f"val pneumonia share={targets[va_i].mean():.2f}")

    # ResNet-18 with ImageNet weights (downloads ~45 MB on first use) + new 1-logit head
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(512, 1)
    model.to(device)

    # Pneumonia is ~3x more common than NORMAL -> pos_weight < 1 rebalances the BCE loss
    ytr = targets[tr_i]
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((ytr == 0).sum() / (ytr == 1).sum(), dtype=torch.float32).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best_auc, best_state, bad = -1, None, 0
    for ep in range(1, a.epochs + 1):
        model.train(); t0, run = time.time(), 0.0
        for i, (x, y) in enumerate(tr_dl, 1):
            x, y = x.to(device), y.float().unsqueeze(1).to(device)
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
            run += loss.item()
            if i % 20 == 0: print(f"  epoch {ep} batch {i}/{len(tr_dl)} loss {run / i:.4f}", flush=True)
        sched.step()
        p, y = predict(model, va_dl, device)
        auc = roc_auc_score(y, p)
        print(f"Epoch {ep}/{a.epochs} train_loss={run / len(tr_dl):.4f} val_auc={auc:.4f} "
              f"val_acc={accuracy_score(y, p >= .5):.4f} ({time.time() - t0:.0f}s)")
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= a.patience:
                print(f"Early stop: no val AUC gain for {a.patience} epochs"); break

    model.load_state_dict(best_state)  # restore the best-validation epoch

    # Threshold chosen on VALIDATION only (Youden's J), then applied once to test
    pv, yv = predict(model, va_dl, device)
    fpr, tpr, thr = roc_curve(yv, pv)
    tuned = float(thr[np.argmax(tpr - fpr)])
    print(f"\nValidation-selected threshold: {tuned:.3f}")

    p, y = predict(model, te_dl, device)
    print("\n=== Held-out TEST set ===")
    pred = report("test", p, y, 0.5)
    print("Confusion matrix [[TN FP] [FN TP]] @0.5:\n", confusion_matrix(y, pred))
    pred_t = report("test", p, y, tuned)
    print("Confusion matrix [[TN FP] [FN TP]] @tuned:\n", confusion_matrix(y, pred_t))

    torch.save(best_state, OUT / "pneumonia_resnet.pt")
    (OUT / "pneumonia_threshold.json").write_text(json.dumps({"threshold": tuned, "val_auc": best_auc}))
    print(f"\nSaved {OUT / 'pneumonia_resnet.pt'}")

    # --- verify Grad-CAM on a real test image
    model.eval()
    xi, _ = test_ds[len(test_ds) - 1]
    cam, pp = gradcam(model, xi.unsqueeze(0), device)
    assert cam.shape == (224, 224) and np.isfinite(cam).all() and cam.max() > 0, "Grad-CAM failed"
    img = (xi * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]).clamp(0, 1)
    base = cv2.cvtColor((img.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(str(OUT / "gradcam_check.png"), cv2.addWeighted(base, .55, heat, .45, 0))
    print(f"Grad-CAM OK (P(pneumonia)={pp:.2f}) -> {OUT / 'gradcam_check.png'}")


if __name__ == "__main__":
    main()