"""
Melanom Sınıflandırma - Aşama 1: Model Eğitimi
EfficientNet-B0 + ISIC Dataset + ONNX Export
"""

import os
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_B0_Weights
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─── Konfigürasyon ─────────────────────────────────────────────────────────────
CONFIG = {
    "data_dir":       "data/",          # data/train/melanoma, data/train/benign vb.
    "img_size":       224,
    "batch_size":     32,
    "num_workers":    4,
    "epochs":         30,
    "lr":             1e-4,
    "weight_decay":   1e-5,
    "patience":       7,                # Early stopping
    "num_classes":    2,                # 0=benign, 1=melanoma
    "onnx_path":      "model.onnx",
    "checkpoint_dir": "checkpoints/",
    "device":         "cuda" if torch.cuda.is_available() else "cpu",
}

CLASS_NAMES = ["benign", "melanoma"]

# ─── Veri Dönüşümleri ──────────────────────────────────────────────────────────
def get_transforms(split: str) -> transforms.Compose:
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    size = CONFIG["img_size"]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((size + 20, size + 20)),
            transforms.RandomCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=30),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, shear=10),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ─── WeightedRandomSampler (Sınıf Dengesizliği) ────────────────────────────────
def make_weighted_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
    targets = np.array(dataset.targets)
    class_counts = np.bincount(targets)
    logger.info(f"Sınıf dağılımı: {dict(zip(CLASS_NAMES, class_counts))}")

    class_weights = 1.0 / class_counts
    sample_weights = class_weights[targets]

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


# ─── Model ─────────────────────────────────────────────────────────────────────
def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    # Sınıflandırıcı katmanı değiştir
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


# ─── Eğitim & Doğrulama Döngüsü ───────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="Val  ", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


# ─── ONNX Export ───────────────────────────────────────────────────────────────
def export_onnx(model: nn.Module, path: str, img_size: int, device: str):
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size).to(device)

    torch.onnx.export(
        model,
        dummy,
        path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input":  {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    logger.info(f"ONNX modeli kaydedildi: {path}")

    # Doğrulama
    try:
        import onnx
        onnx_model = onnx.load(path)
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX modeli doğrulandı ✓")
    except ImportError:
        logger.warning("onnx paketi yüklü değil, doğrulama atlandı.")


# ─── Ana Eğitim Fonksiyonu ─────────────────────────────────────────────────────
def main():
    device = CONFIG["device"]
    logger.info(f"Cihaz: {device}")

    # Checkpoint klasörü
    Path(CONFIG["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)

    # Dataset
    train_dir = os.path.join(CONFIG["data_dir"], "train")
    val_dir   = os.path.join(CONFIG["data_dir"], "val")

    train_dataset = datasets.ImageFolder(train_dir, transform=get_transforms("train"))
    val_dataset   = datasets.ImageFolder(val_dir,   transform=get_transforms("val"))

    sampler = make_weighted_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        sampler=sampler,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )

    # Model, kayıp, optimizör
    model = build_model(CONFIG["num_classes"]).to(device)

    # Melanom sınıfı için pozitif ağırlık (imbalance telafisi)
    pos_weight = torch.tensor([
        len(train_dataset) / (2 * np.bincount(train_dataset.targets)[i])
        for i in range(CONFIG["num_classes"])
    ]).to(device)
    criterion = nn.CrossEntropyLoss(weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["epochs"]
    )

    # Eğitim
    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, CONFIG["epochs"] + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        v_loss, v_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)

        logger.info(
            f"Epoch {epoch:3d}/{CONFIG['epochs']} | "
            f"Train Loss: {t_loss:.4f} Acc: {t_acc:.4f} | "
            f"Val Loss: {v_loss:.4f} Acc: {v_acc:.4f}"
        )

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            patience_counter = 0
            ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": v_acc,
                "config": CONFIG,
            }, ckpt_path)
            logger.info(f"  ✓ En iyi model kaydedildi (val_acc={v_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["patience"]:
                logger.info(f"Early stopping tetiklendi (patience={CONFIG['patience']})")
                break

    # En iyi modeli yükle ve ONNX'e export et
    ckpt = torch.load(os.path.join(CONFIG["checkpoint_dir"], "best_model.pth"), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    export_onnx(model, CONFIG["onnx_path"], CONFIG["img_size"], device)

    # Eğitim geçmişini kaydet
    with open("training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"Eğitim tamamlandı. En iyi val_acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
