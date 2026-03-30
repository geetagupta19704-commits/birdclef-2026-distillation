"""
BirdCLEF+ 2026 - Knowledge Distillation Training Pipeline
==========================================================
Target: Kaggle GPU T4x2, 9-hour time limit
Task: Identify 234 bird species from 5-second audio clips
Metric: Macro-averaged ROC-AUC

Approach:
  Phase 1: Pre-extract Perch v2 ONNX embeddings (1536-dim) from all training audio
  Phase 2: Train EfficientNetV2-B0 student on mel-spectrograms with distillation loss
"""

import os
import gc
import math
import random
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import timm
import librosa
import soundfile as sf
import onnxruntime as ort

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CFG = {
    # Paths (adjust for Kaggle)
    "competition_dir": "/kaggle/input/birdclef-2026",
    "perch_onnx_path": "/kaggle/input/perch-v2-onnx/perch_v2.onnx",
    "embedding_dir": "/kaggle/working/embeddings",
    "output_dir": "/kaggle/working",
    # Audio
    "sr": 32000,
    "duration": 5,  # seconds
    "n_fft": 2048,
    "hop_length": 512,
    "n_mels": 128,
    "f_min": 20,
    "f_max": 16000,
    # Model
    "backbone": "tf_efficientnetv2_b0",
    "embedding_dim": 1536,  # Perch v2 embedding dimension
    "num_classes": 234,
    "pretrained": True,
    # Training
    "epochs": 30,
    "batch_size": 64,
    "lr": 1e-3,
    "min_lr": 1e-6,
    "weight_decay": 1e-4,
    "warmup_epochs": 2,
    # Distillation
    "distill_weight": 0.5,  # weight for distillation loss vs classification loss
    # Data
    "n_folds": 5,
    "train_folds": [0, 1, 2, 3],
    "val_folds": [4],
    "num_workers": 2,
    "seed": 42,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(CFG["seed"])


# ---------------------------------------------------------------------------
# Phase 1: Extract Perch v2 ONNX embeddings
# ---------------------------------------------------------------------------
def load_audio_chunk(filepath: str, sr: int, duration: int, offset: float = 0.0):
    """Load a fixed-duration chunk of audio."""
    audio, _ = librosa.load(filepath, sr=sr, offset=offset, duration=duration)
    # Pad if shorter than expected
    target_len = sr * duration
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)), mode="constant")
    return audio[:target_len].astype(np.float32)


def extract_perch_embeddings(cfg: dict):
    """Extract Perch v2 embeddings for all training audio and save as .npy files."""
    emb_dir = Path(cfg["embedding_dir"])
    emb_dir.mkdir(parents=True, exist_ok=True)

    train_meta = pd.read_csv(os.path.join(cfg["competition_dir"], "train_metadata.csv"))
    audio_dir = os.path.join(cfg["competition_dir"], "train_audio")

    # Check if embeddings already exist
    existing = set(os.listdir(emb_dir)) if emb_dir.exists() else set()
    if len(existing) >= len(train_meta):
        print(f"Embeddings already extracted ({len(existing)} files). Skipping.")
        return

    print(f"Loading Perch v2 ONNX model from {cfg['perch_onnx_path']}")
    sess = ort.InferenceSession(
        cfg["perch_onnx_path"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    input_name = sess.get_inputs()[0].name
    perch_sr = 32000  # Perch expects 32kHz

    print(f"Extracting embeddings for {len(train_meta)} files...")
    for idx, row in train_meta.iterrows():
        filename = row["filename"]
        stem = Path(filename).stem
        out_path = emb_dir / f"{stem}.npy"

        if out_path.exists():
            continue

        filepath = os.path.join(audio_dir, filename)
        try:
            audio = load_audio_chunk(filepath, sr=perch_sr, duration=cfg["duration"])
            # Perch expects shape (1, num_samples) or (batch, num_samples)
            audio_input = audio.reshape(1, -1)
            outputs = sess.run(None, {input_name: audio_input})
            embedding = outputs[0].squeeze()  # (1536,)
            np.save(out_path, embedding)
        except Exception as e:
            print(f"  Error processing {filename}: {e}")
            # Save zeros as fallback
            np.save(out_path, np.zeros(cfg["embedding_dim"], dtype=np.float32))

        if (idx + 1) % 1000 == 0:
            print(f"  Processed {idx + 1}/{len(train_meta)}")

    del sess
    gc.collect()
    print("Embedding extraction complete.")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class BirdCLEFDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: dict, label2idx: dict, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.label2idx = label2idx
        self.is_train = is_train
        self.sr = cfg["sr"]
        self.duration = cfg["duration"]
        self.audio_dir = os.path.join(cfg["competition_dir"], "train_audio")
        self.emb_dir = Path(cfg["embedding_dir"])
        self.num_classes = cfg["num_classes"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filename = row["filename"]
        label = row["primary_label"]

        # Load audio
        filepath = os.path.join(self.audio_dir, filename)
        try:
            audio = load_audio_chunk(filepath, self.sr, self.duration)
        except Exception:
            audio = np.zeros(self.sr * self.duration, dtype=np.float32)

        # Time-domain augmentations (training only)
        if self.is_train:
            audio = self._augment_audio(audio)

        # Compute mel-spectrogram
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sr,
            n_fft=self.cfg["n_fft"],
            hop_length=self.cfg["hop_length"],
            n_mels=self.cfg["n_mels"],
            fmin=self.cfg["f_min"],
            fmax=self.cfg["f_max"],
            power=2.0,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        # Normalize to [0, 1]
        mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
        # Stack to 3 channels for pretrained backbone
        mel_tensor = torch.from_numpy(mel_db).float().unsqueeze(0)  # (1, n_mels, time)
        mel_tensor = mel_tensor.expand(3, -1, -1)  # (3, n_mels, time)

        # Classification target (one-hot)
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        if label in self.label2idx:
            target[self.label2idx[label]] = 1.0

        # Load Perch embedding for distillation
        stem = Path(filename).stem
        emb_path = self.emb_dir / f"{stem}.npy"
        if emb_path.exists():
            embedding = np.load(emb_path)
        else:
            embedding = np.zeros(self.cfg["embedding_dim"], dtype=np.float32)
        embedding = torch.from_numpy(embedding).float()

        return mel_tensor, target, embedding

    def _augment_audio(self, audio: np.ndarray) -> np.ndarray:
        # Random gain
        if random.random() < 0.5:
            gain = random.uniform(0.7, 1.3)
            audio = audio * gain

        # Additive Gaussian noise
        if random.random() < 0.3:
            noise = np.random.randn(len(audio)).astype(np.float32)
            snr_db = random.uniform(15, 30)
            sig_power = np.mean(audio ** 2) + 1e-8
            noise_power = sig_power / (10 ** (snr_db / 10))
            audio = audio + noise * np.sqrt(noise_power)

        # Random time shift
        if random.random() < 0.3:
            shift = random.randint(-self.sr, self.sr)
            audio = np.roll(audio, shift)

        return audio


# ---------------------------------------------------------------------------
# Model: EfficientNetV2-B0 Student with Distillation Head
# ---------------------------------------------------------------------------
class BirdCLEFStudent(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.backbone = timm.create_model(
            cfg["backbone"],
            pretrained=cfg["pretrained"],
            in_chans=3,
            num_classes=0,  # remove classifier, get features
            global_pool="",
        )
        # Get feature dimension from backbone
        with torch.no_grad():
            dummy = torch.randn(1, 3, cfg["n_mels"], 313)  # ~5s at hop=512
            feats = self.backbone(dummy)
            feat_dim = feats.shape[1]  # channel dimension

        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feat_dim, cfg["num_classes"]),
        )

        # Distillation head: 1x1 conv projects backbone features to Perch embedding space
        self.distill_proj = nn.Sequential(
            nn.Conv2d(feat_dim, cfg["embedding_dim"], kernel_size=1, bias=False),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        feats = self.backbone(x)  # (B, C, H, W)

        # Classification path
        pooled = self.global_pool(feats).flatten(1)  # (B, C)
        logits = self.classifier(pooled)  # (B, num_classes)

        # Distillation path: project to Perch embedding space
        emb = self.distill_proj(feats).flatten(1)  # (B, 1536)
        emb = F.normalize(emb, dim=-1)  # L2 normalize

        return logits, emb


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
class DistillationLoss(nn.Module):
    def __init__(self, distill_weight: float = 0.5):
        super().__init__()
        self.distill_weight = distill_weight
        self.cls_loss = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets, student_emb, teacher_emb):
        # Classification loss
        l_cls = self.cls_loss(logits, targets)
        # Distillation loss: cosine embedding loss
        teacher_emb = F.normalize(teacher_emb, dim=-1)
        l_distill = 1.0 - F.cosine_similarity(student_emb, teacher_emb, dim=-1).mean()
        # Combined
        loss = (1 - self.distill_weight) * l_cls + self.distill_weight * l_distill
        return loss, l_cls.item(), l_distill.item()


# ---------------------------------------------------------------------------
# Scheduler: Cosine with warmup
# ---------------------------------------------------------------------------
def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr=1e-6):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(min_lr / optimizer.defaults["lr"], 0.5 * (1 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler):
    model.train()
    total_loss, total_cls, total_dist = 0.0, 0.0, 0.0
    for batch_idx, (mels, targets, embeddings) in enumerate(loader):
        mels = mels.to(DEVICE)
        targets = targets.to(DEVICE)
        embeddings = embeddings.to(DEVICE)

        optimizer.zero_grad()
        with autocast(device_type="cuda"):
            logits, student_emb = model(mels)
            loss, cls_loss, dist_loss = criterion(logits, targets, student_emb, embeddings)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        total_cls += cls_loss
        total_dist += dist_loss

        if (batch_idx + 1) % 100 == 0:
            print(
                f"  batch {batch_idx + 1}/{len(loader)} | "
                f"loss={loss.item():.4f} cls={cls_loss:.4f} dist={dist_loss:.4f}"
            )

    n = len(loader)
    return total_loss / n, total_cls / n, total_dist / n


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for mels, targets, embeddings in loader:
        mels = mels.to(DEVICE)
        targets = targets.to(DEVICE)
        embeddings = embeddings.to(DEVICE)

        with autocast(device_type="cuda"):
            logits, student_emb = model(mels)
            loss, _, _ = criterion(logits, targets, student_emb, embeddings)

        total_loss += loss.item()
        all_preds.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # Macro-averaged ROC-AUC
    from sklearn.metrics import roc_auc_score
    try:
        # Only compute AUC for classes with positive examples
        valid_cols = all_targets.sum(axis=0) > 0
        auc = roc_auc_score(
            all_targets[:, valid_cols],
            all_preds[:, valid_cols],
            average="macro",
        )
    except ValueError:
        auc = 0.0

    return total_loss / len(loader), auc


def run_training(cfg: dict):
    print("=" * 60)
    print("BirdCLEF+ 2026 - Knowledge Distillation Training")
    print("=" * 60)

    # --- Load metadata and create folds ---
    train_meta = pd.read_csv(os.path.join(cfg["competition_dir"], "train_metadata.csv"))
    species = sorted(train_meta["primary_label"].unique())
    label2idx = {s: i for i, s in enumerate(species)}
    idx2label = {i: s for s, i in label2idx.items()}

    assert len(species) == cfg["num_classes"], (
        f"Expected {cfg['num_classes']} species, found {len(species)}"
    )

    # Stratified k-fold
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=cfg["seed"])
    train_meta["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(train_meta, train_meta["primary_label"])):
        train_meta.loc[val_idx, "fold"] = fold

    train_df = train_meta[train_meta["fold"].isin(cfg["train_folds"])].reset_index(drop=True)
    val_df = train_meta[train_meta["fold"].isin(cfg["val_folds"])].reset_index(drop=True)
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Species: {len(species)}")

    # --- Save label mapping ---
    label_map_path = os.path.join(cfg["output_dir"], "label2idx.npy")
    np.save(label_map_path, label2idx)
    print(f"Saved label mapping to {label_map_path}")

    # --- Datasets & loaders ---
    train_ds = BirdCLEFDataset(train_df, cfg, label2idx, is_train=True)
    val_ds = BirdCLEFDataset(val_df, cfg, label2idx, is_train=False)

    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"] * 2, shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=True,
    )

    # --- Model ---
    model = BirdCLEFStudent(cfg).to(DEVICE)
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs via DataParallel")
        model = nn.DataParallel(model)

    # --- Optimizer, scheduler, loss ---
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
    )
    total_steps = len(train_loader) * cfg["epochs"]
    warmup_steps = len(train_loader) * cfg["warmup_epochs"]
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, cfg["min_lr"])
    criterion = DistillationLoss(distill_weight=cfg["distill_weight"])
    scaler = GradScaler()

    # --- Training loop ---
    best_auc = 0.0
    best_path = os.path.join(cfg["output_dir"], "best_model.pth")

    for epoch in range(cfg["epochs"]):
        print(f"\n--- Epoch {epoch + 1}/{cfg['epochs']} ---")
        train_loss, cls_loss, dist_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
        )
        val_loss, val_auc = validate(model, val_loader, criterion)

        print(
            f"Train loss={train_loss:.4f} (cls={cls_loss:.4f}, dist={dist_loss:.4f}) | "
            f"Val loss={val_loss:.4f} | Val AUC={val_auc:.4f}"
        )

        if val_auc > best_auc:
            best_auc = val_auc
            state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save(state, best_path)
            print(f"  -> New best AUC: {best_auc:.4f}, saved to {best_path}")

    # --- Save final model and config ---
    final_path = os.path.join(cfg["output_dir"], "final_model.pth")
    state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save(state, final_path)

    # Save config for inference
    import json
    config_path = os.path.join(cfg["output_dir"], "train_config.json")
    serializable_cfg = {k: v for k, v in cfg.items()}
    with open(config_path, "w") as f:
        json.dump(serializable_cfg, f, indent=2)

    print(f"\nTraining complete. Best Val AUC: {best_auc:.4f}")
    print(f"Models saved to {cfg['output_dir']}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Phase 1: Extract Perch embeddings
    print("PHASE 1: Extracting Perch v2 embeddings...")
    extract_perch_embeddings(CFG)

    # Phase 2: Train student model
    print("\nPHASE 2: Training student model with distillation...")
    run_training(CFG)
