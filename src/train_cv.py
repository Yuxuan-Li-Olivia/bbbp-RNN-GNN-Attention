from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import SmilesSequenceDataset, build_char_vocab, load_bbbp_csv, make_collate_fn
from models import RNNClassifier, SelfAttentionClassifier, SmilesGNNClassifier


@dataclass
class TrainConfig:
    csv_path: str = "BBBP.csv"
    output_dir: str = "outputs"
    model: str = "all"  # rnn | attn | gnn | all
    seed: int = 42
    num_folds: int = 5
    max_len: int = 128
    batch_size: int = 64
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-5
    embed_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 1
    num_heads: int = 4
    ff_dim: int = 256
    dropout: float = 0.2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(name: str, cfg: TrainConfig, vocab_size: int) -> nn.Module:
    if name == "rnn":
        return RNNClassifier(
            vocab_size=vocab_size,
            embed_dim=cfg.embed_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
        )
    if name == "attn":
        return SelfAttentionClassifier(
            vocab_size=vocab_size,
            max_len=cfg.max_len,
            embed_dim=cfg.embed_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            ff_dim=cfg.ff_dim,
            dropout=cfg.dropout,
        )
    if name == "gnn":
        return SmilesGNNClassifier(
            vocab_size=vocab_size,
            embed_dim=cfg.embed_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=max(1, cfg.num_layers),
            dropout=cfg.dropout,
        )
    raise ValueError(f"Unsupported model: {name}")


def make_loaders(
    smiles: List[str],
    labels: List[int],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cfg: TrainConfig,
) -> Tuple[DataLoader, DataLoader, Dict[str, int]]:
    train_smiles = [smiles[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_smiles = [smiles[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]

    # Build vocab on train fold only to avoid data leakage.
    vocab = build_char_vocab(train_smiles)
    collate_fn = make_collate_fn(pad_idx=vocab["<pad>"])

    train_ds = SmilesSequenceDataset(train_smiles, train_labels, vocab=vocab, max_len=cfg.max_len)
    val_ds = SmilesSequenceDataset(val_smiles, val_labels, vocab=vocab, max_len=cfg.max_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader, vocab


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> Tuple[float, List[float], List[float], List[str], List[np.ndarray]]:
    is_train = optimizer is not None
    model.train(is_train)

    losses: List[float] = []
    all_probs: List[float] = []
    all_labels: List[float] = []
    all_smiles: List[str] = []
    all_importance: List[np.ndarray] = []

    for tokens, mask, labels, smiles_batch in loader:
        tokens = tokens.to(device)
        mask = mask.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            if hasattr(model, "attn_pool"):
                logits, token_weights = model(tokens, mask, return_token_importance=True)
            else:
                logits = model(tokens, mask)
                token_weights = None

            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        probs = torch.sigmoid(logits).detach().cpu().numpy().tolist()
        y_true = labels.detach().cpu().numpy().tolist()

        losses.append(float(loss.item()))
        all_probs.extend(probs)
        all_labels.extend(y_true)
        all_smiles.extend(smiles_batch)

        if token_weights is not None:
            weights = token_weights.detach().cpu().numpy()
            for i, smi in enumerate(smiles_batch):
                valid_len = min(len(smi), weights.shape[1])
                all_importance.append(weights[i, :valid_len])

    avg_loss = float(np.mean(losses)) if losses else 0.0
    return avg_loss, all_probs, all_labels, all_smiles, all_importance


def compute_metrics(labels: List[float], probs: List[float]) -> Dict[str, float]:
    y_true = np.array(labels)
    y_prob = np.array(probs)

    # Fallback for degenerate folds where only one class appears.
    if len(np.unique(y_true)) < 2:
        roc_auc = float("nan")
        pr_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))

    return {"roc_auc": roc_auc, "pr_auc": pr_auc}


def save_curve(df: pd.DataFrame, output_path: Path, title: str) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(df["epoch"], df["train_loss"], label="train_loss")
    ax1.plot(df["epoch"], df["val_loss"], label="val_loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(df["epoch"], df["val_roc_auc"], color="tab:green", label="val_roc_auc")
    ax2.plot(df["epoch"], df["val_pr_auc"], color="tab:red", label="val_pr_auc")
    ax2.set_ylabel("Metric")

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="lower right")

    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close(fig)


def extract_top_ngrams(
    smiles_list: List[str],
    probs: List[float],
    token_importance: List[np.ndarray],
    top_k: int = 20,
) -> pd.DataFrame:
    score_map: Dict[str, List[float]] = {}

    for smi, prob, w in zip(smiles_list, probs, token_importance):
        chars = list(smi)
        valid_len = min(len(chars), len(w))
        if valid_len < 2:
            continue
        chars = chars[:valid_len]
        w = w[:valid_len]

        # Focus on positive-confidence examples for key fragment mining.
        scale = max(float(prob), 1e-6)

        for n in (2, 3):
            if valid_len < n:
                continue
            for i in range(valid_len - n + 1):
                frag = "".join(chars[i : i + n])
                frag_score = float(np.mean(w[i : i + n])) * scale
                score_map.setdefault(frag, []).append(frag_score)

    rows = []
    for frag, vals in score_map.items():
        rows.append({"fragment": frag, "importance": float(np.mean(vals)), "count": len(vals)})

    if not rows:
        return pd.DataFrame(columns=["fragment", "importance", "count"])

    out = pd.DataFrame(rows).sort_values(by="importance", ascending=False).head(top_k).reset_index(drop=True)
    return out


def save_attention_example_plot(smiles: str, importance: np.ndarray, output_path: Path) -> None:
    chars = list(smiles)
    n = min(len(chars), len(importance), 64)
    chars = chars[:n]
    weights = importance[:n]

    fig, ax = plt.subplots(figsize=(max(8, n * 0.25), 3.6))
    ax.bar(range(n), weights)
    ax.set_xticks(range(n))
    ax.set_xticklabels(chars, rotation=90)
    ax.set_ylabel("Attention Weight")
    ax.set_xlabel("SMILES Token")
    ax.set_title("Key Tokens from Attention Pooling")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def train_one_fold(
    model_name: str,
    fold_id: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    vocab_size: int,
    output_root: Path,
    device: torch.device,
) -> Dict[str, float]:
    model = build_model(model_name, cfg, vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    fold_dir = output_root / model_name / f"fold_{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    log_rows = []
    best_roc = -1.0
    best_state = None

    for epoch in range(1, cfg.epochs + 1):
        train_loss, _, _, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_probs, val_labels, _, _ = run_epoch(model, val_loader, criterion, device, optimizer=None)

        metrics = compute_metrics(val_labels, val_probs)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_roc_auc": metrics["roc_auc"],
            "val_pr_auc": metrics["pr_auc"],
        }
        log_rows.append(row)

        if not np.isnan(metrics["roc_auc"]) and metrics["roc_auc"] > best_roc:
            best_roc = metrics["roc_auc"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(fold_dir / "train_log.csv", index=False)
    save_curve(log_df, fold_dir / "training_curve.png", f"{model_name.upper()} Fold {fold_id}")

    if best_state is not None:
        model.load_state_dict(best_state)

    val_loss, val_probs, val_labels, val_smiles, val_importance = run_epoch(
        model, val_loader, criterion, device, optimizer=None
    )
    final_metrics = compute_metrics(val_labels, val_probs)
    final_metrics["val_loss"] = val_loss

    result_json = {
        "fold": fold_id,
        "model": model_name,
        **final_metrics,
    }
    with open(fold_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)

    if model_name == "attn" and val_importance:
        best_idx = int(np.argmax(val_probs))
        ngram_df = extract_top_ngrams(val_smiles, val_probs, val_importance, top_k=20)
        ngram_df.to_csv(fold_dir / "top_fragments.csv", index=False)
        save_attention_example_plot(
            smiles=val_smiles[best_idx],
            importance=val_importance[best_idx],
            output_path=fold_dir / "attention_example.png",
        )

    return final_metrics


def summarize_results(metrics_rows: List[Dict[str, float]], output_root: Path) -> None:
    df = pd.DataFrame(metrics_rows)
    df.to_csv(output_root / "cv_metrics_all.csv", index=False)

    summary_rows = []
    for model_name, g in df.groupby("model"):
        summary_rows.append(
            {
                "model": model_name,
                "roc_auc_mean": g["roc_auc"].mean(),
                "roc_auc_std": g["roc_auc"].std(ddof=1),
                "pr_auc_mean": g["pr_auc"].mean(),
                "pr_auc_std": g["pr_auc"].std(ddof=1),
                "val_loss_mean": g["val_loss"].mean(),
                "val_loss_std": g["val_loss"].std(ddof=1),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(by="roc_auc_mean", ascending=False)
    summary_df.to_csv(output_root / "cv_summary.csv", index=False)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="BBBP 5-fold training for RNN/Attention/GNN models.")
    parser.add_argument("--csv_path", type=str, default="BBBP.csv")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--model", type=str, default="all", choices=["rnn", "attn", "gnn", "all"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--ff_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)

    args = parser.parse_args()
    return TrainConfig(**vars(args))


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)

    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smiles, labels = load_bbbp_csv(cfg.csv_path)

    models_to_run = ["rnn", "attn", "gnn"] if cfg.model == "all" else [cfg.model]

    skf = StratifiedKFold(n_splits=cfg.num_folds, shuffle=True, random_state=cfg.seed)
    all_metrics: List[Dict[str, float]] = []

    for model_name in models_to_run:
        for fold, (train_idx, val_idx) in enumerate(skf.split(smiles, labels), start=1):
            train_loader, val_loader, vocab = make_loaders(smiles, labels, train_idx, val_idx, cfg)
            metrics = train_one_fold(
                model_name=model_name,
                fold_id=fold,
                train_loader=train_loader,
                val_loader=val_loader,
                cfg=cfg,
                vocab_size=len(vocab),
                output_root=out_root,
                device=device,
            )
            all_metrics.append({"model": model_name, "fold": fold, **metrics})
            tqdm.write(
                f"[{model_name}] fold={fold} roc_auc={metrics['roc_auc']:.4f} "
                f"pr_auc={metrics['pr_auc']:.4f} val_loss={metrics['val_loss']:.4f}"
            )

    summarize_results(all_metrics, out_root)


if __name__ == "__main__":
    main()
