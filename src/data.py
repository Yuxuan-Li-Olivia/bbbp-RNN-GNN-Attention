from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def load_bbbp_csv(csv_path: str) -> Tuple[List[str], List[int]]:
    """Load BBBP CSV and return cleaned smiles and integer labels."""
    df = pd.read_csv(csv_path).dropna(subset=["smiles", "p_np"])
    df = df[df["smiles"].astype(str).str.len() > 0].copy()
    df["p_np"] = pd.to_numeric(df["p_np"], errors="coerce")
    df = df.dropna(subset=["p_np"])
    df["p_np"] = df["p_np"].astype(int)

    smiles = df["smiles"].astype(str).tolist()
    labels = df["p_np"].tolist()
    return smiles, labels


def build_char_vocab(smiles_list: Sequence[str]) -> Dict[str, int]:
    """Build char-level vocabulary from training split only (to avoid leakage)."""
    chars = sorted({ch for smiles in smiles_list for ch in smiles})
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for i, ch in enumerate(chars, start=2):
        vocab[ch] = i
    return vocab


def encode_smiles(smiles: str, vocab: Dict[str, int], max_len: int) -> torch.Tensor:
    encoded = [vocab.get(ch, vocab[UNK_TOKEN]) for ch in smiles[:max_len]]
    return torch.tensor(encoded, dtype=torch.long)


class SmilesSequenceDataset(Dataset):
    def __init__(
        self,
        smiles: Sequence[str],
        labels: Sequence[int],
        vocab: Dict[str, int],
        max_len: int = 128,
    ) -> None:
        self.smiles = list(smiles)
        self.labels = [float(x) for x in labels]
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int):
        raw_smiles = self.smiles[idx][: self.max_len]
        seq = encode_smiles(raw_smiles, self.vocab, self.max_len)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return seq, label, raw_smiles


def make_collate_fn(pad_idx: int = 0) -> Callable:
    def collate_fn(batch):
        seqs, labels, raw_smiles = zip(*batch)
        padded = pad_sequence(list(seqs), batch_first=True, padding_value=pad_idx)
        mask = padded.ne(pad_idx)  # True for valid tokens
        labels_tensor = torch.stack(labels)
        return padded, mask, labels_tensor, list(raw_smiles)

    return collate_fn
