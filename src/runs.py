import argparse
from pathlib import Path

import torch

from configs import config as cfg
from src.data.dataset import Vocab
from src.model.densenet import DenseNetTransformer
from src.model.hybrid import HybridCNNTransformer

MODELS = {"densenet": DenseNetTransformer, "hybrid": HybridCNNTransformer}

# Settings that decide the model's shape. Restored from the checkpoint, so it still loads after the config changes.
MODEL_KEYS = [
    "D_MODEL", "GROWTH_RATE", "DENSE_LAYERS", "REDUCTION", "ENC_DROPOUT", "ENC_HEADS",
    "ENC_LAYERS", "DEC_HEADS", "DEC_LAYERS", "DEC_DROPOUT", "MAX_LEN",
]


def run_dir(model_name: str, full: bool) -> Path:
    """One folder per model and dataset, so runs don't overwrite each other."""
    return Path(cfg.OUT_DIR) / (f"{model_name}_full" if full else model_name)


def add_run_args(parser: argparse.ArgumentParser, checkpoint=True):
    """--model and --full (which run), plus --checkpoint (which saved model in it) for scripts that load one."""
    parser.add_argument("--model", choices=MODELS, default=cfg.MODEL, help="model (default: %(default)s, from config.py)")
    parser.add_argument(
        "--full", action=argparse.BooleanOptionalAction, default=cfg.FULL, help="the run on the full dataset"
    )
    if checkpoint:
        parser.add_argument("--checkpoint", choices=["best", "last"], default="best", help="which saved model to use")


def load_run(out_dir: Path, model_name: str, checkpoint: str, device):
    """Load a trained model, its vocab and its checkpoint (which holds the mean/std it was trained with)."""
    ckpt = torch.load(Path(out_dir) / f"{checkpoint}.pt", map_location=device)
    for key in MODEL_KEYS:
        if key in ckpt["config"]:
            setattr(cfg, key, ckpt["config"][key])

    # The vocab saved at training time, so token ids match what the model learned
    vocab = Vocab.load(Path(out_dir) / "vocab.txt")
    model = MODELS[model_name](vocab_size=len(vocab), pad_idx=vocab.pad_idx).to(device)
    model.load_state_dict(ckpt["model"])
    return model, vocab, ckpt
