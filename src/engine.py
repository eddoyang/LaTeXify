import time
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from configs import config as cfg

"""
------------------------------------------------------------------------
TRAINING LOOP
------------------------------------------------------------------------
"""

def run_epoch(model, loader, loss_fn, device, optimizer=None, clip=cfg.GRAD_CLIP, on_decode=None):
    """One pass over loader; trains if optimizer is given, otherwise evaluates.

    on_decode(preds, labels), if given, is called with each evaluated batch's greedy predictions and true labels."""
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens, correct_tokens, correct_seqs, num_seqs = 0.0, 0, 0, 0, 0
    # Mixed precision on CUDA GPUs that support it; bfloat16 needs no gradient scaler
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast = partial(torch.autocast, "cuda", dtype=torch.bfloat16, enabled=use_amp)
    data_time, decode_time = 0.0, 0.0
    start = batch_end = time.perf_counter()

    with torch.set_grad_enabled(training):
        for images, image_mask, labels in tqdm(loader, leave=False):
            data_time += time.perf_counter() - batch_end  # time spent waiting on the DataLoader
            images, image_mask, labels = images.to(device), image_mask.to(device), labels.to(device)
            # Teacher forcing: feed <bos> y1 ... yn, predict y1 ... yn <eos>
            tgt_in, tgt_out = labels[:, :-1], labels[:, 1:]

            with autocast():
                logits = model(images, image_mask, tgt_in)  # (B, L, vocab)
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()

            not_pad = tgt_out != loss_fn.ignore_index
            hits = (logits.argmax(-1) == tgt_out) & not_pad
            n = not_pad.sum().item()
            total_loss += loss.item() * n
            total_tokens += n
            correct_tokens += hits.sum().item()
            num_seqs += labels.size(0)

            if not training:
                # Free-running: the model reads back its own tokens, so one early mistake carries through.
                decode_start = time.perf_counter()
                with autocast():
                    preds = model.greedy_decode(images, image_mask, max_len=labels.size(1) - 1)
                decode_time += time.perf_counter() - decode_start
                if on_decode is not None:
                    on_decode(preds, labels)
                width = max(preds.size(1), labels.size(1))
                preds = F.pad(preds, (0, width - preds.size(1)), value=loss_fn.ignore_index)
                padded_labels = F.pad(labels, (0, width - labels.size(1)), value=loss_fn.ignore_index)
                correct_seqs += (preds == padded_labels).all(1).sum().item()

            batch_end = time.perf_counter()

    metrics = {"loss": total_loss / total_tokens, "token_acc": correct_tokens / total_tokens}
    metrics["time"], metrics["data_time"] = time.perf_counter() - start, data_time
    if not training:
        metrics["exp_rate"] = correct_seqs / num_seqs
        metrics["decode_time"] = decode_time
    return metrics
