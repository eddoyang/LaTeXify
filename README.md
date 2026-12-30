# LaTeXify

Turn handwritten math into LaTeX. LaTeXify reads an image (or a raw pen-stroke InkML file) of a handwritten expression and predicts the LaTeX that typesets it.

It's an image-to-sequence model built from scratch in PyTorch: a CNN encoder reads the image, and a Transformer decoder writes the LaTeX one token at a time while attending over the image features. The design follows [CoMER](https://arxiv.org/abs/2207.04410) (ECCV 2022). Models are trained on Google's [MathWriting](https://arxiv.org/abs/2404.10690) dataset of about 230k human-written expressions.

## Models

Two encoders share the same decoder, so the comparison isolates one question: **does adding self-attention to the encoder help?**

| | `densenet` (baseline) | `hybrid` |
|---|---|---|
| Encoder | DenseNet-B → 1×1 projection → 2D sinusoidal positional encoding | Same, followed by a 3-layer Transformer encoder |
| Decoder | 3-layer Transformer decoder (causal self-attention, then cross-attention over image features) | Same |

- **DenseNet backbone.** Three dense blocks (16 bottleneck layers each, growth rate 24) downsample the image 16×.
- **Positional encoding.** The 2D sinusoidal encoding splits `d_model` between the y and x axes and counts positions over unpadded pixels only, so padding doesn't shift coordinates.
- **Tokenizer.** LaTeX is split into `\commands`, escaped symbols, and single characters, giving a vocabulary of about 200 tokens.
- **Training.** Label-smoothed cross-entropy, AdamW with plateau LR decay, gradient clipping, and random rescaling (0.7–1.4×) as augmentation. Hyperparameters came from a small random search on the mini dataset.

## Results

![Training curves](results/training_curves.png)

Each model was trained on a 4k-image subset ("mini") for 50 epochs and on the full dataset for 10 epochs. Exact match and error counts use greedy decoding.

**Validation set, final epoch**

| Model | Data | Exact match | Token accuracy | Valid loss |
|---|---|---|---|---|
| DenseNet | full | **65.9%** | **96.9%** | **0.977** |
| Hybrid | full | 63.5% | 96.6% | 0.989 |
| DenseNet | mini | 28.9% | 88.4% | 1.305 |
| Hybrid | mini | 28.8% | 88.1% | 1.319 |

**Test set, checkpoint with the lowest validation loss**

| Model | Data | Exact match | ≤1 error | ≤2 errors | Token error rate | Token accuracy |
|---|---|---|---|---|---|---|
| DenseNet | full | 53.5% | 70.8% | 79.7% | 8.1% | 95.9% |
| Hybrid | full | **54.3%** | **72.4%** | **81.3%** | **7.6%** | **96.0%** |
| DenseNet | mini | 13.0% | 24.0% | 33.5% | 31.2% | 84.3% |
| Hybrid | mini | 12.8% | 23.9% | 34.4% | 29.3% | 84.0% |

The test sets have 7,644 images (full) and 1,000 images (mini). They weren't used for training or for picking checkpoints. *≤1* and *≤2 errors* also count predictions that are one or two token edits off.

*Exact match* counts an expression as correct only if every token is right. *Token accuracy* is teacher-forced, meaning each token is predicted from the correct previous tokens.

**Takeaways**

- **Data matters most.** Training on the full dataset roughly quadruples test exact match (13% → 54%), and does it in a fifth of the epochs.
- **The Transformer encoder helped only slightly.** The two encoders are nearly tied on mini. On the full test set the hybrid is ahead by just under 1 point (54.3% vs 53.5%), a small gain for three extra attention layers.
- **The full-data runs were likely still improving.** Validation scores were trending up through epoch 9 of 10 (about 9–10 GPU-hours per run), so longer training might improve both.

Per-epoch numbers for every run are in [results/training_history.csv](results/training_history.csv).

## Project structure

```
configs/config.py      all hyperparameters, paths, seeding, device selection
src/data/parser.py     MathWriting InkML → rendered PNG + LaTeX label
src/data/dataset.py    tokenizer, vocab, dataset, padding/masking collate
src/model/encoder.py   DenseNet backbone, 2D positional encoding, both encoders
src/model/decoder.py   Transformer decoder with greedy decoding
src/model/densenet.py  baseline model
src/model/hybrid.py    hybrid CNN-Transformer model
src/engine.py          one training/validation epoch (mixed precision, greedy-decode ExpRate)
src/runs.py            model registry, run folders, checkpoint loading, shared CLI flags
scripts/train.py       train a model (with resume support)
scripts/evaluate.py    ExpRate, ExpRate ≤1/≤2 and token error rate on a split
scripts/predict.py     LaTeX from images or InkML files
scripts/plot_curves.py plot loss/accuracy/ExpRate for one or more runs
notebooks/colab_suite.ipynb  train, evaluate or predict on a Colab GPU, with checkpoints on Google Drive
```

The reported runs were trained on Colab with [notebooks/colab_suite.ipynb](notebooks/colab_suite.ipynb). It clones this repo, copies the rendered dataset zips from Drive, and calls the same scripts as above.

## Usage

### Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training runs on CUDA, Apple Silicon (MPS), or CPU, chosen automatically.

### Data

Download [MathWriting](https://github.com/google-research/google-research/tree/master/mathwriting) and render its InkML files to images:

```bash
# Full dataset
python -m src.data.parser --input path/to/mathwriting-2024 --output data/mathwriting_full

# Or the 4k/1k/1k "mini" subset used above (same seed reproduces it exactly)
python -m src.data.parser --input path/to/mathwriting-2024 --output data/mini_mathwriting \
    --sample train=4000 valid=1000 test=1000
```

Each split becomes a folder of `<id>.png` / `<id>.txt` pairs.

### Train

```bash
python -m scripts.train --model densenet          # mini subset
python -m scripts.train --model hybrid --full     # full dataset
```

Other settings are in [configs/config.py](configs/config.py). Each run saves `best.pt`, `last.pt`, `vocab.txt`, and `history.csv` to `checkpoints/<model>[_full]/`. Set `RESUME = True` to continue an interrupted run.

### Evaluate

```bash
python -m scripts.evaluate --model densenet --full --split test --examples 5
```

This reports exact match, match within 1 or 2 token edits, and token error rate, and saves them as JSON next to the checkpoint.

### Predict

```bash
python -m scripts.predict --model densenet --full equation.png strokes.inkml
```

Images should be dark ink on a light background. InkML files are rendered the same way as the training data.

### Plot

```bash
python -m scripts.plot_curves DenseNet=checkpoints/densenet_full Hybrid=checkpoints/hybrid_full
```
