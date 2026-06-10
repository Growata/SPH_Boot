# SPH-Net — Stock Price Hybrid Neural Network

A PyTorch implementation of **SPH-Net** from the paper
*"SPH-Net: A Co-Attention Hybrid Model for Accurate Stock Price Prediction"*
(arXiv:2509.15414v1), adapted to the intraday OHLCV datasets in `../datasets`.

## Architecture (paper Sec. III)

```
Input window (N steps x F features)
        │
        ▼
┌─────────────────────────────────────────┐
│ 1. Trend Recognition Feature Extractor   │
│    • Patch segmentation        (Eq. 1)   │
│    • Linear high-dim embedding (Eq. 2)   │
│    • Learnable positional enc. (Eq. 3-4) │
│    • ViT transformer encoder   -> H_ViT  │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 2. Deep Time-Series Predictor            │
│    • Multi-head self-attention (Eq. 5-7) │
│    • LayerNorm + FFN + residual(Eq.8-10) │
│    • Fully connected head      (Eq. 11)  │
└─────────────────────────────────────────┘
        │
        ▼
   Next-step close price  ->  MSE / R2  +  up/down direction (P/A/R)
```

## Differences from the paper (and why)

| Paper | This implementation | Reason |
|-------|--------------------|--------|
| 6 features (incl. Adj Close) | 5 features (OHLCV) | Intraday CSVs have no Adj Close |
| Daily data, 8 US stocks | 1-minute Indian stocks (ADAENT, BHAELE, SUZENE) | Uses the provided datasets |
| CRSP paid source | Local CSVs | Uses the provided datasets |

The **architecture, hyperparameters, preprocessing, and metrics are faithful** to
the paper. Exact result tables are not expected to match (different data).

## Hyperparameters (paper Sec. IV-B), in `config.py`

- patch embedding dim = 128, d_model = 128
- Transformer: 4 predictor layers + 2 ViT layers, 8 heads, FFN 256
- Adam, lr = 1e-3, batch = 32, 100 epochs
- 70 / 30 chronological train/test split
- Forward-fill imputation + MinMax normalization (fit on train only)
- ViT patches = 16 (paper's best ablation config)

## Setup

```powershell
cd sph_net
pip install -r requirements.txt
```

For GPU, install the CUDA build of PyTorch from https://pytorch.org. The code
falls back to CPU automatically.

## Usage

```powershell
# all 1-minute datasets, paper defaults (100 epochs)
python main.py

# quick smoke test
python main.py --datasets ADAENT --epochs 3 --no-plots

# pick datasets / tweak hyperparameters
python main.py --datasets SUZENE --window 64 --n-patches 16 --n-heads 4

# include the large 1-second files (slow)
python main.py --include-1second
```

Outputs (metrics CSV + plots) are written to `sph_net/outputs/`.

## Files

| File | Role |
|------|------|
| `config.py`    | Hyperparameters & feature list |
| `data.py`      | CSV load, forward-fill, MinMax, sliding window, DataLoaders |
| `model.py`     | PatchEmbedding, positional encoding, ViT, Transformer predictor, head |
| `train.py`     | Training loop + inference |
| `evaluate.py`  | MSE, R², directional precision/accuracy/recall |
| `visualize.py` | Correlation heatmap, predicted-vs-actual, SMA/EMA plots |
| `main.py`      | CLI runner across datasets |
