# SOFTS — Multivariate Time Series Forecasting (Extended Version with DINOv3 Decoder & Weighted Flood Loss)

This repository is forked from [Secilia-Cxy/SOFTS](https://github.com/Secilia-Cxy/SOFTS) (NeurIPS 2024) and extended with **two specialized branches** for the Hanoi urban flood forecasting task, using the `softs_flood_hanoi_50streets_multivariate.csv` dataset (59,184 hourly records × 56 variables: 6 meteorological variables + 50 streets represented by `flood_*`).

---

## 1. Git Branch Structure (`git branch`)

| Branch | Description | Main Changes |
| :--- | :--- | :--- |
| `main` | **Original SOFTS** codebase + general `README.MD` documentation | Preserves the original SOFTS architecture (`STAR` Encoder + `Linear` Decoder, `MSELoss`). |
| `dinov3-decoder` | Replaces the SOFTS **Decoder** with a **DINOv3 ViT Decoder** | Replaces `nn.Linear` with `DINOv3Decoder` (`models/SOFTS.py`), adds `Dataset_HanoiFlood` (`data_provider/`), and includes the example script `scripts/long_term_forecast/HanoiFlood/SOFTS_DINOv3.sh`. |
| `weighted-loss` | Trains the model using **Weighted Flood Loss** to address extreme class/data imbalance | Adds `WeightedFloodLoss` (`utils/losses.py`), updates `exp/exp_long_term_forecasting.py` and `exp/exp_custom.py` with flood-specific metrics (Flood-only MSE/MAE, Precision/Recall/F1/CSI), adds `Dataset_HanoiFlood`, and includes the example script `scripts/long_term_forecast/HanoiFlood/SOFTS_WeightedLoss.sh`. |

To view the available branches:

```powershell
git branch -a
```

---

## 2. Environment Requirements & Installation

- Python >= 3.10, PyTorch (CUDA-enabled GPU recommended)
- `numpy`, `pandas`, `scikit-learn`
- `transformers >= 4.57.0` *(required for the `dinov3-decoder` branch; provides `DINOv3ViTModel` / `DINOv3ViTConfig`)*

Quick installation of the required libraries:

```powershell
pip install torch numpy pandas scikit-learn "transformers>=4.57.0"
```

> **Note:** The code in the `dinov3-decoder` branch automatically sets `USE_TF=0` before importing `transformers` to prevent TensorFlow from being initialized, which could otherwise slow down PyTorch execution.

---

## 3. Hanoi Dataset (`HanoiFlood`) and Important Configuration Settings

The dataset file is located in the parent directory: `..\softs_flood_hanoi_50streets_multivariate.csv` (i.e., `C:\CDTTNT\softs_flood_hanoi_50streets_multivariate.csv`).

- **Input/output dimensionality:** `56` variables (`--enc_in 56 --dec_in 56 --c_out 56`), consisting of:
  - 6 weather variables: `rain_mm`, `temperature_c`, `humidity_pct`, `pressure_hpa`, `wind_speed_kmh`, `weather_code`.
  - 50 flood-depth channels (cm): `flood_*`.
- **Flood-data distribution characteristics:**
  - **99.983%** of the values in the `flood_*` columns are `0.0 cm`; only **0.017%** correspond to actual flood events (with a maximum depth of `80.0 cm`).
  - Flood events are concentrated in the rainy seasons of 2018–2019 (training data), 2022 (training data), 2023, and 2024.
- **Why `Dataset_HanoiFlood` (`--data HanoiFlood`) was introduced:**
  1. Supports the `time` timestamp column instead of requiring the `date` column, as in the original `Dataset_Custom`.
  2. Uses default split ratios of `--train_ratio 0.75 --val_ratio 0.13` (the remaining 12% is used for testing). This allows the **validation** set to include the 2023 rainy season and the **test** set to include the 2024 rainy season. With the original 70/10/20 split, the validation set would contain zero hours with flooding.
  3. Uses `flood_scale_mode=shared` (default: `--flood_norm_factor 10.0`) for normalization: the 6 weather variables are normalized using `StandardScaler`, while all 50 flood columns are divided by the same factor of `10.0` (`10 cm -> 1.0`, `40 cm -> 4.0`). This helps prevent noise amplification on streets with few flood events in the training set.
  4. **`--use_norm 0` is recommended** when running `HanoiFlood`. Input sequences specified by `seq_len` often contain only zeros in the flood channels. The default RevIN setting (`--use_norm 1`) may divide/multiply by a standard deviation close to `sqrt(1e-5) ≈ 0.00316`, suppressing the flood-forecasting signal.

---

## 4. Running Branch 1: `dinov3-decoder`

### Step 1: Switch to the `dinov3-decoder` branch

```powershell
git checkout dinov3-decoder
```

### Step 2: Decoder Replacement Mechanism

In `models/SOFTS.py`, the layer `self.projection = nn.Linear(d_model, pred_len)` has been replaced with `DINOv3Decoder(configs)`:

- Projects the output representations from the `STAR` Encoder (`[B, C_total, d_model]`) into the `dinov3_hidden_size` space.
- Adds a `[CLS]` token and DINOv3-specific `register_tokens` (4 tokens by default).
- Computes **Axial RoPE** (`get_patches_center_coordinates` + `inv_freq`) for all `C_total` variable tokens. RoPE is not applied to the `[CLS]` token or register tokens.
- Passes the tokens through `d_layers` `DINOv3ViTLayer` blocks (Pre-LayerNorm, RoPE Attention, LayerScale, DropPath, and GELU or SwiGLU MLP), followed by a final `LayerNorm`.
- Combines the global information from `[CLS]` with each variable token and projects the result to `pred_len`.

### Step 3: Run the Model on the Hanoi Dataset

Run the following command in Windows PowerShell from the `C:\CDTTNT\Train` directory:

```powershell
python -u run.py `
  --task_name long_term_forecast `
  --is_training 1 `
  --root_path .. `
  --data_path softs_flood_hanoi_50streets_multivariate.csv `
  --model_id HanoiFlood_DINOv3_96_24 `
  --model SOFTS `
  --data HanoiFlood `
  --features M `
  --seq_len 96 `
  --label_len 48 `
  --pred_len 24 `
  --e_layers 2 `
  --d_layers 2 `
  --enc_in 56 `
  --dec_in 56 `
  --c_out 56 `
  --d_model 256 `
  --d_core 128 `
  --d_ff 512 `
  --dinov3_hidden_size 256 `
  --dinov3_heads 8 `
  --dinov3_register_tokens 4 `
  --use_norm 0 `
  --batch_size 32 `
  --learning_rate 0.0003 `
  --train_epochs 10 `
  --patience 3 `
  --lradj cosine `
  --des DINOv3_Decoder `
  --save_model
```

*(On Linux or Git Bash, you can run the script directly: `sh scripts/long_term_forecast/HanoiFlood/SOFTS_DINOv3.sh`.)*

#### `DINOv3Decoder`-Specific Parameters

- `--d_layers`: Number of `DINOv3ViTLayer` blocks in the decoder (default: `2`).
- `--dinov3_hidden_size`: DINOv3 hidden dimension (`0` = use the same dimension as `d_model`). Note that `head_dim = hidden_size // dinov3_heads` must be divisible by `4` for compatibility with DINOv3 RoPE.
- `--dinov3_heads`: Number of DINOv3 attention heads (default: `8`).
- `--dinov3_register_tokens`: Number of register tokens (default: `4`).
- `--dinov3_use_gated_mlp`: Enables a SwiGLU MLP instead of a GELU MLP.
- `--dinov3_drop_path`: Stochastic Depth rate (default: `0.0`).
- `--dinov3_pretrained`: Optional local path or Hugging Face ID for loading pretrained `DINOv3ViTModel` weights. Add `--freeze_dinov3` if you want to freeze the backbone.

---

## 5. Running Branch 2: `weighted-loss`

### Step 1: Switch to the `weighted-loss` branch

```powershell
git checkout weighted-loss
```

### Step 2: `WeightedFloodLoss` Mechanism (`utils/losses.py`)

This loss function is specifically designed for sparse flood data, where approximately `99.98%` of the values are zero:

1. **Conversion back to physical units (cm):** The loss function automatically reverses normalization using the training set's `scaler.mean_` and `scaler.scale_` so that Hanoi-specific flood-warning thresholds can be applied correctly. Flood-severity weights are applied only to the 50 `flood_*` channels; the 6 weather channels retain a weight of `1.0`.
2. **Flood-severity weighting (`--weight_mode tier`, default):**
   - `y = 0 cm`: `w_zero = 1.0`
   - `0 < y < 10 cm` (minor flooding): `w_light = 5.0`
   - `10 <= y < 25 cm` (warning level): `w_warning = 15.0`
   - `25 <= y < 40 cm` (severe flooding): `w_severe = 30.0`
   - `y >= 40 cm` (dangerous level): `w_extreme = 50.0`

   *(In addition to `tier`, the loss supports `linear`, `exp`, and `binary` weighting modes.)*
3. **Flood-channel weighting (`--flood_channel_weight 2.0`):** Applies an additional weight to all 50 `flood_*` columns relative to the weather channels.
4. **Asymmetric penalty for underprediction (`--underpred_penalty 1.5`):** Applies a stronger penalty when flooding occurs (`y_cm > 0`) and the model predicts a value lower than the actual target (`pred < target`).
5. **Additional evaluation metrics during testing:** In addition to global `mse` and `mae`, the system reports `weighted_loss`, `flood_only_mse_cm2`, and `flood_only_mae_cm` (calculated only at locations and timestamps where flooding actually occurs, `y_cm > 0`), as well as **Precision / Recall / F1 / CSI** at thresholds of `>= 5 cm` and `>= 10 cm`.

### Step 3: Run the Model on the Hanoi Dataset

Run the following command in Windows PowerShell from the `C:\CDTTNT\Train` directory:

```powershell
python -u run.py `
  --task_name long_term_forecast `
  --is_training 1 `
  --root_path .. `
  --data_path softs_flood_hanoi_50streets_multivariate.csv `
  --model_id HanoiFlood_WeightedLoss_96_24 `
  --model SOFTS `
  --data HanoiFlood `
  --features M `
  --seq_len 96 `
  --label_len 48 `
  --pred_len 24 `
  --e_layers 2 `
  --enc_in 56 `
  --dec_in 56 `
  --c_out 56 `
  --d_model 256 `
  --d_core 128 `
  --d_ff 512 `
  --use_norm 0 `
  --loss WeightedMSE `
  --weight_mode tier `
  --w_zero 1.0 `
  --w_light 5.0 `
  --w_warning 15.0 `
  --w_severe 30.0 `
  --w_extreme 50.0 `
  --flood_channel_weight 2.0 `
  --underpred_penalty 1.5 `
  --batch_size 32 `
  --learning_rate 0.0003 `
  --train_epochs 10 `
  --patience 3 `
  --lradj cosine `
  --des WeightedFloodLoss `
  --save_model
```

*(On Linux or Git Bash, you can run the script directly: `sh scripts/long_term_forecast/HanoiFlood/SOFTS_WeightedLoss.sh`.)*

#### Loss Function Parameters

- `--loss`: `WeightedMSE` (default), `WeightedL1`, `WeightedHuber`, or `MSE`, `MAE`, `Huber` (for baseline comparison).
- `--weight_mode`: `tier` | `linear` | `exp` | `binary`.
- `--w_zero`, `--w_light`, `--w_warning`, `--w_severe`, `--w_extreme`: Weights assigned to each flood-depth threshold (cm).
- `--weight_alpha`: Slope/exponent coefficient used with `--weight_mode linear` or `exp`.
- `--flood_channel_weight`: Additional weighting factor applied to the `flood_*` channels.
- `--underpred_penalty`: Additional penalty coefficient for underprediction during flood events.
- `--huber_delta`: Delta parameter used by `WeightedHuber` / `Huber`.

---

## 6. Reproducing Results or Using a Custom Evaluation Workflow

- To save the `checkpoint.pth` file under `./checkpoints/<setting>/`, add the **`--save_model`** flag to the `run.py` command. By default, the original SOFTS implementation deletes the checkpoint directory after training if `--save_model` is not specified.
- To evaluate using a previously saved checkpoint only, set `--is_training 0` and use the same architecture parameters, `--model_id`, and `--des`.
- To run the original SOFTS benchmark datasets (ETTh1, ETTm1, Weather, ECL, Traffic, etc.), refer to the scripts in `scripts/long_term_forecast/`.

---

## References (Original SOFTS)

```bibtex
@article{han2024softs,
  title={SOFTS: Efficient Multivariate Time Series Forecasting with Series-Core Fusion},
  author={Han, Lu and Chen, Xu-Yang and Ye, Han-Jia and Zhan, De-Chuan},
  journal={arXiv preprint arXiv:2404.14197},
  year={2024}
}
```
