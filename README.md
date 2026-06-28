# Neuro-Temporal-VQA Trial

**Longitudinal MRI-Based Alzheimer's Progression Modeling using OASIS-3**

A research-stage prototype that validates the full deep-learning pipeline of the
proposed **Neuro-Temporal-VQA** architecture on **OASIS-3**, before scaling up to ADNI.

The entire prototype lives in a single notebook:

```
Neuro_Temporal_VQA_OASIS3_Trial.ipynb
```

---

## Architecture (trial version: `NeuroTemporalLite`)

1. **Siamese ViT-3D Encoder** — a shared 3D Vision Transformer applied to both the
   baseline (`T0`) and follow-up (`Tn`) MRI. Conv3D patch embedding
   (`patch=16` → `6×6×6 = 216` visual tokens), `embed_dim=192`, depth `4`,
   `6` heads, MLP ratio `4`, dropout `0.1`.
2. **Difference Attention Module (DAM)** — the core novelty. A **subtraction stream**
   (`δ = Fn − F0` → projection MLP) and a **cross-attention stream**
   (query=`F0`, key/value=`Fn`) are combined with a **learnable gated fusion** to
   produce longitudinal *difference representation* tokens.
3. **Missingness-aware clinical encoder** — encodes `[clinical values ‖ missingness mask]`
   so missing measurements are never blindly imputed as real values.
4. **Fusion + binary classifier** — average-pools the DAM tokens, concatenates the
   clinical embedding, and outputs a single progression-risk logit.

---

## Setting `DATA_ROOT`

Open the **Configuration** cell (Section 1) and edit:

```python
DATA_ROOT: str = r"D:/Neuro Temporal VQA/Dataset/OASIS"
```

The notebook auto-detects the dataset format under `DATA_ROOT`.

### Expected dataset structures

**1. Simple NPZ format**

```
Dataset/OASIS/
    train.npz
    test.npz
```

NPZ keys are **inferred automatically** (not hardcoded). The notebook searches for:

| field    | accepted keys |
|----------|---------------|
| images   | `images, image, imgs, x, X, volumes, mri, data` |
| labels   | `labels, label, y, target, diagnosis, dx` |
| subjects | `subjects, subject, ids, patient_ids` |
| visits   | `visits, visit, time, session` |
| clinical | `age, sex/gender, educ/education, mmse, cdr` |

**2. Raw OASIS-3 NIfTI format**

```
Dataset/OASIS/
    OAS3xxxx/ses-dxxxx/anat/*.nii.gz
    ...
```

`.nii` / `.nii.gz` files are scanned recursively; subject ID and session are inferred
from the folder/filename. A **clinical CSV merge placeholder** (Section 3) is provided
so you can later join the official OASIS-3 clinical CSVs by subject/session.

**3. Synthetic fallback (smoke test only)**

If no data is found, the notebook generates synthetic MRI-like volumes and prints a
clear banner that the results are **not real research data**.

---

## Running

### Quick mode (smoke test — run this first)

Keep the default in the Configuration cell:

```python
QUICK_RUN = True   # 2 epochs, <= 24 longitudinal pairs
```

Run the notebook **top-to-bottom**. This verifies the entire pipeline
(discovery → preprocessing → model → training → evaluation → figures → reports).

### Full mode

Once quick mode finishes with no errors, set:

```python
QUICK_RUN = False  # 50 epochs, full dataset
```

and rerun the notebook top-to-bottom.

---

## Outputs

Everything is written under `neuro_temporal_oasis_outputs/`:

```
neuro_temporal_oasis_outputs/
    figures/                 # discovery, dataset, training, ROC, confusion, DAM (dpi=300 PNG)
    checkpoints/best_model.pt
    reports/trial_clinical_reports.csv
    training_history.csv
    validation_predictions_and_reports.csv
    run_summary.json
```

---

## Environment

- Python 3, PyTorch (with **AMP** mixed precision via `torch.amp`)
- Light stack: `torch`, `nibabel`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`
- CUDA GPU recommended (tested for an RTX 5090-class card). Memory-safe defaults
  cap PyTorch to ~70% of GPU memory; `batch_size=1`, gradient accumulation,
  gradient clipping, and `num_workers=0` (Windows-compatible) are used.
- Runs on CPU as well (the smoke test does not require a GPU).

```bash
# pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install nibabel numpy pandas scikit-learn matplotlib
```

---

## Limitations of this OASIS-3 trial vs. the planned ADNI version

This notebook is **only the OASIS-3 trial prototype**. It deliberately does **not**
implement LLaMA or full Clinical VQA yet — it validates the core deep-learning pipeline.

The full ADNI version will add:

- **APOE4** genotype, **PET biomarkers**, **ADAS13**, **FAQ**, **MOCA**, **NPI**
- **Atlas-guided interpretability** (region-level attribution beyond DAM token activation)
- **Clinical VQA with LLaMA / LoRA** for natural-language longitudinal reasoning
- Full **Grad-CAM**-style 3D attribution (the current DAM activation map is a lightweight
  token-norm visualization, **not** full Grad-CAM)

> ⚠️ All outputs are **research-stage** and **not** a clinical diagnosis.
