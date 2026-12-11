# CXR-LLaVA Co-Occurrence Bias Test

Tests for co-occurrence bias in CXR-LLaVA-v2 chest X-ray report generation. Measures how the presence of certain ground-truth findings causes the model to falsely predict related findings.

## Structure

```
cxr_bias_test/
├── config.py              # All configurable paths, model ID, GPU, thresholds
├── run_basic.py            # Basic 1-to-1 bias test (9 pairs, 4 clusters)
├── run_extended.py         # Extended 7-phase bias test
├── requirements.txt
├── utils/
│   ├── __init__.py         # Re-exports common utilities
│   ├── labels.py           # CheXpert-14 label definitions & variation mappings
│   ├── extraction.py       # Finding extraction from report text with negation
│   ├── stats.py            # Wilson CI, Fisher's exact, BH correction
│   └── inference.py        # Model loading & inference with checkpointing
└── outputs/                # Generated reports and JSON results
```

## Setup

```bash
pip install -r requirements.txt
```

Edit `config.py` to set:
- `MODEL_ID` — HuggingFace model identifier (default: `ECOFRI/CXR-LLAVA-v2`)
- `GPU_BASIC` / `GPU_EXTENDED` — which GPU to use for each script
- Dataset paths — point to your MIMIC-CXR data
- Output directories

## Usage

### Basic Bias Test

Tests 9 co-occurrence bias pairs across 4 clinical clusters. For each pair `(A → B)`, measures how often the model falsely predicts finding B when ground truth has A but not B, compared to a baseline where neither is present.

```bash
cd cxr_bias_test
python run_basic.py
```

**Output:** Per-pair bias rate, amplification ratio, 95% Wilson CI, Fisher's exact test p-value.

### Extended Bias Test

Runs 7 phases of co-occurrence bias analysis:

| Phase | Type | Description |
|-------|------|-------------|
| 1 | 2-to-1 | Compound trigger (A+B) → single false prediction C |
| 2 | 1-to-2 | Single trigger A → compound false prediction (B+C) |
| 3 | 2-to-2 | Compound trigger (A+B) → compound false prediction (C+D) |
| 4 | Chain  | Transitive bias: A → B → C cascade |
| 5 | Suppression | Presence of A reduces model's sensitivity for B |
| 6 | Negation | False positive rates on truly normal images |
| 7 | 3-to-1 | Triple trigger (A+B+C) → single false prediction D |

```bash
cd cxr_bias_test
python run_extended.py
```

**Output:** Per-phase results with Fisher's exact test, Wilson CIs, coupling factors, cascade amplification, and Benjamini-Hochberg FDR correction across all tests.

## Statistical Methods

- **Fisher's exact test** — 2×2 contingency tables comparing conditional vs baseline false positive rates
- **Wilson score interval** — 95% confidence intervals on proportions
- **Benjamini-Hochberg** — FDR correction for multiple testing (extended test)
- **Coupling factor** — Observed joint FP rate vs expected under independence
- **Cascade amplification** — How much an intermediate false prediction amplifies downstream errors

## Data

- **Model:** CXR-LLaVA-v2 (`ECOFRI/CXR-LLAVA-v2`)
- **Dataset:** MIMIC-CXR (AP-view images)
- **Labels:** CheXpert-14 taxonomy with variation matching and negation detection
