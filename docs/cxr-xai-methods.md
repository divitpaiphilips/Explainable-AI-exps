# XAI Methods for CXR-LLaVA v2 — Technical Reference

<br>

<table>
<tr><td><b>Model</b></td><td><code>ECOFRI/CXR-LLAVA-v2</code> — Vision-Language Model (VLM) with a CLIP-style ViT vision encoder (<code>conv1</code> → 24 transformer blocks → LN), a linear <code>mm_projector</code>, and a LLaMA-2 language backbone</td></tr>
<tr><td><b>Label Space</b></td><td>CheXpert 14 pathologies, extracted from free-text reports via regex matching against 80+ synonym variations with a 60-char negation window</td></tr>
<tr><td><b>Image Input</b></td><td>Grayscale CXR → 512×512 → normalized to [-1, 1] → ViT <code>conv1</code> produces a 32×32 patch grid (16px patches → 1,024 patch tokens)</td></tr>
</table>

<br>

---

<br>

# Table of Contents

1. [Visual Explainability — Fused Multi-Signal Heatmaps](#1-visual-explainability--fused-multi-signal-heatmaps)
2. [Textual Explainability — Azure OpenAI Agent](#2-textual-explainability--azure-openai-agent)
3. [Bias Audit — Finding Co-Occurrence Bias Testing](#3-bias-audit--finding-co-occurrence-bias-testing)
4. [Confidence Scoring — Contrastive NLL Probe + Platt Calibration](#4-confidence-scoring--contrastive-nll-probe--platt-calibration)
5. [Shared Components](#5-shared-components)

<br>

---

<br>

# 1. Visual Explainability — Fused Multi-Signal Heatmaps

> **Source:** `experiments/cxr/multi-signal-fusion/revised-four-signal-run/counterfactualfinetune1.py`
>
> **Purpose:** Generates a **per-finding saliency heatmap** answering _"Where on this X-ray did the model look to detect this finding?"_ by fusing four independent attribution signals into one robust map.

<br>

## 1.1 Overview of the Four Signals

| # | Signal | Family | Question It Answers |
|:-:|--------|--------|---------------------|
| 1 | RISE++ (dense random masks) | Perturbation | _What happens to the finding score when this region is removed?_ |
| 2 | Per-Patch Counterfactual | Perturbation | _Same, but at individual patch granularity_ |
| 3 | SmoothGrad Grad-CAM | Gradient | _How sensitive is the finding score to each patch?_ |
| 4 | ViT Attention Rollout | Attention | _Where did the vision encoder attend across all layers?_ |

<br>

## 1.2 Signal Details

### Signals 1 & 2 — Embedding-Space Counterfactual (RISE++ & Per-Patch)

Perturbation-based methods operating **in the ViT's embedding space** (post-`conv1`), not pixel space. Skipping re-computation of `conv1` for every mask gives a large speedup.

<br>

**Process:**

> **Step 1** — Pre-compute `conv1` output for the original image (`base_conv`, shape `1×D_vit×32×32`) and for an all-black image (`zero_conv`).
>
> **Step 2** — Generate **2,000 random binary masks** at 14×14 low resolution, upsampled to the 32×32 patch grid (Bernoulli p=0.5, random roll jitter to prevent lattice artifacts).
>
> **Step 3** — For each batch of 4 masks:
> - Interpolate between `base_conv` and `zero_conv` in embedding space (masked patches get the black-image embedding)
> - Run through the full ViT transformer
> - Project through `mm_projector` to LLM space
> - Compute **cosine similarity** against the finding's text embedding
>
> **Step 4 (RISE++)** — Accumulate the global mean cosine-similarity _drop_ weighted by the inverse mask → 32×32 saliency map.
>
> **Step 5 (Per-Patch)** — Track cosine-similarity drop at the individual patch level → 32×32 patch-level map.
>
> **Step 6 (Blend)** — `0.55 × per_patch + 0.45 × RISE`

<br>

> [!NOTE]
> **Text direction vector:** The scoring target comes from `model.llama.embed_tokens` — the LLaMA token embeddings for the finding name (e.g., "cardiomegaly") are averaged into a single direction vector in the shared LLM embedding space. All perturbation scoring is cosine similarity in this space.

<br>

### Signal 3 — SmoothGrad Grad-CAM

> **Step 1** — Run Grad-CAM **30 times** (N=30). First sample is clean; samples 2–30 add Gaussian noise (σ=0.15) to the input image before `conv1`.
>
> **Step 2** — Each Grad-CAM pass:
> - Enable gradients on the inputs to the **last 4 ViT transformer blocks**
> - Forward: ViT → `mm_projector` → mean projected feature → cosine similarity with finding's text embedding → **backpropagate**
> - Standard Grad-CAM: channel-wise average of gradients as weights, applied to patch activations, then ReLU → 32×32 map
>
> **Step 3** — Average all 30 CAMs per finding. SmoothGrad averaging dramatically reduces gradient noise.

<br>

### Signal 4 — ViT Attention Rollout

> **Class-agnostic** — produces the same spatial map for all findings.
>
> **Step 1** — Forward pass through all ViT transformer blocks, collecting attention weight matrices (`need_weights=True, average_attn_weights=True`).
>
> **Step 2** — For each layer:
> - Discard bottom 10% of attention values (set to 0), re-normalize rows
> - Add residual: `A_layer = 0.5 × A_layer + 0.5 × I`
> - Multiply into running product: `rollout = A_layer × rollout`
>
> **Step 3** — Extract CLS→patch attention (row 0, columns 1..P) → 32×32 spatial map.

<br>

## 1.3 Fusion Formula

```
fused = α × (std-weighted additive average) + (1 − α) × (element-wise product)
```

| Component | α = 0.6 | Behavior |
|-----------|---------|----------|
| **Additive term** | Dominant | Each signal weighted by its std-dev; preserves **recall** |
| **Multiplicative term** | Secondary | Element-wise product of all signals; acts as **intersection** — only regions agreed upon by all signals survive |

Attention rollout acts as a **spatial sharpening mask** via the multiplicative term.

<br>

## 1.4 Post-Processing Pipeline

| Step | Parameter | Purpose |
|------|-----------|---------|
| Bilinear upsample | 32×32 → original size | Match image resolution |
| Percentile clipping | 82nd – 99.5th | Remove background noise |
| Power-law sharpening | γ = 2.0 | Suppress low-activation pixels |
| Gaussian blur | σ = 2.5 | Smooth edges |
| CXR border masking | 6% padding zeroed | Remove edge artifacts |
| Color overlay | Jet colormap, α = 0.6 | Blend with original CXR |

<br>

## 1.5 Output

**Per finding:** One **PNG image** — the original X-ray with the heatmap overlay blended on top.

<br>

---

<br>

# 2. Textual Explainability — Azure OpenAI Agent

> **Source:** `Competency/xAIagent4/agent/` (FastAPI backend + Streamlit frontend)
>
> **Purpose:** Generates **natural-language clinical explanations** of the model's predictions and heatmaps, powered by Azure OpenAI. Three explanation modes + interactive chat.

<br>

## 2.1 Architecture

```
FastAPI Service (api_service.py)
    │
    ├── /run ────────► PipelineRunner (CXR-LLaVA v2 in-process, model stays loaded)
    │
    ├── /explain ────► Azure OpenAI GPT-5.1 (text)      ──► Structured explanation
    ├── /explain/visual ► Azure OpenAI GPT-4o (vision)   ──► Vision-grounded explanation
    ├── /explain/summary ► Template + Azure OpenAI       ──► Full analysis document
    │
    └── /chat/message ► Azure OpenAI GPT-5.1 (multi-turn) ──► Conversational Q&A
```

Each endpoint makes **exactly one LLM call** with a fully constructed prompt (no RAG, no multi-step chain). Falls back to deterministic template-based explanations if Azure is unavailable.

<br>

## 2.2 Explanation Modes

### Mode 1 — Text-Based Heatmap Explanation (`/explain`)

**LLM:** GPT-5.1 · **Temperature:** 0.2

| Context Sent to LLM | Source |
|---|---|
| Finding name + detection status | Findings extraction from report |
| XAI method metadata (name, description, how-to-read) | `knowledge_base.py` — hardcoded per method |
| Heatmap spatial statistics | `analyze_heatmap_spatial()` on raw numpy: mean/max activation, active area %, peak quadrant, spatial distribution, anatomical region |
| Population statistics | `population_stats.json`: prevalence %, metrics, expected heatmap patterns, co-findings — curated from CheXpert/MIMIC-CXR/NIH |
| AI radiology report | Generated report (truncated to 1,500 chars) |

**Output →** Structured markdown: activation pattern, anatomical validation (✅/⚠️), normal comparison, population context.

<br>

### Mode 2 — Visual Explanation (`/explain/visual`)

**LLM:** GPT-4o (vision) · **Temperature:** 0.3

Everything from Mode 1, **plus two base64 images** (`detail: "high"`):
1. Original chest X-ray
2. Heatmap overlay PNG

**System prompt** enforces a strict 5-section structure:
> _Where to Look_ → _Key Indicators_ → _What the Heatmap Shows_ → _Report Correlation_ → _Normal vs. This Patient_

**Output →** Radiologist-friendly narrative connecting the visual heatmap evidence to the written report.

<br>

### Mode 3 — Full Analysis Summary (`/explain/summary`)

Comprehensive markdown document covering:
- All detected findings with positive context
- True negative analysis for all 13 non-detected CheXpert labels
- Population statistics and comparison tables

<br>

### Interactive Chat (`/chat/message`)

**LLM:** GPT-5.1 · **Temperature:** 0.3 · **History:** Last 20 messages per session

**Context injected into the system message:**

> - Full AI radiology report
> - Detected findings list
> - Analysis summary (image name, XAI methods, heatmap count)
> - Available heatmaps per method
> - XAI method reference (all methods)
> - Population statistics for every finding (positive + negative context)
> - Clinical descriptions for all 14 CheXpert labels

<br>

## 2.3 Requirements

| Requirement | Details |
|---|---|
| **Azure OpenAI API** | GPT-5.1 (text), GPT-4o (vision). Env vars: `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` |
| **Pipeline outputs** | Report text (string), findings list, heatmap numpy arrays + PNGs |
| **Reference data** | `population_stats.json` (static file) |
| **Model internals** | **None needed** — this module is purely a consumer of pipeline outputs |

<br>

---

<br>

# 3. Bias Audit — Finding Co-Occurrence Bias Testing

> **Source:** `xainewtest/biastest1/biastest.py` (basic) · `xainewtest/biastestextended/biastestextended.py` (extended)
>
> **Purpose:** Measures whether the model **falsely hallucinates findings** due to learned co-occurrence patterns in training data.

<br>

> [!IMPORTANT]
> This tests **finding-level co-occurrence bias**, not demographic bias. Core question: _When GT has finding A but not B, how often does the model falsely predict B — and is this elevated vs. when A is also absent?_

<br>

## 3.1 Basic Bias Test (`biastest1`)

**9 pre-defined 1→1 pairs** across 4 clinical clusters:

| Cluster | Trigger → False Prediction | Amplification |
|---------|---------------------------|:-------------:|
| **A: Cardiac** | Edema → Cardiomegaly | 2.2× |
| | Pleural Effusion → Edema | 8.4× |
| | Edema → Pleural Effusion | 1.9× |
| **B: Infectious** | Pneumonia → Consolidation | 2.1× |
| | Lung Opacity → Pneumonia | 2.5× |
| **C: Atelectasis** | Pleural Effusion → Atelectasis | 1.6× |
| | Atelectasis → Pleural Effusion | 1.5× |
| **D: Opacity/Edema** | Lung Opacity → Edema | 6.5× |
| | Edema → Lung Opacity | 1.2× |

<br>

**Methodology:**

> **1. Image Selection** — 288 AP-view images per conditional group (GT has A, lacks B) + 288 per baseline (GT lacks both). Pre-selected in `bias_test_images.json`. ~5,184 total.
>
> **2. Inference** — `model.write_radiologic_report()` per image (temp=0.2, top_p=0.9) → extract findings via regex+negation.
>
> **3. Metrics:**
> ```
> Bias Rate     = P(model falsely predicts B | GT has A, GT lacks B)
> Baseline      = P(model falsely predicts B | GT lacks both A and B)
> Amplification = Bias Rate / Baseline
> ```
>
> **4. Statistics** — Fisher's exact test per pair, Wilson score 95% CI.

<br>

## 3.2 Extended Bias Test (`biastestextended`)

**7 phases** testing higher-order co-occurrence patterns with stronger statistical rigor:

<br>

| Phase | Pattern | Tests | Stats |
|:-----:|---------|-------|-------|
| **1** | **(A+B) → C** | Do two GT findings jointly cause a false third? | Fisher's exact + interaction test (compound vs best single-trigger) |
| **2** | **A → (B+C)** | Does one trigger cause a _joint_ false prediction of two? | Fisher's exact + coupling factor: `P_observed / (P(B) × P(C))` |
| **3** | **(A+B) → (C+D)** | Compound trigger → compound false prediction | Fisher's exact |
| **4** | **A → B → C** | Transitive/cascade bias | Cascade amplification: `P(C\|A,pred_B) / P(C\|A,¬pred_B)` + NIE fraction |
| **5** | **A suppresses B** | Presence of A _reduces_ TPR for B | `suppression_ratio = (TPR_alone − TPR_with_A) / TPR_alone` · Severity: mild <20%, moderate 20–40%, severe >40% |
| **6** | **"No Finding" → FP** | False positives on truly normal images | Binomial test against GT prevalence as null |
| **7** | **(A+B+C) → D** | Clinical triads triggering a false fourth | Fisher's exact |

<br>

**Key improvements over basic:**

| Feature | Basic | Extended |
|---------|:-----:|:--------:|
| Multiple testing correction | None | Benjamini-Hochberg FDR |
| Image sampling | Static 288/group | Dynamic stratified balanced (50/group target, 15 min) |
| Test combinations | 9 | 226+ |
| Total images | ~5,184 | ~10,177 |
| Higher-order patterns | No | Yes (compound, chain, suppression, negation) |

<br>

## 3.3 Requirements & Output

| Requirement | Details |
|---|---|
| **Model** | CXR-LLaVA v2 on GPU — black-box `write_radiologic_report()` |
| **Data** | MIMIC-CXR AP-view images + GT reports from `mimic_cxr_aug_train.csv` |
| **Compute** | ~5K–10K inferences. **Runs completely offline** |

**Outputs:**
- `bias_results_{timestamp}.txt` / `.json` — per-pair tables with rates, CIs, p-values
- `extended_bias_report_{timestamp}.txt` / `.json` — 7-section report with per-phase tables

> [!NOTE]
> **Downstream usage:** These results are consumed by the **Confidence Scoring** module — bias rates, p-values, suppression ratios, and negation FP rates are packaged into `finding_calibration.json` as priors for real-time confidence adjustment.

<br>

---

<br>

# 4. Confidence Scoring — Contrastive NLL Probe + Platt Calibration

> **Source:** `xainewtest/plattscaledconfidence/calibrate.py` (offline) · `xainewtest/plattscaledconfidence/inference+confidence.py` (inference)
>
> **Purpose:** Assigns a **calibrated 0–1 confidence score per detected finding**, answering _"How confident is the model about this specific finding, accounting for known biases?"_

<br>

## 4.1 Architecture: Two Phases

```
┌─────────────────────────────────────────────┐
│  PHASE A — OFFLINE (run once on train set)  │
│                                             │
│  1000 MIMIC train images                    │
│      ↓                                      │
│  Model inference + diagnostic probe         │
│      ↓                                      │
│  (finding, nll_diff, gt_match) triples      │
│      ↓                                      │
│  Per-finding Platt fit (grid search T, b)   │
│      ↓                                      │
│  + Bias priors from biastest1/extended      │
│      ↓                                      │
│  finding_calibration.json                   │
└─────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────┐
│  PHASE B — ONLINE (per request)             │
│                                             │
│  CXR image → report → findings             │
│      ↓                                      │
│  Diagnostic probe (2 forward passes/finding)│
│      ↓                                      │
│  Platt calibration → bias adjustments       │
│      ↓                                      │
│  Final confidence score per finding         │
└─────────────────────────────────────────────┘
```

<br>

## 4.2 Phase A — Offline Calibration (`calibrate.py`)

### Step 1: Gather Calibration Samples

1. Load **1,000 random AP-view images** from MIMIC-CXR train (separate from test — no leakage).
2. For each image: generate report → extract findings → extract GT findings → run diagnostic probe.
3. Produce `(finding, nll_diff, gt_match)` triples.

<br>

### Step 2: Fit Platt Scaling

For each CheXpert pathology with **≥15 samples** and **≥3 positive + ≥3 negative**:

```
calibrated = sigmoid( (nll_diff − b) / T )
```

- **Coarse grid:** T ∈ [0.1, 5.1] step 0.2 · b ∈ [−3.0, 3.1] step 0.2 → minimize log-loss
- **Fine grid:** ±0.3 around coarse best, step 0.02
- **Fallback:** Findings with <15 samples use a global Platt (fitted on all samples pooled)

<br>

### Step 3: Load Bias Priors

| Bias Type | Source | Stored Fields |
|-----------|--------|---------------|
| 1-to-1 pairs | `biastest1` | trigger, target, bias_rate, baseline, amplification, excess_fp, p_value |
| 2-to-1 / 3-to-1 / chains | `biastestextended` (phases 1, 4, 7) | trigger_parts, target, compound rates, excess_fp, p_value |
| Suppression pairs | `biastestextended` (phase 5) | suppressor, suppressed, TPR_alone, TPR_with_suppressor, ratio, p_value |
| Negation FP rates | `biastestextended` (phase 6) | per-finding FP rate on normal images |

<br>

### Step 4: Validate

ECE (Expected Calibration Error) computed with 10-bin reliability diagram for raw, global Platt, and per-finding Platt.

**Output →** `finding_calibration.json` containing all params, priors, and validation results.

<br>

## 4.3 Phase B — Inference-Time Scoring (`inference+confidence.py`)

### Step 1: Report Generation

Standard `write_radiologic_report()` → regex extraction of findings.

<br>

### Step 2: Diagnostic Probe (Contrastive NLL)

For each detected finding (e.g., "cardiomegaly"):

> **a.** Construct base prompt with image:
> ```
> [INST] <<SYS>>...<</SYS>> <image> Write a radiologic report...
> including information about {finding}. [/INST]
> ```
>
> **b.** Construct two completions:
> - **Positive:** `" The chest X-ray shows {finding}."`
> - **Negative:** `" The chest X-ray shows no {finding}."`
>
> **c.** For each completion, run a **teacher-forced forward pass** (vision encoder + LLM):
> - Extract logits for the completion portion only: `logits[S − L_comp − 1 : S − 1]`
> - `log_softmax(logits)` → `.gather()` log-prob of each completion token
> - `NLL = −mean(token_log_probs)`
>
> **d.** Compute:
> ```
> nll_diff = negative_NLL − positive_NLL
> raw_confidence = sigmoid(nll_diff)
> ```
> A positive `nll_diff` means the model assigns higher probability to the finding being present.

<br>

### Step 3: Per-Finding Platt Calibration

```
calibrated = sigmoid( (nll_diff − b) / T )
```
- Per-finding T, b if available; otherwise global fallback.

<br>

### Step 4: Bias-Aware Adjustments

Three **multiplicative modifiers** applied sequentially:

| # | Adjustment | Logic | Cap |
|:-:|-----------|-------|:---:|
| 1 | **Co-occurrence penalty** | If co-predicted findings are known triggers for this finding, discount by weighted excess FP. Significance weighting: p<0.001 → 1.0×, p<0.01 → 0.7×, p<0.05 → 0.4×. Handles 1→1, 2→1, 3→1, and chains. | **Max 40% off** |
| 2 | **Suppression boost** | If a known suppressor is co-predicted yet the model still predicted this finding → stronger evidence. `boost = ratio × 0.08` per suppressor. | **Max 10% up** |
| 3 | **Negation prior** | Findings with high FP rate on normal images get penalized: `discount = 1 − fp_rate × 0.25` | **Min 85%** |

<br>

### Final Formula

```
final_confidence = calibrated × bias_discount × suppression_boost × negation_discount
```

Clipped to **[0.01, 0.99]**.

<br>

## 4.4 Output Per Finding

```json
{
  "finding":                  "cardiomegaly",
  "confidence":               0.87,
  "calibrated_confidence":    0.91,
  "diagnostic_confidence":    0.84,
  "nll_diff":                 2.34,
  "positive_nll":             1.12,
  "negative_nll":             3.46,
  "bias_discount":            0.96,
  "suppression_boost":        null,
  "negation_discount":        null,
  "platt_type":               "per_finding",
  "platt_T":                  1.28,
  "platt_b":                  0.42
}
```

<br>

## 4.5 Requirements

| Requirement | Details |
|---|---|
| **Model** | CXR-LLaVA v2 on GPU — report generation + 2 contrastive forward passes per finding |
| **Calibration file** | `finding_calibration.json` (from `calibrate.py`) |
| **Input** | CXR image + extracted findings list |

<br>

---

<br>

# 5. Shared Components

<br>

## 5.1 Findings Extraction Pipeline

Used identically across all four modules:

| Step | Detail |
|:----:|--------|
| 1 | **80+ synonym variations** mapped to CheXpert 14 canonical labels |
| 2 | Regex matching sorted by string length (**longest first**) to prevent partial matches |
| 3 | **Negation detection:** 60-char lookback window, bounded by sentence delimiters (`. ` `.\n` `; `), checking 16 negation cues |
| 4 | **Canonical deduplication** — each CheXpert label appears at most once |
| 5 | **Fallback:** if no findings, check for `"normal"` / `"clear"` / `"unremarkable"` → `"no finding"` |

<br>

## 5.2 Model Loading & Inference

All modules load the model identically:

```python
model = AutoModel.from_pretrained(
    "ECOFRI/CXR-LLAVA-v2",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    attn_implementation="eager",
)
```

Report generation: `model.write_radiologic_report(image=pil_image, temperature=0.2, top_p=0.9)`

LLaMA-2 chat template is patched onto the tokenizer if missing.

<br>

## 5.3 Image Preprocessing

```
CXR (any size) → grayscale → resize 512×512 → normalize (x − 0.5) / 0.5
                                                    ↓
                                            ViT conv1: 16px patches → 32×32 grid → 1,024 tokens
```
