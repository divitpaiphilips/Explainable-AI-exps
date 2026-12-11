# XAI-Augmented CXR Report Generation Pipeline — Architecture

## Pipeline Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                         CXR-LLaVA v2  —  MAIN INFERENCE PIPELINE                   │
│                                                                                     │
│   ┌───────────┐     ┌──────────────────────────────────────┐     ┌──────────────┐   │
│   │           │     │         VISION ENCODER (ViT)         │     │              │   │
│   │  CXR      │     │                                      │     │   MM         │   │
│   │  Image    │────►│  conv1 ──► Transformer Blocks ──► LN │────►│   Projector  │──┐│
│   │  (input)  │     │  (patch     (attention + FFN)  (pool)│     │   (linear)   │  ││
│   │           │     │   embed)                             │     │              │  ││
│   └───────────┘     └──────────┬──────────┬────────────────┘     └──────────────┘  ││
│                                │          │                                        ││
│         ┌──────────────────────┘          └─────────────────┐                      ││
│         │  VISUAL XAI hooks here                            │                      ││
│         │  (conv1 output, attn weights,                     │                      ││
│         │   block gradients, projector)                     │                      ││
│         ▼                                                   │                      ││
│   ╔═══════════════════════════════╗                         │                      ││
│   ║   A  VISUAL EXPLAINABILITY   ║                         │                      ││
│   ║   (Fused 4-Signal Heatmaps)  ║                         │                      ││
│   ╚═══════════════════════════════╝                         │                      ││
│         │                                                   │                      ││
│         │  heatmap .png per finding                         │                      ││
│         ▼                                                   │                      ││
│   ┌─────────────┐                                           │                      ││
│   │  Heatmap    │────────────────────────────────────────┐  │                      ││
│   │  Overlays   │                                        │  │                      ││
│   └─────────────┘                                        │  │                      ││
│                                                          │  │                      ││
│   ┌──────────────────────────────────────────────────────┼──┼──────────────────┐   ││
│   │                    LLM  (LLaMA-2)                    │  │                  │   ││
│   │                                                      │  │                  │◄──┘│
│   │   [vision tokens] + [text prompt] ──► autoregressive generation ──► REPORT │   │
│   │                                                      │  │                  │   │
│   │   embed_tokens  ◄── finding text embeddings          │  │    logits layer  │   │
│   │        │             (used by Visual XAI scoring)────┘  │        │         │   │
│   │        │                                                │        │         │   │
│   └────────┼────────────────────────────────────────────────┼────────┼─────────┘   │
│            │                                                │        │             │
└────────────┼────────────────────────────────────────────────┼────────┼─────────────┘
             │                                                │        │
             │                          ┌─────────────────────┘        │
             │                          │                              │
             │                          ▼                              ▼
             │                  ┌───────────────┐         ┌────────────────────────┐
             │                  │  REPORT TEXT  │         │  CONFIDENCE hooks here │
             │                  │  + Extracted   │         │  (LLM logits via two   │
             │                  │    Findings    │         │   contrastive forward   │
             │                  └───────┬───────┘         │   passes per finding)   │
             │                          │                  └────────────┬───────────┘
             │                          │                              │
             │               ┌──────────┴──────────┐                  ▼
             │               │                     │    ╔══════════════════════════╗
             │               ▼                     │    ║  D  CONFIDENCE SCORING  ║
             │    ╔═════════════════════╗           │    ║  (Contrastive NLL +    ║
             │    ║  C  BIAS AUDIT     ║           │    ║   Platt Calibration)   ║
             │    ║  (Offline Model    ║           │    ╚══════════════════════════╝
             │    ║   Validation)      ║           │                  │
             │    ╚═════════════════════╝           │                  │  calibrated score
             │              │                      │                  │  per finding
             │              │ bias priors           │                  ▼
             │              └──────────────────────►│◄─────────────────┘
             │                                     │
             │                                     ▼
             │                          ╔═════════════════════════╗
             │                          ║  B  TEXTUAL XAI        ║
             │                          ║  (Azure OpenAI Agent)  ║
             │                          ╚═════════════════════════╝
             │                                     │
             └─────────────────────────────────────┘
                     heatmaps fed to GPT-4o         │
                     for visual explanations         │
                                                     ▼
                                          ┌─────────────────────┐
                                          │   FINAL OUTPUT TO   │
                                          │   CLINICIAN / USER  │
                                          └─────────────────────┘
```

---

## Where Each Module Plugs In (one-liner)

| # | Module | Insertion Point |
|---|--------|----------------|
| **A** | **Visual Explainability** | Hooks **inside the Vision Encoder** — intercepts `conv1` patch embeddings for perturbation, taps attention weights from every transformer block for rollout, enables gradients on the last 4 blocks for GradCAM, and scores everything through the projector against LLM token embeddings. |
| **B** | **Textual Explainability** | Plugs in **after the complete inference** — consumes the generated report text, extracted findings list, heatmap arrays, and population statistics, then calls Azure OpenAI (GPT-5.1 for text, GPT-4o for vision) to produce natural-language clinical explanations. |
| **C** | **Bias Audit** | Operates **offline as a model validation tool** — runs the full inference pipeline across thousands of stratified images to measure finding co-occurrence bias, and its statistical outputs (bias rates, p-values, suppression ratios) are baked into the confidence calibration JSON as prior knowledge. |
| **D** | **Confidence Scoring** | Hooks into the **LLM's logits layer after report generation** — for each extracted finding, runs two additional forward passes (positive and negative completions) through the LLM, computes the NLL difference from the output logits, then applies Platt calibration and bias-informed adjustments. |

---

## What Each Module Needs from the Model/Pipeline

### A — Visual Explainability (Fused 4-Signal Heatmaps)

**Uses:** The ViT vision encoder's `conv1` output (32×32 patch embeddings) for embedding-space perturbation (RISE++ and per-patch counterfactual), attention weight matrices from all ViT transformer blocks for attention rollout, gradient flow through the last 4 transformer blocks for SmoothGrad Grad-CAM, the `mm_projector` to map patch features to LLM space, and `llama.embed_tokens` to get text embeddings of finding names (e.g., "cardiomegaly") as the scoring direction vector — all four signals are scored by cosine similarity between perturbed/attributed vision features and the finding's text embedding in the shared LLM space.

**Requires:** The full CXR-LLaVA v2 model loaded with weights on GPU, the input CXR image, and the list of detected findings to generate per-finding heatmaps.

### B — Textual Explainability (Azure OpenAI Agent)

**Uses:** The generated report text (free-text string), the extracted findings list (CheXpert-14 labels parsed via regex + negation detection), heatmap spatial statistics computed from the raw numpy heatmap arrays (mean/max activation, peak quadrant, anatomical region, focal vs diffuse distribution), and a curated `population_stats.json` containing prevalence rates, expected heatmap patterns, and clinical co-finding context for all 14 CheXpert pathologies.

**Requires:** Azure OpenAI API access (GPT-5.1 for text explanations, GPT-4o with vision for heatmap image interpretation), the generated report, extracted findings, heatmap overlay PNGs and numpy arrays, and the population statistics reference file — no direct model weights or internal representations needed.

### C — Bias Audit (Offline Co-occurrence Bias Testing)

**Uses:** The model's `write_radiologic_report()` inference method as a black box — feeds thousands of strategically selected AP-view CXR images (stratified by ground-truth finding combinations), collects generated reports, extracts findings from both generated and ground-truth reports using the same regex pipeline, and computes co-occurrence false-positive rates using Fisher's exact test, Benjamini-Hochberg FDR correction, and interaction analysis across 7 bias phases (1-to-1, 2-to-1, 1-to-2, 2-to-2, cascade/chain, suppression, negation).

**Requires:** The full model on GPU, the MIMIC-CXR dataset (images + ground-truth reports from `mimic_cxr_aug_train.csv`), significant compute time (~5K–10K inferences), and runs completely offline — its outputs are consumed by the Confidence module, not by real-time inference.

### D — Confidence Scoring (Contrastive NLL Diagnostic Probe)

**Uses:** The LLM's raw output logits — for each detected finding, constructs two teacher-forced completions (`"The chest X-ray shows {finding}."` and `"The chest X-ray shows no {finding}."`) conditioned on the same image tokens, runs both through the LLM, extracts `log_softmax(logits)` for the completion tokens only, computes the mean NLL difference, then transforms it through per-finding Platt scaling (temperature T and bias b fitted on 1000 training images) and applies multiplicative bias-aware adjustments sourced from the Bias Audit module (co-occurrence penalty up to 40%, suppression boost up to 10%, negation-hallucination discount).

**Requires:** The full model on GPU, the input CXR image, the list of extracted findings from the generated report, and `finding_calibration.json` (pre-fitted offline containing Platt parameters + bias priors derived from biastest1/biastestextended results).

---

## What the User/Clinician Gets (Product Outputs)

### A — Visual Explainability

**Output:** A **per-finding heatmap overlay image** (PNG) — the original CXR with a jet-colormap saliency map blended on top (alpha=0.6), highlighting exactly which anatomical regions the model focused on when detecting each finding. One heatmap per detected finding (e.g., `cardiomegaly_heatmap.png`, `pleural_effusion_heatmap.png`). Post-processed with percentile clipping, power-law sharpening, and border masking for clinical readability. Gives the clinician a direct visual answer to: *"Where on this X-ray did the AI see this finding?"*

### B — Textual Explainability

**Output:** Three types of **natural-language clinical explanations**: (1) a per-finding, per-method structured explanation covering activation pattern, anatomical validation (✅/⚠️), comparison to expected normal patterns, and population context; (2) a GPT-4o **vision-grounded explanation** that directly interprets the heatmap overlay image alongside the original CXR, describing "where to look," key indicators, and report correlation; and (3) an **interactive chat interface** where the clinician can ask follow-up questions grounded in the full analysis context. Gives the clinician a readable, evidence-based narrative to understand and trust each finding.

### C — Bias Audit

**Output:** A **model transparency report** (tabular text + JSON) — not shown per-request, but available as a **model card / validation artifact** showing which finding pairs have statistically significant co-occurrence bias (e.g., "Edema triggers false Cardiomegaly at 2.2× baseline, p<0.001"), suppression effects, cascade chains, and normal-image hallucination rates. Gives the clinical team and regulators a quantified understanding of known model failure modes and systematic biases before deployment. Also **silently powers** the confidence scores by providing bias priors.

### D — Confidence Scoring

**Output:** A **calibrated confidence score (0–1) per detected finding** displayed alongside each finding in the report (e.g., "Cardiomegaly — 0.92", "Pleural Effusion — 0.67", "Atelectasis — 0.41"). Scores are bias-adjusted: findings that may be co-occurrence artifacts are automatically penalized, giving a lower confidence flag. Also provides a breakdown of raw diagnostic confidence, calibration type (per-finding or global), and bias adjustment factors. Gives the clinician an instant trust signal: *"How confident is the AI about this specific finding, accounting for known biases?"*

---

## Dependency Flow Between Modules

```
                    ┌──────────────────┐
                    │  OFFLINE PHASE   │
                    │  (run once)      │
                    └────────┬─────────┘
                             │
              ┌──────────────▼──────────────┐
              │    C  BIAS AUDIT            │
              │    (thousands of inferences) │
              └──────────────┬──────────────┘
                             │
                    bias rates, p-values,
                    suppression ratios
                             │
                             ▼
              ┌──────────────────────────────┐
              │  calibrate.py                │
              │  (fit Platt params + encode  │
              │   bias priors into JSON)     │
              └──────────────┬───────────────┘
                             │
                  finding_calibration.json
                             │
                    ┌────────▼─────────┐
                    │  ONLINE PHASE    │
                    │  (per-request)   │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  CXR Image In    │
                    └────────┬─────────┘
                             │
              ┌──────────────▼──────────────┐
              │  CXR-LLaVA v2 Inference     │──── A  VISUAL XAI (parallel, inside ViT)
              │  ──► Report + Findings      │
              └──────────────┬──────────────┘
                             │
                ┌────────────┼────────────┐
                │            │            │
                ▼            ▼            ▼
          A  Heatmaps   D  Confidence   B  Textual XAI
          (per finding) (per finding)   (needs report +
                │            │           heatmaps +
                │            │           confidence)
                └────────────┼────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  UNIFIED OUTPUT │
                    │  TO CLINICIAN   │
                    └─────────────────┘
```
