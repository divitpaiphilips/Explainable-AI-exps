# Confidence Scoring Pipeline

## How We Go From Raw Model Output to a Final Confidence Score

For each chest X-ray, we generate 6 reports (1 careful + 5 with slight randomness). For every finding in the main report, we compute a confidence score through 4 stages:

---

## Stage 1: Self-Consistency

Count how many of the 6 reports mention the finding.

| Reports mentioning it | Consistency |
|---|---|
| 6/6 | 1.000 |
| 4/6 | 0.667 |
| 1/6 | 0.167 |

A finding repeated across all reports = model is certain. A finding appearing only once = model is uncertain.

---

## Stage 2: Platt Calibration

Raw consistency isn't a true probability. We use Platt scaling — a learned sigmoid function: `confidence = sigmoid((consistency − b) / T)` — to convert it into a calibrated probability. The parameters T (temperature) and b (bias) are fitted on ground-truth data from 200 MIMIC-CXR training images by minimizing log-loss. Each finding type gets its own T and b because the model is more reliable on some findings than others.

**Example:** Pleural effusion (T=0.328, b=0.715), consistency=0.833:

```
sigmoid((0.833 − 0.715) / 0.328) = sigmoid(0.360) = 0.589
```

→ calibrated confidence = **0.589**

---

## Stage 3: Bias Adjustment

Three sub-components, applied multiplicatively:

### 3a. Co-occurrence Bias Penalty

**How the bias numbers were calculated (in the bias tests):**

*1-to-1 pairs:* We took MIMIC-CXR images where the ground truth contains finding A (e.g. edema) but NOT finding B (e.g. pleural effusion). We ran the model on these images and measured how often it falsely predicted B. Then we compared this to a baseline — how often the model falsely predicts B on random images that don't have B. The difference is the **excess_FP_rate**: how much more likely the model is to hallucinate B specifically because A is present.

Example: On images with edema in GT but no pleural effusion in GT, the model falsely predicted pleural effusion 19.2% of the time. On random images without pleural effusion, the baseline false positive rate was 14.2%. So: `excess_FP = 19.2% − 14.2% = 4.9%`. A Fisher's exact test gave p = 0.0096 (statistically significant).

*2-to-1 and 3-to-1 pairs:* Same approach, but the trigger is a combination. For "support devices + edema + cardiomegaly → pleural effusion": we took images where GT has all three triggers but NOT pleural effusion, measured the model's false positive rate for pleural effusion, and compared to the highest baseline rate from any individual trigger pair. The excess captures synergy — the combination causes more false positives than any single trigger alone.

**How the penalty is applied during confidence scoring:**

For each finding we're scoring, we check if any of its co-findings in the same image match known bias triggers. Each match contributes:

```
penalty = excess_FP_rate × significance_weight
```

Where:
- **excess_FP_rate** = how much more often the model falsely predicts this finding when the trigger is present, compared to baseline (from our bias tests)
- **significance_weight** = how much we trust this bias finding, based on p-value:

| p-value | Weight | Meaning |
|---|---|---|
| p < 0.001 | 1.0 | Very strong evidence → full penalty |
| p < 0.01 | 0.7 | Strong evidence → 70% penalty |
| p < 0.05 | 0.4 | Moderate evidence → 40% penalty |
| p ≥ 0.05 | 0 | Not significant → ignored |

Penalties from all matching bias pairs (1-to-1, 2-to-1, 3-to-1) **add up**. Compound (2-to-1, 3-to-1) penalties fire only when ALL trigger findings are present in the same image.

**Example** — scoring pleural effusion when edema, atelectasis, cardiomegaly, and support devices are also present:

| Bias type | Trigger | Excess FP | p-value | Weight | Penalty |
|---|---|---|---|---|---|
| 1-to-1 | edema → PE | 4.9% | 0.0096 | 0.7 | 0.034 |
| 1-to-1 | atelectasis → PE | 4.6% | 0.0092 | 0.7 | 0.032 |
| 2-to-1 | cardiomegaly + edema → PE | 3.8% | 6.4e-7 | 1.0 | 0.038 |
| 2-to-1 | support devices + edema → PE | 1.8% | 7.2e-4 | 1.0 | 0.018 |
| 2-to-1 | support devices + cardiomegaly → PE | 3.3% | 1.3e-6 | 1.0 | 0.033 |
| 2-to-1 | support devices + atelectasis → PE | 1.6% | 2.0e-10 | 1.0 | 0.016 |
| 3-to-1 | support devices + edema + cardiomegaly → PE | 27.3% | 6.6e-6 | 1.0 | 0.273 |
| **Total** | | | | | **0.444** |

The total penalty is **capped at 0.40** to prevent over-penalization — even in the worst bias scenario, the finding could still be correct. So: `bias_discount = 1.0 − 0.40 = 0.60` (finding keeps at least 60% of its calibrated score).

---

### 3b. Suppression Boost

**How the suppression numbers were calculated (in the bias tests):**

We took MIMIC-CXR images where the ground truth contains finding B (e.g. pneumothorax). We split them into two groups: images that also have finding A (e.g. atelectasis) and images that don't. We measured the model's true positive rate (how often it correctly detects B) in each group. The **suppression_ratio** is the fractional drop in detection rate when A is present.

Example: The model correctly detects pneumothorax 60% of the time when it's alone. But when atelectasis is also present, detection drops to 39%. That's a 35% relative drop: `suppression_ratio = (60% − 39%) / 60% = 0.35`. A statistical test confirmed this is significant (p < 0.05).

**How it's applied during confidence scoring:**

If finding A (known suppressor) is present in the same image but the model STILL reported finding B, that suggests stronger evidence for B — it overcame the suppression. We give a small confidence boost:

```
boost = suppression_ratio × 0.08
```

The 0.08 multiplier keeps the boost conservative. The total suppression boost is capped at 10%.

**Example:** Atelectasis suppresses pneumothorax detection by 35%, but the model still found pneumothorax:

```
boost = 0.35 × 0.08 = 0.028 → boost_factor = 1.028 (2.8% confidence increase)
```

---

### 3c. Negation Prior Discount

**How the negation numbers were calculated (in the bias tests):**

We took 582 completely normal/healthy chest X-rays (ground truth = "no finding") and ran the model on all of them. For each finding type, we counted how many times the model falsely reported it. This gives a **FP_rate_on_normals** — the finding's baseline hallucination rate when there is nothing abnormal in the image at all.

Example: Out of 582 normal images, the model falsely said "pleural effusion" 61 times: `FP_rate = 61/582 = 10.5%`. It said "atelectasis" 115 times: `FP_rate = 115/582 = 19.8%`. It said "fracture" only 3 times: `FP_rate = 3/582 = 0.5%`.

**How it's applied during confidence scoring:**

Findings the model frequently hallucinates on clean images get a small blanket penalty, regardless of what else is in the image:

```
negation_discount = 1.0 − (FP_rate_on_normals × 0.25)
```

The 0.25 multiplier keeps it conservative. The minimum discount is 0.85 (capped).

**Example:**
- Pleural effusion: `1.0 − (0.1048 × 0.25) = 0.974` (2.6% discount)
- Atelectasis: `1.0 − (0.1976 × 0.25) = 0.951` (4.9% discount)
- Fracture: `1.0 − (0.0052 × 0.25) = 0.999` (negligible discount)

---

## Stage 4: Final Score

All adjustments multiply together:

```
final = calibrated_confidence × bias_discount × suppression_boost × negation_discount
```

For the pleural effusion example:

```
0.589 (Platt) × 0.60 (bias cap) × 1.00 (no suppression) × 0.974 (negation) = 0.344
```

Without bias adjustment the score would be 0.589. With the full pipeline it becomes 0.344 — reflecting that this specific combination of co-findings is known to produce false pleural effusion predictions.
