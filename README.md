# Explainable AI experiments in medical imaging

This repository collects research experiments on chest X-ray (CXR) report generation, chest CT finding localization, and brain MRI classification and segmentation. It includes the experiment code, technical notes, and aggregate results. Each illustrated experiment shows a result from the saved runs: an attribution-only preview, a measured result plot, or an original training chart.

The CT experiments illustrate the central result. In the five-case probe for the refined CT-CLIP spatial head, mean voxel AUROC was **0.909** while mean Dice was **0.055**, and the strongest voxel missed the lesion on all five cases. A map can rank lesion voxels highly and still give a poor lesion outline or peak location.

## Repository map

| Folder | Experiments |
| --- | --- |
| [CXR](experiments/cxr) | Attention rollout, Grad-CAM, LeGrad, layer-wise relevance propagation, token gradients, token-to-region attribution, counterfactual perturbation, multi-signal fusion, method comparisons, finding localization, co-occurrence bias, calibration, and report baselines |
| [CT](experiments/ct) | Frozen CT-CLIP voxel heads, CT-CLIP report projector, M3D-LaMed voxel attribution, and CT report-generation baselines |
| [MRI](experiments/mri) | Swin UNETR classification attribution, segmentation attribution, and training-time attribution on brain tumor MRI |
| [Docs](docs) | Technical references, reproducibility notes, and aggregate figures |

## Chest X-ray

### Attribution and localization

Most CXR experiments target findings from CXR-LLaVA v2 reports. The LeGrad runs use BiomedCLIP.

| Experiment | What it measures | Saved evidence |
| --- | --- | --- |
| [Attention rollout](experiments/cxr/attention-rollout) | Composes attention across ViT layers, with separate report-level and single-finding targets. | Case overlays and report summaries. |
| [Grad-CAM](experiments/cxr/grad-cam) | Uses gradients of a finding score to weight visual activations. | In the 200-image population study, the model detected cardiomegaly on 110 images and pleural effusion on 124. These are detection counts. |
| [LeGrad](experiments/cxr/legrad/biomedclip) | Backpropagates a text-conditioned BiomedCLIP score through attention. | Produced 200 heatmaps for cardiomegaly and 200 for pleural effusion. These are generation counts. |
| [Layer-wise relevance propagation](experiments/cxr/layer-wise-relevance-propagation) | Propagates relevance from a trained classifier target through the vision encoder. | Case-level overlays from the classifier-target experiment. |
| [Token gradients](experiments/cxr/token-gradients) | Attributes a classifier score to visual tokens using gradients. | Case-level maps from the frozen-feature classifier experiment. |
| [Token-to-region attribution](experiments/cxr/token-region-attribution) | Extracts attribution from language-decoder attention to visual tokens. | Case-level overlays. |
| [Counterfactual perturbation](experiments/cxr/counterfactual-perturbation) | Scores changes after obscuring image regions. | Case-level overlays. |
| [Multi-signal fusion](experiments/cxr/multi-signal-fusion) and [finding localization](experiments/cxr/finding-localization) | Combine RISE++ randomized masks, per-patch counterfactuals, SmoothGrad Grad-CAM, and attention rollout. The adapter experiment generalizes entry points across several VLMs. | The initial and revised fusion snapshots contain case maps. The standalone localization and adapter folders contain code. |
| [Four- and five-method comparisons](experiments/cxr/method-comparisons) | Run multiple methods against the same generated finding. The five-method version adds patch–text similarity and decoder attention. Its helper can score overlap with coarse anatomical priors. | Three case folders per suite. One four-method case has empty map directories. The snapshot contains no consolidated quantitative ranking. |

#### Saved attribution results

The CXR previews average the color signal from the saved overlays after removing the grayscale image contribution. The LeGrad preview averages the saved attribution maps directly. The CXR display colors are scaled within each panel. The small case sets illustrate each method's output.

| Attribution result | Attribution result |
| --- | --- |
| ![Mean report-level attention across three saved cases](docs/figures/cxr-rollout-report.png) | ![Mean cardiomegaly attention across two saved cases](docs/figures/cxr-rollout-finding.png) |
| ![Mean color signal from the saved cardiomegaly population overlays](docs/figures/cxr-grad-cam.png) | ![Mean of 200 BiomedCLIP cardiomegaly attribution maps](docs/figures/cxr-legrad.png) |
| ![Mean relevance color signal for the first finding in two saved cases](docs/figures/cxr-lrp.png) | ![Mean token gradient color signal for cardiomegaly](docs/figures/cxr-token-gradients.png) |
| ![Mean decoder token-to-region color signal for cardiomegaly](docs/figures/cxr-token-region.png) | ![Mean counterfactual color signal for cardiomegaly](docs/figures/cxr-counterfactual.png) |
| ![Mean initial four-signal attribution color signal for cardiomegaly](docs/figures/cxr-fusion-initial.png) | ![Mean revised four-signal attribution color signal for cardiomegaly](docs/figures/cxr-fusion-revised.png) |

**Four-method comparison**

![Four saved cardiomegaly attribution methods averaged over the same two cases](docs/figures/cxr-four-method.png)

**Five-method comparison**

![Five saved cardiomegaly attribution methods averaged over the same two cases](docs/figures/cxr-five-method.png)

See the [methods reference](docs/cxr-xai-methods.md) and [pipeline architecture](docs/cxr-pipeline-architecture.md) for details on scoring hooks, fusion, and textual explanations.

### Finding co-occurrence bias

The [audit](experiments/cxr/finding-co-occurrence-bias) probes whether generated findings change when other findings are present. The basic run used 5,184 AP images and sampled 288 conditional and 288 baseline examples per pair. The three CXR-LLaVA resamples contained 4,964, 4,961 and 4,956 images. The extended audit also looks for compound effects and suppression of a true finding.

| Extended audit | Images per model | Tests | Significant after FDR correction |
| --- | ---: | ---: | ---: |
| CXR-LLaVA v2 | 10,177 | 137 | 87 |
| LLaVA-Med | 10,177 | 83 | 19 |
| MedGemma 1.5 4B-IT | 10,177 | 145 | 109 |

These counts describe associations under each run's tested conditions. The tested hypothesis sets differed by model, so counts alone cannot rank the models by bias. The [API](experiments/cxr/finding-co-occurrence-bias/api) exposes extraction and analysis, and the [modular runner](experiments/cxr/finding-co-occurrence-bias/cxr-llava-modular) preserves the script-based workflow.

![Extended bias audit hypothesis counts by model](docs/figures/cxr-bias.png)

### Finding confidence and calibration

The [confidence experiments](experiments/cxr/confidence-and-calibration) compare a contrastive negative log-likelihood probe with token probability and disagreement baselines. On the saved 387-finding calibration evaluation, expected calibration error (ECE, lower is better) was **0.0721** for diagnostic confidence and **0.0379** after Platt scaling. The report also records ECE of 0.4312 for token probability, 0.4032 for calibrated softmax, and 0.1405 for disagreement. This is the recorded calibration evaluation. An independent held-out result is unavailable in that artifact.

Separate inference runs scored 202 findings across 100 images with per-finding Platt scaling, and 192 findings across 100 images with DBSCAN-based calibration. Finding counts describe run coverage. See the [scoring reference](docs/cxr-confidence-scoring.md).

![Expected calibration error by confidence method](docs/figures/cxr-calibration.png)

### Report-generation baselines

The three [MIMIC-CXR report evaluations](experiments/cxr/report-generation-baselines) each recorded 2,000 samples. RadGraph F1 measures report entity and relation agreement. ROUGE-L and BLEU-4 describe lexical similarity.

| Model | BLEU-4 | ROUGE-L F1 | ClinicalBERTScore F1 | RadGraph F1 |
| --- | ---: | ---: | ---: | ---: |
| Biomed BLIP | 0.060 | 0.200 | 0.738 | 0.229 |
| CXR-LLaVA | 0.051 | 0.206 | 0.766 | 0.222 |
| LLaVA-Med | 0.009 | 0.107 | 0.707 | 0.038 |

Biomed BLIP led in RadGraph F1, and CXR-LLaVA led in ClinicalBERTScore and ROUGE-L in these saved runs. These measures assess generated text and do not measure where a model located a finding.

![Aggregate chest X-ray report metric examples by model](docs/figures/cxr-report-generation.png)

## Chest CT

### Frozen CT-CLIP voxel grounding

The [CT-CLIP runs](experiments/ct/ct-clip-voxel-grounding) use frozen CT-CLIP features, CT-RATE classification targets and ReXGroundingCT masks. AUC measures how well lesion voxels rank above background. Dice and IoU measure overlap after thresholding. Pointing game scores whether the highest attribution voxel lands inside the mask.

| Run | What changed | Saved result |
| --- | --- | --- |
| 01–02 | Frozen-feature classifier and refinement | Volume-level classification baselines with training and attribution snapshots. |
| 03 | Zero-shot similarity and six saliency methods | Classification macro AUROC 0.417 across 632 volumes. Over five probes, integrated gradients had mean voxel AUROC 0.848 and mean Dice 0.114. Expected gradients was the only method with a pointing hit (1/5). |
| 04 | Union-mask spatial head | Five-probe mean AUROC 0.914, Dice 0.060, and 0/5 pointing hits. The saved validation AUROC (0.124) disagrees with the high validation AUC described in the original notes. |
| 05 | Refined union-mask head | Validation AUROC 0.876 (269 volumes with masks). Five-probe mean AUROC 0.909, Dice 0.055, and 0/5 pointing hits. |
| 06 | Heatmap-weighted joint classifier | Validation voxel AUROC 0.865 and classification macro AUROC 0.668. Five-probe mean Dice 0.055, with one pointing hit and one correct top-1 classification. |
| 07 | Class-specific decoder | Validation macro voxel AUROC 0.859 and macro pointing game 0.059 over the 304-volume validation set. |
| 08 | Focal BCE, peak loss, and a higher-resolution head | Validation macro voxel AUROC 0.822 and macro pointing game 0.017. Both fell relative to run 07. |
| 09–10 | Sparse attention queries, then MaskCLIP-style text anchors | Saved scripts and partial outputs support architecture review. Consolidated final scores are unavailable. |

![Axial, coronal, and sagittal projections of the mean Run 05 model output across five probes](docs/figures/ct-clip-grounding.png)

The separate [report projector experiment](experiments/ct/ct-clip-report-projector) trains a projection from frozen CT-CLIP features into a language model and includes an attribution script. This snapshot supports review of training and inference code. It contains no comparable aggregate grounding evaluation. The [CT experiment notes](docs/ct-spatial-grounding-experiments.md) describe run settings and metric provenance.

![Training loss at 20 logged updates for the CT-CLIP report projector](docs/figures/ct-projector.png)

### M3D-LaMed attribution and CT report baselines

[M3D-LaMed](experiments/ct/m3d-lamed-attribution) evaluates attention, Chefer-style relevance, Grad-CAM, integrated gradients, occlusion, or RISE depending on the run. The current pipeline targets generated finding spans. Occlusion had the highest mean voxel AUROC in both scored runs (0.817 across three findings on two scans in run 5, and 0.768 across six findings on five scans in run 6). Mean best Dice was 0.0136 and 0.0111 respectively. All evaluated methods missed the lesion at their highest voxel in both runs. In legacy runs, raw attention and integrated gradients had mean same-scan, cross-finding map correlations of 0.985 and 0.958 over 14 pairs each.

![M3D-LaMed mean voxel AUROC in runs 5 and 6](docs/figures/ct-m3d-lamed.png)

The [CT report baselines](experiments/ct/report-generation-baselines) include KER-VL-JEPA on 50 validation reports (BLEU-4 0.050, ROUGE-L F1 0.185) and a legacy M3D-LaMed run on five reports (0.006 and 0.090). The different sample sizes preclude a paired comparison. The CT MedGemma snapshot contains a prototype script.

![Saved chest CT report evaluation metrics](docs/figures/ct-report-generation.png)

## Brain MRI

The [classification experiment](experiments/mri/classification-attribution) used a Swin UNETR encoder and classification head. On 55 held-out examples it recorded **0.800 accuracy, 0.871 F1 and 0.812 AUROC**. Its attribution outputs include per-case comparisons and training snapshots. The classification numbers summarize the classifier itself.

![Saved training loss, validation accuracy, and validation AUROC for the brain MRI classifier](docs/figures/mri-classification.png)

| [Segmentation attribution](experiments/mri/segmentation-attribution) | Mean voxel AUROC | Mean AUPRC | Pointing hits | Mean mass inside mask |
| --- | ---: | ---: | ---: | ---: |
| Grad-CAM | 0.847 | 0.526 | 11/15 | 0.570 |
| Integrated gradients | 0.872 | 0.521 | 9/15 | 0.482 |
| Occlusion | 0.978 | 0.748 | 12/15 | 0.525 |
| Attention | 0.910 | 0.553 | 12/15 | 0.359 |

These are unweighted means over five BraTS cases and three target regions per case (tumor core, whole tumor, enhancing tumor). Occlusion led in AUROC and AUPRC in this small probe, and Grad-CAM put the largest share of total attribution mass inside the mask.

![MRI segmentation mean AUPRC by attribution method](docs/figures/mri-segmentation.png)

The [training-time MRI experiment](experiments/mri/training-time-attribution) scored three tracked cases at five-epoch intervals. Mean AUPRC across nine case–region pairs rose from 0.091 to 0.777 for integrated gradients and from 0.248 to 0.753 for occlusion between epochs 0 and 50. These measurements track the same probes across training.

![Saved training Dice loss over 50 epochs for the MRI training-time attribution experiment](docs/figures/mri-training.png)

## Reproduce or extend a run

Start with the [run guide](docs/running-experiments.md). The scripts have experiment-specific dependency and model requirements. Supply the authorized datasets and weights yourself and set each script's input, output, and device flags or constants before running it. The public checkout contains code, dependency recipes, aggregate results, and selected result previews. It excludes source datasets, case overlays and reports, feature caches, checkpoints, and third-party checkout files.

The results above were checked against saved JSON, CSV, text reports and manifests, with means recalculated from the saved rows where indicated. The analysis uses the saved runs.
