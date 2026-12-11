# Explainable AI for evidence-based medical reports

## xAIagent4

xAIagent4 is a chest X-ray review app. Upload a PNG or JPEG to generate a radiology report with CXR-LLaVA v2, then select a finding such as pleural effusion and compare the heatmaps that trace it back to the image. The app brings the report, the findings extracted from it, and the attribution results into one view. [Project files and local setup](xAIagent4/README.md)

```mermaid
flowchart TD
    Image["Chest X-ray upload"] --> Frontend["Streamlit frontend"]
    Frontend -->|POST /run| Agent["FastAPI agent"]
    Agent -->|PipelineRunner| Pipeline["CXR-LLaVA v2 and finding-level XAI"]
    Pipeline --> Results["Generated report, finding summary, and heatmaps"]
    Results -->|Agent returns a ZIP| Review["Streamlit findings and heatmap view"]

    Frontend -.->|Chat, explanations, and statistics| Support["Agent support endpoints"]
    Support -.->|Configured chat and explanation requests| Azure["Azure OpenAI"]
```

- **Frontend.** Streamlit uploads the image, reads the results ZIP, and displays the generated report and heatmaps by finding and method. [Frontend code](xAIagent4/frontend/app.py)
- **Agent.** FastAPI accepts the upload and invokes the pipeline through `PipelineRunner`. The runner loads the model on the first request and reuses it for later requests. The API packages the report, JSON summary, and heatmap images for the frontend. Separate endpoints serve aggregate finding statistics and Azure-backed chat and explanations. [API service](xAIagent4/agent/api_service.py) · [Pipeline runner](xAIagent4/agent/pipeline_runner.py)
- **XAI pipeline.** CXR-LLaVA v2 generates the report. The pipeline then extracts findings from the report using the CheXpert label set. For each supported finding, the pipeline evaluates counterfactual occlusion, multi-signal counterfactual fusion, ViT Grad-CAM, and vision attention rollout. An upload can also request heatmaps for findings the model did not report. [Pipeline code](xAIagent4/pipeline/fivexai.py)

## Research background

When a model generates a medical imaging report, can we trace each reported finding back to evidence in the image? Suppose a chest X-ray report mentions **cardiomegaly** and **pleural effusion**. For cardiomegaly, we want to examine the evidence around the cardiac silhouette. For pleural effusion, we want to see whether the model draws on the relevant pleural region, such as the costophrenic angle when that sign is visible. Each claim gets its own target and its own check.

## From a report finding back to the image

```mermaid
flowchart TD
    Image["Medical image"] --> Report["AI-generated report"]
    Report --> Finding["Select one reported finding"]
    Image --> Trace["Trace the finding back to the image"]
    Finding --> Trace
    Trace --> Map["Heatmap and region-perturbation evidence"]

    Finding --> Agreement["Check whether the reported finding matches the reference"]
    Reference["Ground-truth report"] --> Agreement
    Map --> Grounding["Check whether the highlighted region matches the annotation"]
    Annotation["Region annotations or masks, where available"] --> Grounding

    Agreement --> Confidence["Calibrate finding confidence with Platt scaling"]
    Agreement --> Bias["Audit co-occurrence bias across cases"]
    Grounding --> Bias
```

1. **Identify the claim.** Generate the report, extract the findings it asserts, and compare them with the findings in the ground-truth report. Keep the generated claim as the attribution target even when the reference report disagrees. That lets us investigate unsupported mentions as well as correct detections.
2. **Trace one finding at a time.** For *pleural effusion*, start with the finding's text, its score, or the tokens in the generated sentence, depending on the method. Trace that target back to image patches or voxels with attention, gradients, relevance propagation, or perturbation. Repeat for *cardiomegaly* on the same image and compare which regions each target highlights.
3. **Check the proposed evidence.** The reference report provides finding labels. Region annotations and masks provide spatial evidence where available. The experiments also check what happens to the finding score when image regions are obscured. An attribution map shows where a method assigns importance. Agreement with the annotated region and sensitivity to perturbing it provide complementary evidence for grounding.
4. **Check reliability across cases.** Calibrate confidence against the reference findings, then audit cases where one finding is reported alongside another more often than the image labels support. Maps help investigate individual cases, and the cohort comparisons quantify the pattern.

**Chest X-ray and chest CT** test the report-to-image workflow in two and three dimensions. **Brain MRI** applies the same spatial question to classification and segmentation outputs, where tumor masks provide a reference for attribution. Together, the experiments ask whether a model can support its output with the right visual evidence.

## Repository map

| Folder | Experiments |
| --- | --- |
| [CXR](experiments/cxr) | Attention rollout, Grad-CAM, LeGrad, layer-wise relevance propagation, token gradients, token-to-region attribution, counterfactual perturbation, multi-signal fusion, method comparisons, finding localization, co-occurrence bias, calibration, and report baselines |
| [CT](experiments/ct) | Frozen CT-CLIP voxel heads, CT-CLIP report projector, M3D-LaMed voxel attribution, and CT report-generation baselines |
| [MRI](experiments/mri) | Swin UNETR classification attribution, segmentation attribution, and training-time attribution on brain tumor MRI |
| [Docs](docs) | Technical references, reproducibility notes, and aggregate figures |

## Chest X-ray

### Attribution and localization

Most CXR experiments start with a finding extracted from a CXR-LLaVA v2 report and map the model signal back to the 2D image. The signal depends on the experiment. Decoder attention traces tokens in the report, gradients and relevance propagation trace a finding or classifier score, and perturbation measures how scores change with parts of the image hidden. LeGrad uses a finding prompt with BiomedCLIP.

| Experiment | What it measures | Saved evidence |
| --- | --- | --- |
| [Attention rollout](experiments/cxr/attention-rollout) | Composes attention across ViT layers for an image-wide map. The comparison pipelines also apply finding-specific anatomical masks. | Case overlays and report summaries. |
| [Grad-CAM](experiments/cxr/grad-cam) | Uses gradients of a finding score to weight visual activations. | In the 200-image population study, the model detected cardiomegaly on 110 images and pleural effusion on 124. These are detection counts. |
| [LeGrad](experiments/cxr/legrad/biomedclip) | Backpropagates a text-conditioned BiomedCLIP score through attention. | Produced 200 heatmaps for cardiomegaly and 200 for pleural effusion. These are generation counts. |
| [Layer-wise relevance propagation](experiments/cxr/layer-wise-relevance-propagation) | Propagates relevance from a trained classifier target through the vision encoder. | Case-level overlays from the classifier-target experiment. |
| [Token gradients](experiments/cxr/token-gradients) | Attributes a classifier score to visual tokens using gradients. | Case-level maps from the frozen-feature classifier experiment. |
| [Token-to-region attribution](experiments/cxr/token-region-attribution) | Extracts attribution from language-decoder attention to visual tokens. | Case-level overlays. |
| [Counterfactual perturbation](experiments/cxr/counterfactual-perturbation) | Scores changes after obscuring image regions. | Case-level overlays. |
| [Multi-signal fusion](experiments/cxr/multi-signal-fusion) and [finding localization](experiments/cxr/finding-localization) | Combine RISE++ randomized masks, per-patch counterfactuals, SmoothGrad Grad-CAM, and attention rollout. The adapter experiment generalizes entry points across several VLMs. | The initial and revised fusion snapshots contain case maps. The standalone localization and adapter folders contain code. |
| [Four- and five-method comparisons](experiments/cxr/method-comparisons) | Run multiple methods against the same generated finding. The five-method version includes cross-modal patch–text similarity and decoder token-to-region attention. Its helper can score overlap with coarse anatomical priors. | Three case folders per suite. One four-method case has empty map directories. The snapshot contains no consolidated quantitative ranking. |

![Data-free schematic of each CXR attribution technique](docs/figures/cxr-attribution-examples.png)

![Aggregated Grad-CAM detections and LeGrad heatmap counts](docs/figures/cxr-population.png)

See the [methods reference](docs/cxr-xai-methods.md) and [pipeline architecture](docs/cxr-pipeline-architecture.md) for details on scoring hooks, fusion, and textual explanations.

### Finding confidence and calibration

Once the report makes a claim, we also want to know how much trust to place in it. The [confidence experiments](experiments/cxr/confidence-and-calibration) score each finding with a contrastive negative log-likelihood (NLL) probe that compares positive and negative statements about the finding. Platt scaling fits a sigmoid with a learned temperature and bias using the reference finding labels. The aim is for predicted confidence to track how often the finding agrees with the reference. The experiments compare the probe with token probability and disagreement baselines. On the saved 387-finding calibration evaluation, expected calibration error (ECE, lower is better) was **0.0721** for diagnostic confidence and **0.0379** after Platt scaling. The report also records ECE of 0.4312 for token probability, 0.4032 for calibrated softmax, and 0.1405 for disagreement. The saved evaluation uses the same finding records to fit the calibration and report its ECE, so the improvement describes that calibration set.

Separate inference runs scored 202 findings across 100 images with per-finding Platt scaling, and 192 findings across 100 images with DBSCAN-based calibration. Finding counts describe run coverage. See the [scoring reference](docs/cxr-confidence-scoring.md) and [commands for reusing the saved calibration files](docs/running-experiments.md#reuse-the-confidence-calibration).

![Expected calibration error by confidence method](docs/figures/cxr-calibration.png)

### Finding co-occurrence bias

Findings that often appear together in training reports can become a shortcut. Suppose the reference report labels cardiomegaly alone, but the generated report adds pleural effusion. If the two finding targets highlight the same cardiac region, the effusion map gives us a concrete case to investigate. It may be reusing evidence associated with cardiomegaly.

The [audit](experiments/cxr/finding-co-occurrence-bias) tests this pattern across cases. For each pair, it measures how often the model falsely reports finding B when the reference has A alone, compared with cases where the reference has neither A nor B. The extended audit also looks at combinations of trigger findings, false positives on normal images, and suppression of a true finding. The basic run used 5,184 AP images and sampled 288 conditional and 288 baseline examples per pair. The three CXR-LLaVA resamples contained 4,964, 4,961 and 4,956 images.

| Extended audit | Images per model | Tests | Significant after FDR correction |
| --- | ---: | ---: | ---: |
| CXR-LLaVA v2 | 10,177 | 137 | 87 |
| LLaVA-Med | 10,177 | 83 | 19 |
| MedGemma 1.5 4B-IT | 10,177 | 145 | 109 |

A higher conditional false-positive rate supports the co-occurrence hypothesis under the tested conditions. Establishing the cause would require evidence about the training data or a controlled change to it. The models also had different sets of tested hypotheses, which limits comparisons based on the counts. The [API](experiments/cxr/finding-co-occurrence-bias/api) exposes extraction and analysis, and the [modular runner](experiments/cxr/finding-co-occurrence-bias/cxr-llava-modular) preserves the script-based workflow.

![Extended bias audit hypothesis counts by model](docs/figures/cxr-bias.png)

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

The [CT-CLIP runs](experiments/ct/ct-clip-voxel-grounding) ask whether a finding score can be grounded in a 3D volume. They use frozen CT-CLIP features, CT-RATE classification targets, and ReXGroundingCT masks as the spatial reference. The zero-shot study compares pooled similarity, FILIP-style patch–text similarity, SmoothGrad, integrated gradients, expected gradients, and occlusion. Later runs train voxel heads with union-mask supervision, class-specific supervision, attention queries, or MaskCLIP-style text anchors.

Voxel AUROC measures how well lesion voxels rank above background. Dice and IoU measure spatial overlap after thresholding. The pointing game checks whether the strongest voxel lies in the annotated region. For example, the refined CT-CLIP head reached mean voxel AUROC of **0.909** across five probes, while mean Dice was **0.055** and the strongest voxel fell outside the lesion in all five. This is why the experiments check ranking, overlap, and peak location together.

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

![Five-probe mean voxel AUROC and Dice for CT-CLIP runs 04 through 06](docs/figures/ct-clip-grounding.png)

The separate [report projector experiment](experiments/ct/ct-clip-report-projector) trains a projection from frozen CT-CLIP features into a language model and includes an attribution script. This snapshot supports review of training and inference code. It contains no comparable aggregate grounding evaluation. The [CT experiment notes](docs/ct-spatial-grounding-experiments.md) describe run settings and metric provenance.

![Data-free diagram of the CT-CLIP report projector](docs/figures/ct-projector.png)

### M3D-LaMed attribution and CT report baselines

[M3D-LaMed](experiments/ct/m3d-lamed-attribution) takes the words that express a finding in the generated CT report and traces their scores back to the volume. Across the current and legacy runs, the methods include raw cross-attention, attention rollout, Chefer-style relevance, Grad-CAM, integrated gradients, visual-token ablation, occlusion, and RISE. Occlusion had the highest mean voxel AUROC in both scored runs (0.817 across three findings on two scans in run 5, and 0.768 across six findings on five scans in run 6). Mean best Dice was 0.0136 and 0.0111 respectively. All evaluated methods missed the lesion at their highest voxel in both runs. In legacy runs, raw attention and integrated gradients had mean same-scan, cross-finding map correlations of 0.985 and 0.958 over 14 pairs each.

![M3D-LaMed mean voxel AUROC in runs 5 and 6](docs/figures/ct-m3d-lamed.png)

The [CT report baselines](experiments/ct/report-generation-baselines) include KER-VL-JEPA on 50 validation reports (BLEU-4 0.050, ROUGE-L F1 0.185) and a legacy M3D-LaMed run on five reports (0.006 and 0.090). The different sample sizes preclude a paired comparison. The CT MedGemma snapshot contains a prototype script.

![Saved chest CT report evaluation metrics](docs/figures/ct-report-generation.png)

## Brain MRI

The brain MRI experiments apply the grounding test to Swin UNETR classification and segmentation outputs. Grad-CAM, integrated gradients, occlusion, and attention-based attribution trace a class or tumor-region target back to the MRI volume. The BraTS masks provide an annotated region for comparison, and the training-time runs track how attribution changes as the model learns. The [classification experiment](experiments/mri/classification-attribution) used a Swin UNETR encoder and classification head. On 55 held-out examples it recorded **0.800 accuracy, 0.871 F1 and 0.812 AUROC**. Its attribution outputs include per-case comparisons and training snapshots. The classification numbers summarize the classifier itself.

![Aggregate brain MRI classifier results](docs/figures/mri-classification.png)

| [Segmentation attribution](experiments/mri/segmentation-attribution) | Mean voxel AUROC | Mean AUPRC | Pointing hits | Mean mass inside mask |
| --- | ---: | ---: | ---: | ---: |
| Grad-CAM | 0.847 | 0.526 | 11/15 | 0.570 |
| Integrated gradients | 0.872 | 0.521 | 9/15 | 0.482 |
| Occlusion | 0.978 | 0.748 | 12/15 | 0.525 |
| Attention | 0.910 | 0.553 | 12/15 | 0.359 |

These are unweighted means over five BraTS cases and three target regions per case (tumor core, whole tumor, enhancing tumor). Occlusion led in AUROC and AUPRC in this small probe, and Grad-CAM put the largest share of total attribution mass inside the mask.

![MRI segmentation mean AUPRC by attribution method](docs/figures/mri-segmentation.png)

The [training-time MRI experiment](experiments/mri/training-time-attribution) scored three tracked cases at five-epoch intervals. Mean AUPRC across nine case–region pairs rose from 0.091 to 0.777 for integrated gradients and from 0.248 to 0.753 for occlusion between epochs 0 and 50. These measurements track the same probes across training.

![MRI training attribution comparison at epochs zero and fifty](docs/figures/mri-training.png)

## Reproduce or extend a run

Start with the [run guide](docs/running-experiments.md). The scripts have experiment-specific dependency and model requirements. Supply the authorized datasets and weights yourself and set each script's input, output, and device flags or constants before running it. The public checkout contains code, dependency recipes, aggregate results, and data-free figures. It excludes source datasets, case overlays and reports, feature caches, checkpoints, and third-party checkout files.

The results above were checked against saved JSON, CSV, text reports and manifests, with means recalculated from the saved rows where indicated. The experiments were not retrained for this release.
