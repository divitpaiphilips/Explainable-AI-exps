# Running the experiments

Run scripts from the repository root unless a script or its README specifies a different working directory. The experimental entry points are standalone and may require different versions of PyTorch, Transformers, MONAI, Hugging Face model tooling, and metric packages. Create an environment per experiment family. Use the requirements files supplied with the two bias runners where applicable.

| Experiment | Entry point and required inputs |
| --- | --- |
| CXR attribution | Start with [standalone Grad-CAM](../experiments/cxr/grad-cam/case-studies/gradcam.py) or the [four-method comparison](../experiments/cxr/method-comparisons/four-method/4xai.py). Set the input image and annotation locations and the output directory in the script's configuration. The default model is CXR-LLaVA v2. The [LeGrad study](../experiments/cxr/legrad/biomedclip/population-study/populationtest.py) uses a separate BiomedCLIP model. |
| CXR bias and confidence | Use the [modular bias runner](../experiments/cxr/finding-co-occurrence-bias/cxr-llava-modular) or the [API](../experiments/cxr/finding-co-occurrence-bias/api). The [calibration scripts](../experiments/cxr/confidence-and-calibration) consume locally generated records from the relevant run. The API supports rule-based extraction and an optional Azure configuration using the provided environment template. |
| CT-CLIP voxel heads | Use [precompute_features.py](../experiments/ct/ct-clip-voxel-grounding/precompute_features.py) to prepare features, then choose the desired run directory. The spatial runs require authorized CT volumes, label tables, a patient-grouped split and finding masks. Set dataset locations in the script and use flags such as `--cache-dir`, `--out-dir`, and `--gpu` where supported. The zero-shot script expects an upstream CT-CLIP checkout under `local/third-party/ct-clip`. |
| CT-CLIP report projector | See [train_projector.py](../experiments/ct/ct-clip-report-projector/train_projector.py) and [xai_inference.py](../experiments/ct/ct-clip-report-projector/xai_inference.py). Configure the upstream CT-CLIP paths, CT feature cache, authorized report data, and language-model weights. |
| M3D-LaMed | Run [m3d_xai.py](../experiments/ct/m3d-lamed-attribution/m3d_xai.py) with `--task xai --out-dir local/m3d-output` after configuring the data and model modules. `--volumes-file`, `--max-volumes`, and `--methods` control the probe set and attribution methods. |
| MRI | The [classification](../experiments/mri/classification-attribution), [segmentation](../experiments/mri/segmentation-attribution), and [training-time](../experiments/mri/training-time-attribution) scripts use BraTS brain MRI and MONAI. The pretrained segmentation script accepts `--data_dir`, `--output_dir`, `--folds_json`, and `--checkpoint`. Use `--xai` to produce attribution. |

Legacy scripts originally pointed at paths on the experiment host. In this checkout, common path defaults point under `local/`. Inspect the configuration block before running, especially CUDA device selection, model availability, and optional paths such as feature caches, split definitions, fold manifests, or probe lists.

Obtain datasets, checkpoints and third-party dependencies through their upstream access channels. MIMIC-CXR and its derived case-level resources are credentialed. CT-CLIP provides its separate upstream code and license terms. [PhysioNet data-use agreement](https://physionet.org/content/mimic-cxr/view-dua/2.1.0/), [upstream CT-CLIP](https://github.com/ibrahimethemhamamci/CT-CLIP).

## Reuse the confidence calibration

The included files contain fitted parameters, aggregate bias adjustments, and summary metrics. The DBSCAN file contains 128-dimensional centroids averaged across clusters of at least three calibration images, with a finding-level mean for the all-noise fallback. Image IDs, calibration rows, per-image embeddings, and restart files stay in the local experiment archive. The release includes ECE and sample counts as summaries.

Run these commands from the repository root after configuring the scripts' local image and annotation paths and installing the corresponding model and dependencies. Use a GPU index appropriate for your machine. The inference scripts write their outputs under the ignored `local/` folder.

| Scoring method | Included assets |
| --- | --- |
| Contrastive NLL | [calibration_results.json](../experiments/cxr/confidence-and-calibration/contrastive-nll/calibration_results.json) |
| Revised self-consistency scoring | [consistency_calibration.json](../experiments/cxr/confidence-and-calibration/revised-scoring/consistency_calibration.json) |
| CXR-LLaVA Platt scaling | [finding_calibration.json](../experiments/cxr/confidence-and-calibration/platt-scaling/finding_calibration.json) |
| CXR-LLaVA DBSCAN | [dbscan_calibration.json](../experiments/cxr/confidence-and-calibration/dbscan/dbscan_calibration.json) and [dbscan_centroids.pkl](../experiments/cxr/confidence-and-calibration/dbscan/dbscan_centroids.pkl) |
| MedGemma Platt scaling | [finding_calibration.json](../experiments/cxr/finding-co-occurrence-bias/medgemma/finding_calibration.json) |

```text
python experiments/cxr/confidence-and-calibration/contrastive-nll/findingconfidence.py --gpu 0 --limit 10 --calibration experiments/cxr/confidence-and-calibration/contrastive-nll/calibration_results.json
python experiments/cxr/confidence-and-calibration/revised-scoring/confidencefix.py infer --gpu 0 --limit 10 --calibration experiments/cxr/confidence-and-calibration/revised-scoring/consistency_calibration.json
python experiments/cxr/confidence-and-calibration/platt-scaling/inference+confidence.py --gpu 0 --limit 10 --calibration experiments/cxr/confidence-and-calibration/platt-scaling/finding_calibration.json
python experiments/cxr/confidence-and-calibration/dbscan/dbscanconfidence.py infer --gpu 0 --limit 10 --calibration experiments/cxr/confidence-and-calibration/dbscan/dbscan_calibration.json --centroids experiments/cxr/confidence-and-calibration/dbscan/dbscan_centroids.pkl
python experiments/cxr/finding-co-occurrence-bias/medgemma/medgemmaplatconf.py infer --gpu 0 --limit 10 --calibration experiments/cxr/finding-co-occurrence-bias/medgemma/finding_calibration.json
```
