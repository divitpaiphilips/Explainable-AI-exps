# Chest CT spatial grounding

The CT work tests whether chest CT report generation can be paired with finding-level spatial evidence. ReXGroundingCT supplies volumetric masks. CT-RATE supplies the 18-class volume-level label space. Most frozen-feature runs use a patient-grouped split.

## Frozen CT-CLIP features

The run folders are numbered in experimental order. Runs 01–02 establish frozen-feature classification. Run 03 removes training and evaluates zero-shot image–text scoring with pooled similarity, FILIP-style token matching, SmoothGrad, integrated gradients, expected gradients, and occlusion. The five-mask probe is much smaller than the 632-volume classification evaluation.

Runs 04–05 train a head on union masks with BCE plus Dice loss. Run 06 pools features with the learned heatmap before fitting a classification branch. Runs 07–08 predict one map per disease class, with run 08 adding peak loss and changing output resolution and class weighting. Run 09 replaces the class decoder with class-conditioned attention and an entropy penalty. Run 10 uses CT-CLIP text embeddings as the disease queries.

Runs 04–06 probe five saved cases each. Run 04 records a validation voxel AUROC of 0.1245 and a five-probe mean voxel AUROC of 0.9136. The source documentation describes high validation AUC without reconciling the saved value. The validation and selected-probe results are kept separate. Runs 07–08 report validation macro averages across classes and retain separate per-class probe outputs. The snapshot for runs 09–10 lacks a final consolidated evaluation.

## M3D-LaMed and report projection

The current M3D-LaMed attribution runs explain a generated finding span. Run 5 has 15 method–finding rows across five methods and three scored findings. Run 6 has 24 rows across four methods and six findings. Per-method means in the main README average the corresponding finding rows.

The older M3D-LaMed code also tested raw cross-attention, rollout, integrated gradients, Grad-CAM, visual-token ablation, and a lung-conditioned evaluation. The CLIP-space occlusion control had a mean best IoU of 0.00225 and zero pointing-game hits over 23 finding masks. Some attention-based methods produced highly correlated maps across different findings on the same scan. The CT-CLIP report-projector experiment explores a separate way to map 3D features into the language model.
