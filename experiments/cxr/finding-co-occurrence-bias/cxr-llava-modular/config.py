"""
Configuration for CXR-LLaVA bias testing pipeline.
Edit paths below to match your environment.
"""
from pathlib import Path

# ================================================================
# Model
# ================================================================
MODEL_ID = "ECOFRI/CXR-LLAVA-v2"

# ================================================================
# GPU — CUDA_VISIBLE_DEVICES value per script
# ================================================================
GPU_BASIC = "1"
GPU_EXTENDED = "2"

# ================================================================
# Basic Bias Test (run_basic.py)
# ================================================================
BASIC_IMAGES_JSON  = Path("local/xainewtest/bias1/bias_test_images.json")
BASIC_PAIR_MAP_JSON = Path("local/xainewtest/bias1/bias_pair_mapping.json")
BASIC_RESULTS_JSON = Path("local/xainewtest/bias1/bias_results_scaled.json")
BASIC_OUTPUT_DIR   = Path("local/xainewtest/cxr_bias_test/outputs/basic")
BASIC_BATCH_SAVE   = 50

# ================================================================
# Extended Bias Test (run_extended.py)
# ================================================================
DATASET_CSV          = Path("local/mimicdataset/mimic_cxr_aug_train.csv")
IMAGE_ROOT           = Path("local/mimicdataset/official_data_iccv_final")
EXTENDED_OUTPUT_DIR  = Path("local/xainewtest/cxr_bias_test/outputs/extended")
EXTENDED_RESULTS_JSON = EXTENDED_OUTPUT_DIR / "extended_bias_results.json"
EXTENDED_SELECTED_JSON = EXTENDED_OUTPUT_DIR / "selected_images.json"
EXTENDED_BATCH_SAVE  = 25
MIN_SAMPLES          = 15
TARGET_PER_GROUP     = 50
