import os
import numpy as np
from PIL import Image
import json
from pathlib import Path

# --- CONFIG ---

ATTROLL_DIRNAME = 'attroll'
COUNTERFACTUAL_DIRNAME = 'counterfactual'

import re

def get_finding_file_map(image_dir, method_dir, prefix, suffix):
	"""Return a dict mapping finding name to file path, extracting index if present."""
	file_map = {}
	for fname in os.listdir(image_dir / method_dir):
		m = re.match(rf'{prefix}(\d+)_([\w_ ]+){suffix}', fname)
		if m:
			idx, finding = m.groups()
			file_map[finding.lower().replace(' ', '_')] = fname
	return file_map

# Define anatomical region priors for each finding (edit as needed)
SPATIAL_PRIORS = {
	'cardiomegaly': {'y_range': [0.4, 0.7], 'x_range': [0.3, 0.7]},
	'consolidation': {'y_range': [0.3, 0.6], 'x_range': [0.2, 0.8]},
	'edema': {'y_range': [0.5, 0.8], 'x_range': [0.3, 0.7]},
	'pleural effusion': {'y_range': [0.6, 0.9], 'x_range': [0.2, 0.8]},
	'no finding': {'y_range': [0.0, 1.0], 'x_range': [0.0, 1.0]},
	'atelectasis': {'y_range': [0.2, 0.5], 'x_range': [0.2, 0.8]},
	'lung lesion': {'y_range': [0.3, 0.7], 'x_range': [0.3, 0.7]},
	'lung opacity': {'y_range': [0.3, 0.7], 'x_range': [0.3, 0.7]},
	'pneumonia': {'y_range': [0.3, 0.7], 'x_range': [0.3, 0.7]},
	'pneumothorax': {'y_range': [0.1, 0.4], 'x_range': [0.2, 0.8]},
	'fracture': {'y_range': [0.6, 0.9], 'x_range': [0.1, 0.9]},
	'enlarged cardiomediastinum': {'y_range': [0.3, 0.6], 'x_range': [0.3, 0.7]},
	'lung atelectasis': {'y_range': [0.2, 0.5], 'x_range': [0.2, 0.8]},
	'support devices': {'y_range': [0.0, 1.0], 'x_range': [0.0, 1.0]},
	'pleural other': {'y_range': [0.6, 0.9], 'x_range': [0.2, 0.8]},
	'lung hyperinflation': {'y_range': [0.1, 0.4], 'x_range': [0.2, 0.8]},
	'subcutaneous emphysema': {'y_range': [0.1, 0.4], 'x_range': [0.2, 0.8]},
	'chest wall mass': {'y_range': [0.6, 0.9], 'x_range': [0.1, 0.9]},
	# Add or adjust as needed for your dataset
}

def load_heatmap(path):
	img = Image.open(path).convert('L')
	arr = np.array(img, dtype=np.float32)
	arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
	return arr

def create_mask(shape, spatial_prior):
	h, w = shape
	mask = np.zeros(shape, dtype=np.uint8)
	y_min = int(spatial_prior['y_range'][0] * h)
	y_max = int(spatial_prior['y_range'][1] * h)
	x_min = int(spatial_prior['x_range'][0] * w)
	x_max = int(spatial_prior['x_range'][1] * w)
	mask[y_min:y_max, x_min:x_max] = 1
	return mask

def compute_iou(heatmap, mask, threshold=0.5):
	bin_heatmap = heatmap > threshold
	bin_mask = mask > 0.5
	intersection = np.logical_and(bin_heatmap, bin_mask).sum()
	union = np.logical_or(bin_heatmap, bin_mask).sum()
	return intersection / union if union > 0 else 0.0

def compute_pointing_game(heatmap, mask):
	peak_idx = np.argmax(heatmap)
	h, w = heatmap.shape
	peak_y, peak_x = peak_idx // w, peak_idx % w
	return mask[peak_y, peak_x] > 0, (peak_y, peak_x)

def evaluate_heatmaps(image_dir, finding, spatial_prior):
	# Map finding name to file for attroll and counterfactual
	attroll_files = get_finding_file_map(image_dir, ATTROLL_DIRNAME, 'finding_', '.png')
	counterfactual_files = get_finding_file_map(image_dir, COUNTERFACTUAL_DIRNAME, 'f', '_counterfactual.png')
	results = {}
	finding_key = finding.lower().replace(' ', '_')
	attroll_path = image_dir / ATTROLL_DIRNAME / attroll_files.get(finding_key, '')
	counterfactual_path = image_dir / COUNTERFACTUAL_DIRNAME / counterfactual_files.get(finding_key, '')
	for method, path in [('attroll', attroll_path), ('counterfactual', counterfactual_path)]:
		if path.exists() and path.name:
			heatmap = load_heatmap(path)
			mask = create_mask(heatmap.shape, spatial_prior)
			iou = compute_iou(heatmap, mask)
			hit, peak_loc = compute_pointing_game(heatmap, mask)
			results[method] = {'iou': iou, 'pointing_game_hit': bool(hit), 'peak_location': peak_loc}
		else:
			results[method] = {'iou': None, 'pointing_game_hit': None, 'peak_location': None}
	return results

def main():
	root = Path(__file__).parent
	for image_id in sorted(os.listdir(root)):
		image_dir = root / image_id
		if not image_dir.is_dir():
			continue
		summary_path = image_dir / 'summary.json'
		if summary_path.exists():
			with open(summary_path) as f:
				summary = json.load(f)
			for finding in summary.get('findings', []):
				spatial_prior = SPATIAL_PRIORS.get(finding)
				print(f"\nImage: {image_id}  |  Finding: {finding}")
				print("-" * 60)
				if spatial_prior:
					res = evaluate_heatmaps(image_dir, finding, spatial_prior)
					for method in ['attroll', 'counterfactual']:
						metrics = res[method]
						print(f"{method.title():<16} | IOU: {metrics['iou'] if metrics['iou'] is not None else 'N/A':<8} | Pointing Game: {str(metrics['pointing_game_hit']):<5} | Peak: {metrics['peak_location'] if metrics['peak_location'] is not None else 'N/A'}")
				else:
					print("No spatial prior defined.")
				print()

if __name__ == '__main__':
	main()
