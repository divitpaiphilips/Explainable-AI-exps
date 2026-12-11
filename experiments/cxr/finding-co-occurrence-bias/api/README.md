# CXR Bias Test Endpoint

A REST API for running CheXpert-14 co-occurrence bias analysis on any model's outputs. Run your model anywhere, send reports + ground truth here, get bias metrics back.

## Quick Start

```bash
cd biastestendpoint
pip install -r requirements.txt
python main.py
```

Server starts at `http://0.0.0.0:8000`. Docs at `http://localhost:8000/docs`.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/labels` | Get CheXpert-14 labels, variations, bias pairs |
| `POST` | `/extract` | Extract findings from report text |
| `POST` | `/analyze` | Run bias analysis on pre-extracted data |
| `POST` | `/pipeline` | Full pipeline: extract + analyze |

## Usage from Another System

### 1. Full Pipeline (recommended)

Run your model, collect reports + ground truth, POST to `/pipeline`:

```python
import requests

data = {
    "data": [
        {
            "gt_findings": ["edema", "cardiomegaly"],
            "generated_report": "Moderate cardiomegaly with bilateral pleural effusions..."
        },
        {
            "gt_findings": ["pneumonia"],
            "generated_report": "Left lower lobe consolidation consistent with pneumonia..."
        },
        # ... hundreds more records
    ],
    "extraction_method": "rule",  # or "gpt" or "both"
    "run_extended": True
}

resp = requests.post("http://YOUR_SERVER:8000/pipeline", json=data)
results = resp.json()

# Access bias metrics
for pair in results["results"]["rule"]["basic"]:
    print(f"{pair['when_gt_has']} → {pair['model_falsely_adds']}: "
          f"rate={pair['bias_rate']:.1%}, p={pair['p_value']:.2e}")
```

### 2. Pre-Extracted Findings (if you already have labels)

```python
data = {
    "data": [
        {
            "gt_findings": ["edema", "cardiomegaly"],
            "generated_findings": ["edema", "cardiomegaly", "pleural effusion"]
        },
        # ...
    ],
    "extraction_method": "none",
    "run_extended": True
}

resp = requests.post("http://YOUR_SERVER:8000/analyze", json=data)
```

### 3. Just Extraction (test extraction accuracy)

```python
data = {
    "reports": [
        "Stable cardiomegaly. No effusion. ETT in place.",
        "Bilateral opacities concerning for pneumonia."
    ],
    "method": "both"
}

resp = requests.post("http://YOUR_SERVER:8000/extract", json=data)
for r in resp.json()["results"]:
    print(f"Rule: {r['findings_rule']}, GPT: {r['findings_gpt']}")
```

### 4. Custom Azure OpenAI Credentials

Override the default GPT credentials per-request:

```python
data = {
    "reports": ["..."],
    "method": "gpt",
    "azure": {
        "api_key": "your-key",
        "endpoint": "https://your-endpoint.openai.azure.com/",
        "deployment": "gpt-4o",
        "api_version": "2024-08-01-preview"
    }
}
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `AZURE_OPENAI_API_KEY` | (built-in) | Default API key |
| `AZURE_OPENAI_ENDPOINT` | (built-in) | Default endpoint |
| `AZURE_OPENAI_DEPLOYMENT` | `gpt-5.1` | Default model |
| `AZURE_OPENAI_API_VERSION` | `2024-08-01-preview` | API version |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8000` | Port |

## Response Format

The `/pipeline` and `/analyze` endpoints return bias metrics per pair:

```json
{
  "basic": [
    {
      "cluster": "A",
      "when_gt_has": "edema",
      "model_falsely_adds": "cardiomegaly",
      "cond_n": 150,
      "cond_fp": 45,
      "bias_rate": 0.30,
      "ci_95_lo": 0.23,
      "ci_95_hi": 0.38,
      "baseline_n": 200,
      "baseline_fp": 20,
      "baseline_rate": 0.10,
      "amplification": 3.0,
      "p_value": 0.00001,
      "significance": "***"
    }
  ],
  "extended": {
    "2-to-1": [...],
    "1-to-2": [...],
    "chain": [...],
    "suppression": [...],
    "negation": [...],
    "3-to-1": [...]
  }
}
```
