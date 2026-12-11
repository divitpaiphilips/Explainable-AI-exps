# agent/pipeline_selftest.py

import subprocess
from agent.env_manager import EnvManager


def pipeline_self_test() -> bool:
    """
    Lightweight check: verify that pipeline.fivexai can be imported
    inside the venv.  Does NOT load the model or run inference.
    """
    print("[SELFTEST] Running pipeline integrity check...")
    env = EnvManager()
    py = env.get_python()

    code = (
        "import sys; sys.path.insert(0, '.');\n"
        "import importlib;\n"
        "mod = importlib.import_module('pipeline.fivexai');\n"
        "print('[SELFTEST] Import OK: pipeline.fivexai');\n"
        "exports = [n for n in dir(mod) if not n.startswith('_')];\n"
        "print(f'[SELFTEST] Exported names ({len(exports)}): {exports[:20]}');\n"
        "if hasattr(mod, 'XAI_METHODS'):\n"
        "    print(f'[SELFTEST] XAI methods: {mod.XAI_METHODS}');\n"
        "print('[SELFTEST] All import checks passed.')\n"
    )
    r = subprocess.run([py, "-c", code], capture_output=True, text=True)
    if r.stdout:
        for line in r.stdout.strip().splitlines():
            print(f"  {line}")
    if r.returncode != 0:
        if r.stderr:
            for line in r.stderr.strip().splitlines():
                print(f"  [ERR] {line}")
        return False
    return True
