import os
import subprocess
import sys
from typing import Iterable, List, Set

from dotenv import load_dotenv
from agent.env_manager import EnvManager, VENV_PATH
from agent.dependency_scanner import DependencyScanner
from agent.error_resolver import ErrorResolver


def _unique(seq: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in seq:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def try_import(env: EnvManager, name: str) -> bool:
    return env.import_works(name.split(".")[0])


_KNOWN_MAPPINGS = {
    "cv2": "opencv-python-headless",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
    "gi": "PyGObject",
    "attr": "attrs",
    "bs4": "beautifulsoup4",
    "yaml": "pyyaml",
    "serial": "pyserial",
    "usb": "pyusb",
    "wx": "wxPython",
    "Crypto": "pycryptodome",
}


def _candidates(name: str) -> List[str]:
    """Generate candidate distribution names for a given import name."""
    # Fast-path: use known import→package mapping when available
    if name in _KNOWN_MAPPINGS:
        return [_KNOWN_MAPPINGS[name]]

    n = name.lower()
    cands = [name]
    if n != name:
        cands.append(n)
    cands.extend([
        n.replace("_", "-"),
        n.replace("-", "_"),
        n.replace("_", ""),
        f"{n}-python",
        f"python-{n}",
        n.capitalize(),
        f"Py{n.capitalize()}",
        f"py{n}",
        f"lib{n}",
    ])
    return _unique(cands)


# Packages where the non-headless variant conflicts with the headless one
_HEADLESS_CONFLICTS = {
    "cv2": ("opencv-python", "opencv-python-headless"),
}


def smart_install(env: EnvManager, import_name: str) -> bool:
    """
    Install a module without hardcoded mappings:
    1) Verify import first (skip if already present)
    2) Try installing with various name variants
    3) After each install attempt, verify by importing
    """
    top = import_name.split(".")[0]
    if try_import(env, top):
        return True

    # Handle headless/non-headless conflicts (e.g. opencv-python vs opencv-python-headless)
    if top in _HEADLESS_CONFLICTS:
        bad, good = _HEADLESS_CONFLICTS[top]
        env.pip(["uninstall", "-y", bad], capture=True)
        env.install(good)
        if try_import(env, top):
            return True

    for candidate in _candidates(top):
        env.install(candidate)
        if try_import(env, top):
            return True

    return False


def install_missing(env: EnvManager, name: str) -> bool:
    """Install a missing dependency name from resolver output.

    Resolver "missing" entries may be either import names (e.g. cv2)
    or package names (e.g. python-multipart). For package-like names,
    install directly to avoid invalid smart-install permutations.
    """
    token = (name or "").strip().split(".")[0]
    if not token:
        return False

    if any(ch in token for ch in "-<>="):
        env.install(token)
        return True

    if smart_install(env, token):
        return True

    env.install(token)
    return True


def validate_pipeline_imports(env: EnvManager) -> subprocess.CompletedProcess:
    """Validate that pipeline/fivexai.py can be imported inside the venv."""
    code = (
        "import sys; sys.path.insert(0, '.'); "
        "from pipeline.fivexai import XAI_METHODS; "
        "print('Pipeline OK, methods:', XAI_METHODS)"
    )
    return env.run_in_venv(code)


def check_transitive_deps(env: EnvManager, resolver: ErrorResolver):
    """Use `pip check` to find unsatisfied transitive dependencies
    and auto-install them via the Azure OpenAI error resolver."""
    print("[AGENT] Checking transitive dependencies (pip check)...")
    for _round in range(3):
        result = env.pip(["check"], capture=True)
        combined = (result.stdout or "") + "\n" + (result.stderr or "")
        if result.returncode == 0:
            print("  All transitive dependencies satisfied.")
            return
        print(f"  pip check found issues (round {_round + 1}):")
        for line in combined.strip().splitlines()[:5]:
            print(f"    {line}")
        fix = resolver.analyze(combined)
        if not fix:
            print("  Azure OpenAI could not extract actionable fixes.")
            break
        installed_any = False
        for spec in fix.get("install_specs", []):
            print(f"  Auto-installing: {spec}")
            env.install(spec)
            installed_any = True
        for miss in fix.get("missing", []):
            print(f"  Auto-installing missing: {miss}")
            install_missing(env, miss)
            installed_any = True
        if not installed_any:
            print("  No packages to install from Azure response.")
            break
    else:
        print("  Some transitive deps may still be unsatisfied.")


class Agent:
    def start(self):
        # Load environment variables from .env file
        load_dotenv()

        env = EnvManager()
        scan = DependencyScanner(root=".")
        resolver = ErrorResolver()

        # 1) Create / reuse venv
        env.create()

        # Default to fast startup for normal restarts.
        # Set AGENT_FULL_BOOTSTRAP=1 to force dependency re-scan and model probing.
        full_bootstrap = os.environ.get("AGENT_FULL_BOOTSTRAP", "0") == "1"

        if full_bootstrap:
            # 2) Phase 1: use pipreqs for smart import→distribution resolution
            #    pipreqs maintains a mapping DB (PIL→Pillow, cv2→opencv-python, etc.)
            print("[AGENT] Phase 1: Auto-detecting requirements with pipreqs...")
            env.install("pipreqs")
            pipreqs_bin = os.path.join(VENV_PATH, "bin", "pipreqs")
            pipreqs_out = os.path.join("workspace", "auto_requirements.txt")
            r = subprocess.run(
                [pipreqs_bin, "--savepath", pipreqs_out,
                 "--force", "--mode", "no-pin",
                 "--ignore", "workspace,__pycache__,.git,node_modules",
                 "."],
                capture_output=True, text=True,
            )
            if r.returncode == 0 and os.path.exists(pipreqs_out):
                # Install torch/torchvision with CUDA support FIRST,
                # before the generic requirements (which would pull CPU-only).
                print("[AGENT] Installing PyTorch with CUDA support...")
                env.pip(["install", "torch", "torchvision",
                         "--index-url", "https://download.pytorch.org/whl/cu121"])
                print("[AGENT] Installing auto-detected requirements...")
                env.pip(["install", "-r", pipreqs_out])
            else:
                print("[AGENT] pipreqs could not generate requirements, "
                      "falling back to smart install only.")
                if r.stderr:
                    print(f"  pipreqs stderr: {r.stderr.strip()[:200]}")

            # 3) Phase 2: install scanned dependencies for ALL project files
            #    (including agent/*.py which needs fastapi, uvicorn, etc.)
            raw_deps = scan.scan(paths=["."])
            print(f"[SCAN] Discovered {len(raw_deps)} imports: {raw_deps}")

            # Auto-detect local packages to skip (directories with __init__.py)
            skip = {"__future__", "builtins"}
            for entry in os.listdir("."):
                init = os.path.join(entry, "__init__.py")
                if os.path.isdir(entry) and os.path.exists(init):
                    skip.add(entry)
            print(f"[AGENT] Local packages (skipping): {skip}")

            for name in raw_deps:
                if name in skip:
                    continue
                ok = smart_install(env, name)
                if not ok:
                    print(f"[WARN] Could not resolve '{name}'. "
                          "May be a local module or optional dependency.")

            # 5) Validate pipeline imports inside the venv
            print("[AGENT] Validating pipeline imports...")
            result = validate_pipeline_imports(env)
            if result.stdout:
                print(f"  {result.stdout.strip()}")
            if result.returncode != 0:
                print("[AGENT] Pipeline import validation failed.")
                if result.stderr:
                    print(f"  {result.stderr.strip()}")
                fix = resolver.analyze(result.stderr or "")
                if fix:
                    for miss in fix.get("missing", []):
                        install_missing(env, miss)
                    for spec in fix.get("install_specs", []):
                        env.install(spec)
                    result2 = validate_pipeline_imports(env)
                    if result2.returncode != 0:
                        print("[AGENT] Still failing after auto-install:")
                        if result2.stderr:
                            print(f"  {result2.stderr.strip()}")
                        print("[AGENT] Proceeding; errors may surface at request time.")
                    else:
                        print("[AGENT] Pipeline imports OK after fixes.")

            # 5b) Use pip check to find & install unsatisfied transitive deps
            check_transitive_deps(env, resolver)

            # 5c) Probe model-loading code path to catch optional deps
            #     Calls the pipeline's own load function — fully generic,
            #     ErrorResolver handles whatever errors surface
            print("[AGENT] Probing model-loading dependencies...")
            probe_code = (
                "import sys; sys.path.insert(0, '.'); "
                "from pipeline.fivexai import load_model_once; "
                "load_model_once(); "
                "print('Model probe OK')"
            )
            for _probe_attempt in range(3):
                probe_r = env.run_in_venv(probe_code)
                if probe_r.returncode == 0:
                    print(f"  {(probe_r.stdout or '').strip()}")
                    break
                probe_err = (probe_r.stderr or "") + "\n" + (probe_r.stdout or "")
                print(f"  Probe issue: {probe_err.strip()[:300]}")
                fix = resolver.analyze(probe_err)
                if fix and (fix.get("install_specs") or fix.get("missing")):
                    for spec in fix.get("install_specs", []):
                        print(f"  Auto-installing: {spec}")
                        env.install(spec)
                    for miss in fix.get("missing", []):
                        install_missing(env, miss)
                else:
                    print("[AGENT] Could not auto-resolve probe failure; "
                          "runtime self-healing will retry.")
                    break
        else:
            print("[AGENT] Fast startup enabled (set AGENT_FULL_BOOTSTRAP=1 to force full dependency bootstrap).")

        # 6) Lightweight self-test (import check, no model loading)
        from agent.pipeline_selftest import pipeline_self_test
        if not pipeline_self_test():
            print("[AGENT] Pipeline self-test FAILED. "
                  "Check missing dependencies and restart.")
            return

        # 7) Launch API server (inside the venv)
        #    Ensure uvicorn is available (invoked via `python -m`, not imported)
        if not env.import_works("uvicorn"):
            smart_install(env, "uvicorn")

        # 7b) Pre-flight: try importing the API app to catch startup errors
        #     (e.g. missing python-multipart) before launching uvicorn
        preflight_code = (
            "import sys; sys.path.insert(0, '.'); "
            "from agent.api_service import app; "
            "print('API preflight OK')"
        )
        for _preflight in range(3):
            pf = env.run_in_venv(preflight_code)
            if pf.returncode == 0:
                print(f"  {(pf.stdout or '').strip()}")
                break
            pf_err = (pf.stderr or "") + "\n" + (pf.stdout or "")
            print(f"[AGENT] API preflight failed:\n  {pf_err.strip()[:500]}")
            fix = resolver.analyze(pf_err)
            if fix and (fix.get("install_specs") or fix.get("missing")):
                for spec in fix.get("install_specs", []):
                    print(f"  Auto-installing: {spec}")
                    env.install(spec)
                for miss in fix.get("missing", []):
                    install_missing(env, miss)
            else:
                print("[AGENT] Could not auto-resolve preflight failure.")
                break

        port = os.environ.get("PORT", "8081")
        print(f"[AGENT] Starting API server on http://0.0.0.0:{port} ...")
        subprocess.run([
            sys.executable, "-m", "uvicorn",
            "agent.api_service:app",
            "--host", "0.0.0.0",
            "--port", port,
        ])


if __name__ == "__main__":
    Agent().start()
