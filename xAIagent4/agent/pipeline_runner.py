import importlib
import subprocess
import sys
import traceback
from pathlib import Path

from agent.error_resolver import ErrorResolver
from agent import knowledge_base as kb

MAX_SELF_HEAL_RETRIES = 3


def _pip_install(spec: str):
    """Install a package into the running interpreter's environment."""
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", spec],
        capture_output=True, text=True,
    )
    print(f"[RUNNER] pip install {spec} -> rc={result.returncode}")
    if result.stdout:
        # Show last 2 lines (usually "Successfully installed ...")
        for line in result.stdout.strip().splitlines()[-2:]:
            print(f"  {line}")


def _stdlib_top_modules() -> set:
    """Return a set of top-level stdlib module names (cheap, cached)."""
    if hasattr(_stdlib_top_modules, "_cache"):
        return _stdlib_top_modules._cache
    try:
        # Python 3.10+
        from sys import stdlib_module_names
        result = set(stdlib_module_names)
    except ImportError:
        # Python 3.8/3.9 fallback
        import pkgutil
        result = {m.name for m in pkgutil.iter_modules() if m.module_finder is None} | {
            "os", "sys", "re", "json", "math", "io", "abc", "ast", "csv",
            "typing", "pathlib", "subprocess", "importlib", "collections",
            "functools", "itertools", "shutil", "tempfile", "uuid",
            "traceback", "dataclasses", "argparse", "logging", "copy",
            "hashlib", "base64", "threading", "multiprocessing", "signal",
            "socket", "http", "urllib", "email", "html", "xml",
            "unittest", "contextlib", "inspect", "string", "textwrap",
            "struct", "array", "queue", "heapq", "bisect", "enum",
            "weakref", "gc", "pickle", "shelve", "sqlite3", "zlib",
            "gzip", "bz2", "lzma", "zipfile", "tarfile", "stat",
            "glob", "fnmatch", "time", "datetime", "calendar",
            "pprint", "dis", "code", "codeop", "warnings", "atexit",
            "_thread", "posixpath", "genericpath", "posix",
            "_collections_abc", "_io", "_signal", "_abc",
            "encodings", "codecs", "_codecs", "_weakref",
        }
    _stdlib_top_modules._cache = result
    return result


def _flush_module_cache():
    """Purge ALL third-party cached modules so newly-installed packages
    are discoverable.  No hardcoded package names — uses stdlib list
    to keep only stdlib + builtins."""
    keep = _stdlib_top_modules() | {"agent"}
    to_remove = []
    for key in list(sys.modules):
        top = key.split(".")[0]
        # Keep stdlib, builtins, and our agent code
        if top in keep:
            continue
        # Keep low-level internal modules (start with _)
        # EXCEPT _transformers*, _accelerate* etc — those cache availability flags
        if top.startswith("_") and len(top) <= 3:
            continue
        to_remove.append(key)
    for key in to_remove:
        del sys.modules[key]
    importlib.invalidate_caches()
    print(f"[RUNNER] Flushed {len(to_remove)} cached modules")


class PipelineRunner:
    """
    Run the 4-XAI pipeline in-process.
    Model stays loaded across requests (lazy-loaded on first call).
    Auto-installs transitive dependencies that surface at load/run time.
    """

    def __init__(self):
        self._pipeline = None
        self._model = None
        self._projector = None
        self._resolver = ErrorResolver()
        self._guidance = []
        self._include_negative_heatmaps = False

    def _ensure_loaded(self):
        if self._pipeline is not None and self._model is not None:
            return
        self._guidance.append(kb.trigger_slow_model_load())
        for attempt in range(1, MAX_SELF_HEAL_RETRIES + 1):
            try:
                self._pipeline = importlib.import_module("pipeline.fivexai")
                self._model, self._projector = self._pipeline.load_model_once()
                return
            except Exception as exc:
                err_text = f"{exc}\n{traceback.format_exc()}"
                installed = self._auto_install_from_error(err_text)
                if not installed or attempt == MAX_SELF_HEAL_RETRIES:
                    raise
                # Flush stale caches so the retry sees the new package
                _flush_module_cache()
                self._pipeline = None
                print(f"[RUNNER] Retrying after auto-install (attempt {attempt})...")

    def _auto_install_from_error(self, err_text: str) -> bool:
        """Analyze an error and attempt to pip-install whatever is missing.
        Returns True if at least one package was installed."""
        fix = self._resolver.analyze(err_text)
        if not fix:
            return False

        installed_any = False

        # Handle explicit pip install specs (e.g. accelerate>=0.26.0)
        for spec in fix.get("install_specs", []):
            print(f"[RUNNER] Auto-installing transitive dependency: {spec}")
            _pip_install(spec)
            installed_any = True

        # Handle missing module errors
        for mod in fix.get("missing", []):
            top = mod.split(".")[0]
            print(f"[RUNNER] Auto-installing missing module: {top}")
            _pip_install(top)
            installed_any = True

        return installed_any

    def run_on(self, input_path: str, out_dir: str,
               include_negative_heatmaps: bool = False) -> dict:
        """
        Run the pipeline on a single image, folder of images, or JSONL.
        Returns dict with keys: stdout, stderr, guidance.
        Auto-heals transitive dependency errors by installing and retrying.
        """
        self._guidance = []  # reset per-request guidance
        self._include_negative_heatmaps = include_negative_heatmaps
        for attempt in range(1, MAX_SELF_HEAL_RETRIES + 1):
            try:
                stdout, stderr = self._run_on_inner(input_path, out_dir)
                return {
                    "stdout": stdout,
                    "stderr": stderr,
                    "guidance": list(self._guidance),
                }
            except Exception as exc:
                err_text = f"{exc}\n{traceback.format_exc()}"
                installed = self._auto_install_from_error(err_text)
                if not installed or attempt == MAX_SELF_HEAL_RETRIES:
                    return {
                        "stdout": "",
                        "stderr": f"Pipeline failed: {exc}",
                        "guidance": list(self._guidance),
                    }
                print(f"[RUNNER] Retrying pipeline after auto-install "
                      f"(attempt {attempt})...")
                _flush_module_cache()
                self._pipeline = None
                self._model = None
                self._projector = None
                self._ensure_loaded()

    def _run_on_inner(self, input_path: str, out_dir: str) -> tuple:
        self._ensure_loaded()
        p = Path(input_path)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        stdout_parts = []
        stderr_parts = []

        if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            try:
                pil = self._pipeline.load_image(p)
                sample_dir = out / p.stem
                sample_dir.mkdir(parents=True, exist_ok=True)
                count = self._pipeline.process_image(
                    self._model, pil, p, sample_dir,
                    gt_report="", projector=self._projector,
                    include_negative_heatmaps=self._include_negative_heatmaps,
                )
                stdout_parts.append(f"Processed {p.name}: {count} heatmaps")
                if count == 0:
                    self._guidance.append(kb.trigger_no_findings())
            except Exception as e:
                stderr_parts.append(f"Error processing {p.name}: {e}")

        elif p.is_dir():
            total = 0
            for img_file in sorted(p.iterdir()):
                if img_file.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    try:
                        pil = self._pipeline.load_image(img_file)
                        sample_dir = out / img_file.stem
                        sample_dir.mkdir(parents=True, exist_ok=True)
                        count = self._pipeline.process_image(
                            self._model, pil, img_file, sample_dir,
                            gt_report="", projector=self._projector,
                            include_negative_heatmaps=self._include_negative_heatmaps,
                        )
                        total += count
                    except Exception as e:
                        stderr_parts.append(f"Error processing {img_file.name}: {e}")
            stdout_parts.append(f"Processed folder: {total} total heatmaps")

        elif p.suffix.lower() == ".jsonl":
            try:
                data = self._pipeline.read_jsonl(p)
                total = 0
                for row in data:
                    img_name = row.get("image")
                    if not img_name:
                        continue
                    img_path = p.parent / "images" / img_name
                    if not img_path.exists():
                        stderr_parts.append(f"Image not found: {img_path}")
                        continue
                    pil = self._pipeline.load_image(img_path)
                    sample_dir = out / img_path.stem
                    sample_dir.mkdir(parents=True, exist_ok=True)
                    gt = self._pipeline._extract_gt_report(row)
                    count = self._pipeline.process_image(
                        self._model, pil, img_path, sample_dir,
                        gt_report=gt, projector=self._projector,
                        include_negative_heatmaps=self._include_negative_heatmaps,
                    )
                    total += count
                stdout_parts.append(f"Processed JSONL: {total} total heatmaps")
            except Exception as e:
                stderr_parts.append(f"Error processing JSONL: {e}")

        else:
            stderr_parts.append(f"Unsupported input type: {p.suffix}")

        return "\n".join(stdout_parts), "\n".join(stderr_parts)
