import ast
import json
import os
from pathlib import Path
from typing import Iterable, Set, List

PY_LIKE_EXTS = {".py", ".pyw", ".pyi"}
OTHER_PARSE_TARGETS = {".ipynb"}
REQ_FILES = {
    "requirements.txt", "requirements-dev.txt", "requirements.lock",
    "pyproject.toml", "setup.cfg", "environment.yml", "environment.yaml"
}

class DependencyScanner:
    def __init__(self, root: str = ".", ignore_dirs: Iterable[str] = ()):
        self.root = Path(root).resolve()
        self.ignore_dirs = set(ignore_dirs)
        self.ignore_dirs |= {".git", "__pycache__", "node_modules", "workspace", "dist", "build", ".venv", "venv", "env"}
        self._load_agentignore()

    def _load_agentignore(self):
        f = self.root / ".agentignore"
        if not f.exists():
            return
        for line in f.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.endswith("/"):
                self.ignore_dirs.add(s[:-1])

    def scan(self, paths: Iterable[str] = None) -> List[str]:
        paths = list(paths) if paths else [str(self.root)]
        mods: Set[str] = set()
        for p in paths:
            base = Path(p)
            base = (self.root / base).resolve() if not base.is_absolute() else base
            if base.is_file():
                mods |= self._scan_file(base)
            elif base.is_dir():
                for fp in self._iter_files(base):
                    mods |= self._scan_file(fp)
        # return top-level module names (still raw; we'll verify/import later)
        return sorted({m.split(".")[0] for m in mods if m})

    def _iter_files(self, base: Path):
        for root, dirs, files in os.walk(base):
            # prune ignored
            for d in list(dirs):
                if d in self.ignore_dirs or d.startswith(".") and d != ".":
                    dirs.remove(d)
            for f in files:
                yield Path(root) / f

    def _scan_file(self, fp: Path) -> Set[str]:
        ext = fp.suffix.lower()
        try:
            if ext in PY_LIKE_EXTS:
                return self._parse_python(fp)
            if ext in OTHER_PARSE_TARGETS:
                return self._parse_ipynb(fp)
            if fp.name in REQ_FILES:
                return self._parse_manifest(fp)
        except Exception:
            pass
        return set()

    def _parse_python(self, fp: Path) -> Set[str]:
        mods: Set[str] = set()
        src = fp.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for n in node.names:
                        mods.add(n.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods.add(node.module)
        except Exception:
            # minimal regex fallback (only if AST fails)
            import re
            for m in re.finditer(r"^(?:from\s+([A-Za-z0-9_\.]+)\s+import|import\s+([A-Za-z0-9_\.]+))",
                                 src, re.MULTILINE):
                pkg = m.group(1) or m.group(2)
                if pkg:
                    mods.add(pkg)
        return mods

    def _parse_ipynb(self, fp: Path) -> Set[str]:
        mods: Set[str] = set()
        nb = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            # very small regex
            import re
            for m in re.finditer(r"^(?:from\s+([A-Za-z0-9_\.]+)\s+import|import\s+([A-Za-z0-9_\.]+))",
                                 src, re.MULTILINE):
                pkg = m.group(1) or m.group(2)
                if pkg:
                    mods.add(pkg)
        return mods

    def _parse_manifest(self, fp: Path) -> Set[str]:
        # Best-effort: split on version specifiers/extras
        mods: Set[str] = set()
        name = fp.name
        txt = fp.read_text(encoding="utf-8", errors="ignore")

        def _norm(line: str) -> str:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("-e "):
                return ""
            for sep in ["==", ">=", "<=", "~=", ">", "<", "!="]:
                if sep in line:
                    line = line.split(sep, 1)[0]
                    break
            if "[" in line:
                line = line.split("[", 1)[0]
            return line.strip()

        if name.startswith("requirements"):
            for ln in txt.splitlines():
                pkg = _norm(ln)
                if pkg:
                    mods.add(pkg)

        elif name in {"environment.yml", "environment.yaml"}:
            in_deps = False; in_pip = False
            for ln in txt.splitlines():
                s = ln.strip()
                if s.startswith("dependencies:"):
                    in_deps = True; in_pip = False; continue
                if in_deps and s.startswith("- pip:"):
                    in_pip = True; continue
                if (in_deps or in_pip) and s.startswith("- "):
                    pkg = _norm(s[2:])
                    if pkg:
                        mods.add(pkg)

        elif name == "setup.cfg":
            import re
            m = re.search(r"install_requires\s*=\s*(.+?)(?:\n\[|\Z)", txt, flags=re.S)
            if m:
                block = m.group(1)
                for ln in block.splitlines():
                    pkg = _norm(ln)
                    if pkg:
                        mods.add(pkg)

        elif name == "pyproject.toml":
            import re
            for m in re.finditer(r"dependencies\s*=\s*\[(.*?)\]", txt, flags=re.S):
                block = m.group(1)
                for s in re.findall(r"['\"]([^'\"]+)['\"]", block):
                    pkg = _norm(s)
                    if pkg:
                        mods.add(pkg)
        return mods
