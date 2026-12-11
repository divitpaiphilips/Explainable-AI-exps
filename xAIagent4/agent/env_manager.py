import os
import sys
import subprocess

VENV_PATH = "workspace/venv"

class EnvManager:
    def __init__(self):
        self._py = None

    def get_python(self):
        """Get a working Python executable, preferring venv but falling back to sys.executable."""
        if self._py:
            return self._py

        venv_py = os.path.join(VENV_PATH, "bin", "python")

        # Try venv python first
        if os.path.exists(venv_py):
            try:
                subprocess.run([venv_py, "--version"], capture_output=True, check=True, timeout=5)
                self._py = venv_py
                return venv_py
            except (subprocess.CalledProcessError, FileNotFoundError, OSError):
                print(f"[ENV] venv python at {venv_py} is not functional, falling back to system Python")

        # Fall back to system Python
        self._py = sys.executable
        return sys.executable

    def create(self):
        os.makedirs("workspace", exist_ok=True)
        if not os.path.exists(VENV_PATH):
            print("[ENV] Creating new venv...")
            subprocess.run([sys.executable, "-m", "venv", VENV_PATH], check=True)
        else:
            print("[ENV] Using existing venv.")

        print("[ENV] Upgrading pip/setuptools/wheel...")
        self.pip(["install", "--upgrade", "pip", "setuptools", "wheel"])

    def pip(self, args, capture=False):
        """Run pip inside the venv; returns CompletedProcess."""
        py = self.get_python()
        kwargs = {"text": True}
        if capture:
            kwargs["capture_output"] = True
        return subprocess.run([py, "-m", "pip"] + args, **kwargs)

    def install(self, package_or_spec: str):
        """Install a single package (or spec like 'foo>=1.2')."""
        print(f"[ENV] Installing {package_or_spec}")
        return self.pip(["install", package_or_spec])

    def install_all(self, packages):
        for p in packages:
            self.install(p)

    def import_works(self, module_name: str) -> bool:
        """Check if 'import <module_name>' succeeds INSIDE the venv."""
        py = self.get_python()
        r = subprocess.run(
            [py, "-c", f"import {module_name}"],
            capture_output=True, text=True
        )
        return r.returncode == 0

    def run_in_venv(self, code: str) -> subprocess.CompletedProcess:
        """Run arbitrary Python code inside the venv."""
        py = self.get_python()
        return subprocess.run([py, "-c", code], capture_output=True, text=True)
