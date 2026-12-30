"""Discover build prerequisites before downloading data or starting a model."""

from pathlib import Path
import shutil
import subprocess

from assets import installed, inventory
from runtime import CUDA
from suite import SPEC

PROFILES = {
    "static": ("3.10", "2.4.0", "0.19.0", "cu121"),
    "dynamic": ("3.12", "2.8.0", "0.23.0", "cu128"),
    "feedforward": ("3.10", "2.6.0", "0.21.0", "cu124"),
}


def required_profiles(tasks):
    families = {"static", *(SPEC[t][2] for t in tasks)}
    return [key for key in PROFILES if key in families]


def system_issues(version):
    exe = Path("/usr/bin/python" + version)
    if not exe.is_file():
        return [f"missing {exe}"]
    probe = """import importlib.util, sysconfig
from pathlib import Path
if importlib.util.find_spec("ensurepip") is None:
    print("venv cannot seed pip")
if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
    print("missing Python.h")
"""
    result = subprocess.run([exe, "-IB", "-c", probe], text=True, capture_output=True)
    return (
        result.stdout.splitlines()
        if not result.returncode
        else ["interpreter check failed"]
    )


def choose_provider(version, preference):
    issues = [] if preference == "uv" else system_issues(version)
    if preference != "uv" and not issues:
        return "system"
    if preference != "system" and shutil.which("uv"):
        return "uv"
    reason = ", ".join(issues) if issues else "uv is missing from PATH"
    raise ValueError(
        f"Python {version} build prerequisites missing ({reason}). "
        f"Install python{version}, python{version}-venv and python{version}-dev "
        "under /usr, or install uv on PATH and select --python-provider uv."
    )


def check_build(profiles, preference="auto"):
    """Check all requested profiles first. Already installed packages need no compiler."""
    providers = {}
    failures = []
    entries = inventory()
    for name in profiles:
        key = "env-" + name
        if installed(key, entries[key]):
            print(f"{name}  already installed")
            continue
        version = PROFILES[name][0]
        try:
            provider = choose_provider(version, preference)
            providers[name] = provider
            print(f"{name}  Python {version} via {provider}")
        except ValueError as error:
            failures.append(f"{name}  {error}")
    if providers:
        for tool in ("gcc", "g++"):
            if not shutil.which(tool):
                failures.append(f"Missing {tool} on PATH")
        if not (CUDA / "bin/nvcc").is_file():
            failures.append("Missing nvcc. Set RSI_CUDA to the full CUDA toolkit root.")
    if failures:
        raise ValueError("\n".join(failures))
    return providers
