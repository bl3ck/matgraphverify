"""MatGraphVerify: neuro-symbolic and calibrated GNN verification for materials extraction."""

import tomllib
from importlib import metadata
from pathlib import Path

from matgraphverify.agent_env import (
    EnvTask,
    EpisodeResult,
    MatPhysEnv,
    SocraticHint,
    StepObservation,
)
from matgraphverify.schemas import (
    ExtractedRecord,
    IssueSeverity,
    MethodFidelity,
    PropertyType,
    ValidationIssue,
    VerificationResult,
    VerificationStage,
)


def _resolve_version() -> str:
    """Resolve package version from git tags (setuptools-scm), installed metadata, or fallback."""
    repo_root = Path(__file__).resolve().parents[2]
    pyproject = repo_root / "pyproject.toml"
    fallback = "0.3.0"
    if pyproject.exists():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        configured = data.get("tool", {}).get("setuptools_scm", {}).get("fallback_version")
        if isinstance(configured, str) and configured.strip():
            fallback = configured.strip()

    if (repo_root / ".git").exists():
        try:
            from setuptools_scm import get_version

            return get_version(root=str(repo_root), fallback_version=fallback)
        except Exception:
            return fallback

    try:
        return metadata.version("matgraphverify")
    except metadata.PackageNotFoundError:
        return fallback


__version__ = _resolve_version()

__all__ = [
    "__version__",
    "EnvTask",
    "EpisodeResult",
    "ExtractedRecord",
    "IssueSeverity",
    "MatPhysEnv",
    "MethodFidelity",
    "PropertyType",
    "SocraticHint",
    "StepObservation",
    "ValidationIssue",
    "VerificationResult",
    "VerificationStage",
]
