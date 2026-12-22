"""MatGraphVerify: neuro-symbolic and calibrated GNN verification for materials extraction."""

import tomllib
from importlib import metadata
from pathlib import Path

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
    """Resolve package version from pyproject.toml in editable checkouts or installed metadata."""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if pyproject.exists():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        version = data.get("project", {}).get("version")
        if isinstance(version, str) and version.strip():
            return version.strip()
    try:
        return metadata.version("matgraphverify")
    except metadata.PackageNotFoundError:
        return "0.2.0"


__version__ = _resolve_version()

__all__ = [
    "__version__",
    "ExtractedRecord",
    "IssueSeverity",
    "MethodFidelity",
    "PropertyType",
    "ValidationIssue",
    "VerificationResult",
    "VerificationStage",
]
