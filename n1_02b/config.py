"""Environment-backed runtime configuration for N1-02B 3D Annotation Studio."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any


def _parse_int(raw: str | None, default: int, *, minimum: int = 0) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return val if val >= minimum else default


def _parse_roots(raw: str | None) -> tuple[Path, ...]:
    if raw is None or not raw.strip():
        return ()
    parts = [p.strip() for p in raw.split(os.pathsep) if p.strip()]
    return tuple(Path(p).expanduser().resolve() for p in parts)


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration resolved from environment and CLI overrides."""

    host: str = "127.0.0.1"
    port: int = 8080
    db_path: Path = Path("data/studio.sqlite3")
    data_root: Path = Path("data/nuscenes-mini")
    sample_dir: Path = Path("data/sample-nuscenes")
    default_stride: int = 1
    max_points_3d: int = 50000
    allowed_ingest_roots: tuple[Path, ...] = ()
    log_format: str = "text"


def load_config(**overrides: Any) -> AppConfig:
    """Load AppConfig from environment variables with optional keyword overrides."""
    log_fmt = (os.environ.get("N1_LOG_FORMAT") or "text").strip().lower()
    if log_fmt not in ("text", "json"):
        log_fmt = "text"

    base: dict[str, Any] = {
        "host": (os.environ.get("N1_HOST") or "127.0.0.1").strip() or "127.0.0.1",
        "port": _parse_int(os.environ.get("N1_PORT"), 8080, minimum=0),
        "db_path": Path((os.environ.get("N1_DB_PATH") or "data/studio.sqlite3").strip()),
        "data_root": Path((os.environ.get("N1_DATA_ROOT") or "data/nuscenes-mini").strip()),
        "sample_dir": Path((os.environ.get("N1_SAMPLE_DIR") or "data/sample-nuscenes").strip()),
        "default_stride": _parse_int(os.environ.get("N1_DEFAULT_STRIDE"), 1, minimum=1),
        "max_points_3d": _parse_int(os.environ.get("N1_MAX_POINTS_3D"), 50000, minimum=100),
        "allowed_ingest_roots": _parse_roots(os.environ.get("N1_ALLOWED_INGEST_ROOTS")),
        "log_format": log_fmt,
    }
    for key, val in overrides.items():
        if val is not None and key in base:
            if key in ("db_path", "data_root", "sample_dir"):
                base[key] = Path(val)
            elif key == "allowed_ingest_roots":
                base[key] = tuple(Path(p).expanduser().resolve() for p in val)
            else:
                base[key] = val
    return AppConfig(**base)
