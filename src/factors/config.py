import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataConfig:
    raw: dict
    data_dir: Path
    reports_dir: Path

    def __getitem__(self, section: str) -> dict:
        return self.raw[section]


def _resolve(path: str | Path, root: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else root / path


def load_data_config(path: Path | None = None, root: Path = ROOT) -> DataConfig:
    path = path or root / "config" / "data.toml"
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    data_dir = os.getenv("FACTOR_DATA_DIR") or raw["paths"]["data_dir"]
    return DataConfig(
        raw=raw,
        data_dir=_resolve(data_dir, root),
        reports_dir=_resolve(raw["paths"]["reports_dir"], root),
    )


def repo_path(relative: str) -> Path:
    return _resolve(relative, ROOT)
