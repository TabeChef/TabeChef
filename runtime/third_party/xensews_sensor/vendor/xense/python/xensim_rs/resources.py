import os
from pathlib import Path
from typing import Union


_Path = Union[str, os.PathLike[str]]


def asset_path(relative_path: _Path) -> Path:
    """Return the path of a resource bundled with xensim-rs."""
    package_dir = Path(__file__).resolve().parent
    source_root = package_dir.parents[1]
    asset_dir = (
        source_root / "assets"
        if (source_root / "Cargo.toml").is_file()
        else package_dir / "assets"
    )
    return asset_dir / relative_path
