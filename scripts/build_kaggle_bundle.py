"""Package modular src/ and configs/ into a clean zip bundle for Kaggle upload."""

from __future__ import annotations

from pathlib import Path
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_kaggle_bundle(output_path: str | Path | None = None) -> Path:
    """Create kaggle_src_bundle.zip containing src/, configs/, and requirements.txt."""
    out = Path(output_path) if output_path else PROJECT_ROOT / "kaggle_src_bundle.zip"
    include_dirs = ["src", "configs"]
    include_files = ["requirements.txt", "pyproject.toml"]

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for d in include_dirs:
            folder = PROJECT_ROOT / d
            for path in sorted(folder.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and not path.suffix == ".pyc":
                    zf.write(path, path.relative_to(PROJECT_ROOT))
        for fname in include_files:
            fpath = PROJECT_ROOT / fname
            if fpath.exists():
                zf.write(fpath, fname)
    return out


if __name__ == "__main__":
    bundle = build_kaggle_bundle()
    print(f"Created Kaggle source bundle: {bundle} ({bundle.stat().st_size / 1024:.1f} KB)")

