"""Generate a validated Kaggle GPU Runner Notebook (kaggle/THGNN_AML_Kaggle_Runner.ipynb)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_kaggle_notebook(out_path: str | Path | None = None) -> Path:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# THGNN-AML: Full IBM `HI-Small` (5.08M Transactions) Kaggle GPU Runner\n\n"
            "This notebook runs the complete **4-Tier Benchmark + 3-Ablation Suite + 8-Typology Forensics** "
            "using pure-PyTorch Vectorized CSR Temporal Sampling and AMP `fp16` on Kaggle T4/P100 GPU.\n\n"
            "### Before Running:\n"
            "1. Enable **GPU (T4 x2 or P100)** under *Session Options -> Accelerator*.\n"
            "2. Attach the Kaggle dataset **IBM Transactions for Anti Money Laundering (AML)**.\n"
            "3. Upload `kaggle_src_bundle.zip` (generated via `python scripts/build_kaggle_bundle.py`) as a private Kaggle dataset named `thgnn-aml-src`, OR set `GITHUB_REPO_URL` below."
        ),
        nbf.v4.new_code_cell(
            "# 1. Environment & Hardware Verification\n"
            "import os, sys, torch, psutil\n"
            "print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())\n"
            "if torch.cuda.is_available():\n"
            "    print('GPU:', torch.cuda.get_device_name(0))\n"
            "print(f'RAM: {psutil.virtual_memory().total / 1e9:.1f} GB')"
        ),
        nbf.v4.new_code_cell(
            "# 2. Install lightweight missing deps (zero C++ wheel builds required)\n"
            "!pip install -q polars lightgbm pyyaml tqdm"
        ),
        nbf.v4.new_code_cell(
            "# 3. Mount src/ code from Kaggle dataset bundle or GitHub\n"
            "from pathlib import Path\n"
            "import zipfile, shutil\n\n"
            "WORK_DIR = Path('/kaggle/working/thgnn_aml')\n"
            "WORK_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "GITHUB_REPO_URL = 'https://github.com/dohoangminh-vn/KP-PTDL_Group14.git'\n"
            "bundles = list(Path('/kaggle/input').rglob('kaggle_src_bundle.zip'))\n"
            "if bundles:\n"
            "    with zipfile.ZipFile(bundles[0], 'r') as zf:\n"
            "        zf.extractall(WORK_DIR)\n"
            "    print('Extracted bundle from:', bundles[0])\n"
            "elif GITHUB_REPO_URL:\n"
            "    !git clone {GITHUB_REPO_URL} /kaggle/working/thgnn_aml_repo\n"
            "    WORK_DIR = Path('/kaggle/working/thgnn_aml_repo')\n"
            "else:\n"
            "    # Fallback if files were uploaded unzipped inside /kaggle/input/thgnn-aml-src/\n"
            "    src_candidates = list(Path('/kaggle/input').rglob('configs/default.yaml'))\n"
            "    if not src_candidates:\n"
            "        raise FileNotFoundError('Upload kaggle_src_bundle.zip or set GITHUB_REPO_URL!')\n"
            "    src_root = src_candidates[0].parent.parent\n"
            "    shutil.copytree(src_root / 'src', WORK_DIR / 'src', dirs_exist_ok=True)\n"
            "    shutil.copytree(src_root / 'configs', WORK_DIR / 'configs', dirs_exist_ok=True)\n\n"
            "os.chdir(WORK_DIR)\n"
            "sys.path.insert(0, str(WORK_DIR))\n"
            "print('Working dir ready:', os.getcwd())"
        ),
        nbf.v4.new_code_cell(
            "# 4. Locate IBM HI-Small dataset\n"
            "hi_files = list(Path('/kaggle/input').rglob('HI-Small_Trans.csv'))\n"
            "assert hi_files, 'HI-Small_Trans.csv not found under /kaggle/input!'\n"
            "print('Found IBM HI-Small at:', hi_files[0].parent)"
        ),
        nbf.v4.new_code_cell(
            "# 5. Run Full 5.08M Pipeline (4 Benchmark Tiers + 3 Ablations + Forensics)\n"
            "# Checkpoints are saved after each tier so re-running resumes automatically.\n"
            "from src.training.run_experiments import run_all_experiments\n\n"
            "results = run_all_experiments(mode='kaggle_full', resume=True)"
        ),
        nbf.v4.new_code_cell(
            "# 6. Export compact ~15MB results_bundle.zip back to /kaggle/working/\n"
            "import zipfile\n"
            "art_dir = Path('/kaggle/working/artifacts')\n"
            "bundle_out = Path('/kaggle/working/results_bundle.zip')\n\n"
            "with zipfile.ZipFile(bundle_out, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n"
            "    for sub in ['metrics', 'figures']:\n"
            "        p = art_dir / sub\n"
            "        if p.exists():\n"
            "            for f in p.rglob('*'):\n"
            "                if f.is_file():\n"
            "                    zf.write(f, f.relative_to(art_dir))\n"
            "    for fname in ['scaler.json', 'model_config.json']:\n"
            "        fpath = art_dir / fname\n"
            "        if fpath.exists():\n"
            "            zf.write(fpath, fname)\n"
            "    best_ckpt = art_dir / 'models' / 'thgnn_aml.pt'\n"
            "    if best_ckpt.exists():\n"
            "        zf.write(best_ckpt, 'models/thgnn_aml.pt')\n\n"
            "print(f'Exported {bundle_out} ({bundle_out.stat().st_size / (1024*1024):.2f} MB)')"
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    }
    nbf.validate(nb)
    target = Path(out_path) if out_path else PROJECT_ROOT / "kaggle" / "THGNN_AML_Kaggle_Runner.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return target


if __name__ == "__main__":
    p = generate_kaggle_notebook()
    print(f"Generated and validated Kaggle notebook: {p}")

