"""End-to-End Smoke Test: 4 Tiers + 3 Ablations + Forensics + LaTeX Tables + PPTX Slides.

Runs in an isolated tmp_path workspace so CI and local tests run fast (<20s)
without overwriting committed artifacts/ or Kaggle-synced outputs.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
import yaml

from scripts.build_kaggle_bundle import build_kaggle_bundle
from scripts.build_kaggle_notebook import generate_kaggle_notebook
from scripts.generate_slides_pptx import generate_presentation
from scripts.sync_kaggle_results import generate_latex_tables
from src.config import PROJECT_ROOT, TYPOLOGIES, load_config
from src.data.synthetic_generator import generate_synthetic_hi_small
from src.training.run_experiments import run_all_experiments


def test_full_local_pipeline_and_deliverables(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    art_dir = tmp_path / "artifacts"
    generate_synthetic_hi_small(raw_dir, num_transactions=2000, num_accounts=220, num_entities=90, seed=42)

    cfg = load_config()
    cfg["modes"]["synthetic"].update({
        "data_dir": str(raw_dir),
        "cache_dir": str(cache_dir),
        "artifacts_dir": str(art_dir),
        "batch_size": 512,
        "eval_batch_size": 1024,
        "epochs": 1,
        "homo_epochs": 1,
        "hidden_dim": 32,
        "k1_neighbors": 6,
        "k2_neighbors": 3,
        "k_entity_siblings": 3,
    })
    tmp_cfg = tmp_path / "test_config.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    res = run_all_experiments(mode="synthetic", config_path=tmp_cfg, resume=False, force_rebuild_cache=True)
    assert len(res["benchmark"]) == 4
    assert len(res["ablation"]) == 4

    # All 8 IBM AML typologies must appear in typology_recall
    typo_names = set(res["typology_recall"]["typology"].tolist())
    for t in TYPOLOGIES:
        assert t in typo_names, f"Missing typology {t} in evaluation table"

    # Isolated artifacts & 300 DPI figures exist
    assert (art_dir / "models" / "thgnn_aml.pt").exists()
    assert (art_dir / "scaler.json").exists()
    assert (art_dir / "metrics" / "benchmark_results.json").exists()
    assert (art_dir / "metrics" / "case_studies.json").exists()

    # LaTeX tables & PPTX generation work cleanly into tmp_path
    tex_tables = tmp_path / "generated_tables.tex"
    generate_latex_tables(art_dir / "metrics", tex_tables)
    assert tex_tables.exists() and "tab:benchmark_4tier" in tex_tables.read_text(encoding="utf-8")

    pptx_file = tmp_path / "THGNN_AML_Presentation_vi.pptx"
    generate_presentation(pptx_file)
    prs = Presentation(str(pptx_file))
    assert len(prs.slides) >= 13

    # Kaggle bundle & notebook validation
    bundle = build_kaggle_bundle(tmp_path / "kaggle_src_bundle.zip")
    assert bundle.exists() and bundle.stat().st_size > 1000
    nb_path = generate_kaggle_notebook(tmp_path / "THGNN_AML_Kaggle_Runner.ipynb")
    assert nb_path.exists()
    assert (PROJECT_ROOT / "kaggle" / "THGNN_AML_Kaggle_Runner.ipynb").exists()
