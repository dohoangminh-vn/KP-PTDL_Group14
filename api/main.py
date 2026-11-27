"""FastAPI real-time stateful transaction scoring & laundering simulation API."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.state_store import DynamicGraphStateStore
from src.config import PROJECT_ROOT

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
_store: DynamicGraphStateStore | None = None


def get_store() -> DynamicGraphStateStore:
    global _store
    if _store is None:
        _store = DynamicGraphStateStore(artifacts_dir=ARTIFACTS_DIR)
    return _store


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_store()
    yield


app = FastAPI(
    title="THGNN-AML Real-Time Scoring & Forensic API",
    version="1.0.0",
    description="Stateful Temporal Heterogeneous GNN scoring service for multi-channel AML detection.",
    lifespan=lifespan,
)


class TransactionScoreRequest(BaseModel):
    src_account: str = Field(..., examples=["80001A2B"])
    dst_account: str = Field(..., examples=["80009F10"])
    src_bank: str = Field("101", examples=["101"])
    dst_bank: str = Field("105", examples=["105"])
    src_entity: str | None = Field(None, examples=["ENT_SHELL_01"])
    dst_entity: str | None = Field(None, examples=["ENT_SHELL_01"])
    amount_paid: float = Field(..., gt=0.0, examples=[18500.0])
    payment_currency: str = Field("US Dollar", examples=["US Dollar"])
    amount_received: float | None = Field(None, gt=0.0)
    receiving_currency: str | None = Field(None)
    payment_format: str = Field("Wire", examples=["Wire"])
    ts_sec: int | None = Field(None, description="Unix timestamp in seconds")


class AttackSimulationRequest(BaseModel):
    scenario: str = Field(
        "cross_channel_scatter_gather",
        description="Scenario name: cross_channel_scatter_gather | shell_entity_cycle",
    )


@app.get("/health")
def health() -> dict[str, Any]:
    store = get_store()
    return {
        "status": "ok",
        "model_loaded": store.model is not None,
        "threshold": store.threshold,
        "buffer_size": len(store.edges_by_id),
    }


@app.post("/api/v1/transactions/score")
def score_transaction(req: TransactionScoreRequest) -> dict[str, Any]:
    store = get_store()
    payload = req.model_dump()
    if payload["amount_received"] is None:
        payload["amount_received"] = payload["amount_paid"]
    if payload["receiving_currency"] is None:
        payload["receiving_currency"] = payload["payment_currency"]
    return store.score_and_ingest(payload)


@app.post("/api/v1/simulations/attack")
def simulate_attack(req: AttackSimulationRequest) -> dict[str, Any]:
    store = get_store()
    return store.simulate_attack_sequence(scenario=req.scenario)


@app.post("/api/v1/state/reset")
def reset_state() -> dict[str, Any]:
    store = get_store()
    store.reset()
    return {"status": "reset", "buffer_size": 0}


@app.get("/api/v1/metrics/benchmark")
def get_benchmark_metrics() -> dict[str, Any]:
    bench_path = ARTIFACTS_DIR / "metrics" / "benchmark_results.json"
    abl_path = ARTIFACTS_DIR / "metrics" / "ablation_results.json"
    if not bench_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark metrics not generated yet.")
    with bench_path.open("r", encoding="utf-8") as f:
        bench = json.load(f)
    abl = []
    if abl_path.exists():
        with abl_path.open("r", encoding="utf-8") as f:
            abl = json.load(f)
    return {"benchmark": bench, "ablation": abl}


@app.get("/api/v1/forensics/case-studies")
def get_case_studies() -> list[dict[str, Any]]:
    cs_path = ARTIFACTS_DIR / "metrics" / "case_studies.json"
    if not cs_path.exists():
        return []
    with cs_path.open("r", encoding="utf-8") as f:
        return json.load(f)

