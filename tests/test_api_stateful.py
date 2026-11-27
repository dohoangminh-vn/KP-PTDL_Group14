"""FastAPI Stateful Ring-Buffer Scoring & Multi-Hop Attack Escalation Tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app


def test_fastapi_stateful_scoring_and_attack_simulation() -> None:
    with TestClient(app) as client:
        r_reset = client.post("/api/v1/state/reset")
        assert r_reset.status_code == 200
        assert r_reset.json()["buffer_size"] == 0

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_loaded"] is True

        # Score single cross-bank same-entity transaction
        r_score = client.post(
            "/api/v1/transactions/score",
            json={
                "src_account": "TEST_ACC_1",
                "dst_account": "TEST_ACC_2",
                "src_bank": "101",
                "dst_bank": "109",
                "src_entity": "ENT_SHELL_1",
                "dst_entity": "ENT_SHELL_1",
                "amount_paid": 24500.0,
                "payment_format": "Bitcoin",
                "ts_sec": 1700000000,
            },
        )
        assert r_score.status_code == 200
        body = r_score.json()
        assert 0.0 <= body["risk_score"] <= 1.0
        assert body["latency_ms"] < 250.0
        assert body["buffer_size"] == 1
        assert body["explanation"]["same_entity_flag"] is True
        assert body["explanation"]["cross_bank_flag"] is True

        # Trigger 6-step Scatter-Gather multi-channel laundering attack
        r_sim = client.post(
            "/api/v1/simulations/attack",
            json={"scenario": "cross_channel_scatter_gather"},
        )
        assert r_sim.status_code == 200
        sim_body = r_sim.json()
        assert sim_body["num_steps"] == 6
        assert sim_body["steps"][-1]["buffer_size"] == 7

        # Reset cleans buffer
        r_reset2 = client.post("/api/v1/state/reset")
        assert r_reset2.status_code == 200
        assert r_reset2.json()["buffer_size"] == 0

