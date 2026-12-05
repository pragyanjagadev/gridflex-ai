import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(svc):
    from gridflex.api import main
    main.app.dependency_overrides[main.get_service] = lambda: svc
    return TestClient(main.app)


H = {"X-API-Key": "dev-key-eta"}


def test_auth_required(client):
    assert client.get("/v1/prices", params={"delivery_date": "2024-11-12"}).status_code == 422
    assert client.get("/v1/prices", params={"delivery_date": "2024-11-12"}, headers={"X-API-Key": "bad"}).status_code == 401


def test_optimise_and_ex_post(client, test_day):
    r = client.post("/v1/optimise", params={"delivery_date": str(test_day)}, headers=H)
    assert r.status_code == 200
    body = r.json()
    assert body["valid"] and body["tenant_id"] == "demo"
    ep = client.get(f"/v1/runs/{body['run_id']}/ex-post", headers=H).json()
    assert ep["available"] and "ex_post_savings_eur" in ep


def test_naive_timestamp_rejected(client):
    r = client.get("/v1/prices", params={"delivery_date": "2024-11-12", "decided_at": "2024-11-11T14:00:00"}, headers=H)
    assert r.status_code == 422


def test_chat(client, test_day):
    r = client.post("/v1/chat", json={"message": f"Are prices published for {test_day}?"}, headers=H)
    assert r.status_code == 200 and r.json()["intent"] == "price_status"


def test_in_sample_date_is_422(client):
    assert client.post("/v1/optimise", params={"delivery_date": "2024-11-12"}, headers=H).status_code == 422


def test_forecast_metadata_endpoints(client):
    assert len(client.get("/v1/forecast/splits", headers=H).json()) == 2
    ev = client.get("/v1/forecast/evaluations", headers=H).json()
    assert {e["partition"] for e in ev} == {"train", "test"}
