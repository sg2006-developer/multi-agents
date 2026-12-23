import pytest
from fastapi.testclient import TestClient

from multi_agents.api import create_app
from multi_agents.config import Settings
from multi_agents.service import AnalysisService

from .conftest import MESSY_CSV


@pytest.fixture
def client(offline_llm):
    settings = Settings(_env_file=None, llm_provider="offline", max_upload_mb=0.05)
    return TestClient(create_app(AnalysisService(settings, llm=offline_llm)))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["llm_provider"] == "offline"


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Multi-Agent" in r.text


def test_list_samples(client):
    names = {s["name"] for s in client.get("/api/samples").json()}
    assert {"sales", "housing", "churn"} <= names


def test_analyze_upload_and_fetch_formats(client):
    r = client.post(
        "/api/analyze",
        files={"file": ("sales.csv", MESSY_CSV, "text/csv")},
        data={"question": "trend in revenue?"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dataset_name"] == "sales.csv"
    assert body["cleaning"]["rows_after"] == 6
    rid = body["report_id"]
    assert client.get(f"/api/reports/{rid}").json()["report_id"] == rid
    html = client.get(f"/api/reports/{rid}/html")
    assert html.status_code == 200 and "data:image/png;base64" in html.text
    assert client.get(f"/api/reports/{rid}/markdown").text.startswith("# Analysis report")


def test_identical_upload_is_cached(client):
    files = {"file": ("a.csv", MESSY_CSV, "text/csv")}
    a = client.post("/api/analyze", files=files).json()["report_id"]
    b = client.post("/api/analyze", files=files).json()["report_id"]
    assert a == b


def test_analyze_sample_with_target(client):
    r = client.post("/api/samples/housing/analyze", json={"target": "price"})
    assert r.status_code == 200
    assert r.json()["analysis"]["model"]["target"] == "price"


@pytest.mark.parametrize(
    ("files", "data", "status"),
    [
        ({"file": ("e.csv", b"", "text/csv")}, {}, 422),
        ({"file": ("x.csv", MESSY_CSV, "text/csv")}, {"target": "nope"}, 422),
        ({"file": ("big.csv", b"a,b\n" + b"1,2\n" * 20000, "text/csv")}, {}, 422),
    ],
)
def test_bad_uploads_rejected(client, files, data, status):
    r = client.post("/api/analyze", files=files, data=data)
    assert r.status_code == status
    assert r.json()["detail"]


def test_unknown_sample_and_report(client):
    assert client.post("/api/samples/nope/analyze").status_code == 404
    assert client.get("/api/reports/missing").status_code == 404
