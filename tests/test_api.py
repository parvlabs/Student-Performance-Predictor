"""Integration tests for the FastAPI backend (api.py)."""

from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_overview_endpoint_returns_expected_keys() -> None:
    res = client.get("/api/overview")
    assert res.status_code == 200
    data = res.json()
    assert "kpis" in data
    assert "metrics" in data
    assert "students" in data
    assert data["kpis"]["total_students"] > 0


def test_predict_endpoint_valid_and_invalid() -> None:
    res = client.post(
        "/api/predict",
        json={
            "attendance": 85.0,
            "study_hours": 4.5,
            "assignment_avg": 80.0,
            "previous_score": 78.0,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["predicted_score"] <= 100.0
    assert body["range_low"] <= body["predicted_score"] <= body["range_high"]
    assert "disclaimer" in body

    bad = client.post(
        "/api/predict",
        json={
            "attendance": 120.0,
            "study_hours": 4.0,
            "assignment_avg": 80.0,
            "previous_score": 78.0,
        },
    )
    assert bad.status_code == 422


def test_upload_endpoint_validation_error() -> None:
    bad_csv = b"wrong_col,another\n1,2\n"
    res = client.post(
        "/api/upload",
        files={"file": ("bad.csv", bad_csv, "text/csv")},
    )
    assert res.status_code == 400
    assert "Missing required column" in res.json()["detail"]


def test_reports_endpoints_pdf_and_csv() -> None:
    pdf_res = client.get("/api/reports/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF")

    csv_res = client.get("/api/reports/csv")
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]
    assert b"predicted_score" in csv_res.content


def test_template_endpoint() -> None:
    res = client.get("/api/template")
    assert res.status_code == 200
    assert "text/csv" in res.headers["content-type"]
    assert b"attendance,study_hours,assignment_avg,previous_score,final_score" in res.content
