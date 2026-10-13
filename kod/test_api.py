import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_get_returns_form(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"form" in r.data.lower()
    assert "x0".encode() in r.data


def test_post_form_correct_setosa(client):
    r = client.post("/", data={"x0": "5.1", "x1": "3.5", "x2": "1.4", "x3": "0.2"})
    assert r.status_code == 200
    assert "setosa".encode() in r.data


def test_post_form_error_bad_data(client):
    r = client.post("/", data={"x0": "abc", "x1": "3.5", "x2": "1.4", "x3": "0.2"})
    assert r.status_code == 200
    assert b'class="error"' in r.data
    assert b"float" in r.data.lower()


def test_post_form_missing_field(client):
    r = client.post("/", data={"x0": "5.1", "x1": "3.5", "x2": "1.4"})
    assert r.status_code == 200
    assert b'class="error"' in r.data
    assert "podaj 4".lower().encode() in r.data.lower()


def test_api_predict_ok(client):
    r = client.post("/api/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert r.status_code == 200
    dane = r.get_json()
    assert dane["species"] == "setosa"
    assert dane["features"] == [5.1, 3.5, 1.4, 0.2]


def test_api_predict_virginica(client):
    r = client.post("/api/predict", json={"features": [6.7, 3.0, 5.2, 2.3]})
    assert r.status_code == 200
    assert r.get_json()["species"] in ["versicolor", "virginica"]


def test_api_predict_error_400_too_few(client):
    r = client.post("/api/predict", json={"features": [5.1, 3.5]})
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_api_predict_error_400_not_numbers(client):
    r = client.post("/api/predict", json={"features": ["a", "b", "c", "d"]})
    assert r.status_code == 400


def test_api_predict_no_body(client):
    r = client.post("/api/predict")
    assert r.status_code == 400


def test_api_returns_json(client):
    r = client.post("/api/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert r.content_type.startswith("application/json")


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    dane = r.get_json()
    assert dane["status"] == "ok"
    assert dane["model_loaded"] is True


def test_404(client):
    assert client.get("/nie-istnieje").status_code == 404
