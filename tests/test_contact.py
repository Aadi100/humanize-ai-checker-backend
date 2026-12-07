from unittest.mock import AsyncMock
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_contact_message_is_saved(monkeypatch):
    save = AsyncMock(return_value=True)
    monkeypatch.setattr("app.main.analytics_service.save_contact_message", save)
    res = client.post(
        "/api/contact",
        json={"name": "  Sam  Lee ", "email": "Sam@Example.com", "message": "Hello, the checker is great!"},
    )
    assert res.status_code == 200
    assert res.json() == {"received": True}
    save.assert_awaited_once_with("Sam Lee", "sam@example.com", "Hello, the checker is great!")


def test_contact_email_is_optional_but_validated():
    assert client.post("/api/contact", json={"message": "No email needed here."}).status_code == 200
    assert client.post("/api/contact", json={"email": "not-an-email", "message": "Hello there friend"}).status_code == 422
    assert client.post("/api/contact", json={"message": "short"}).status_code == 422


def test_contact_honeypot_drops_spam_silently(monkeypatch):
    save = AsyncMock(return_value=True)
    monkeypatch.setattr("app.main.analytics_service.save_contact_message", save)
    res = client.post("/api/contact", json={"message": "Buy cheap things now!!", "website": "http://spam"})
    assert res.status_code == 200
    save.assert_not_awaited()


def test_contact_unavailable_without_database(monkeypatch):
    monkeypatch.setattr("app.main.analytics_service.save_contact_message", AsyncMock(return_value=False))
    res = client.post("/api/contact", json={"message": "Is anyone there? Hello."})
    assert res.status_code == 503


def test_contact_is_rate_limited():
    codes = [client.post("/api/contact", json={"message": f"Message number {i} here"}).status_code for i in range(4)]
    assert codes[:3] == [200, 200, 200]
    assert codes[3] == 429
