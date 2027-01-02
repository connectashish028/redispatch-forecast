"""Tests for the retry of the Open-Meteo requests. No network."""
from __future__ import annotations

import pytest
import requests

import weather_client


class Server:
    """Gives the outcomes in order, and keeps the timeout of each call."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.timeouts = []

    def get(self, url, params, timeout):
        self.timeouts.append(timeout)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def answer(status: int, body: bytes = b'{}') -> requests.Response:
    r = requests.Response()
    r.status_code, r._content = status, body
    return r


@pytest.fixture
def pauses(monkeypatch):
    seen = []
    monkeypatch.setattr(weather_client.time, 'sleep', seen.append)
    return seen


# requests reports a stuck TLS handshake as ReadTimeout
@pytest.mark.parametrize('error', [requests.ReadTimeout, requests.ConnectionError,
                                   requests.exceptions.ChunkedEncodingError])
def test_network_error_is_retried(error, pauses):
    server = Server(error(), answer(200, b'{"hourly": 1}'))
    assert weather_client._get_with_retry('url', {}, get=server.get) == {'hourly': 1}
    assert pauses == [5]
    assert server.timeouts == [(10, 120)] * 2


def test_last_network_error_is_raised_without_a_pause(pauses):
    server = Server(*[requests.ReadTimeout()] * 6)
    with pytest.raises(requests.ReadTimeout):
        weather_client._get_with_retry('url', {}, get=server.get)
    assert not server.outcomes
    assert pauses == [5, 10, 20, 40, 80]


def test_refused_request_is_not_retried(pauses):
    server = Server(answer(400))
    with pytest.raises(requests.HTTPError):
        weather_client._get_with_retry('url', {}, get=server.get)
    assert pauses == []
