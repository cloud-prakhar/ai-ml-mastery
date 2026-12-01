"""External link checks must survive a short outage without hiding a dead link.

No test here uses the network or really waits: responses are faked and ``time.sleep`` is
recorded, so these tests cannot fail because a website is down.
"""

from __future__ import annotations

import http.client
import sys
import urllib.error
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_links  # noqa: E402

URL = "https://example.com/a"
OTHER = "https://example.com/b"
UNREACHABLE = "ERROR: URLError"


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record each wait instead of performing it."""
    recorded: list[float] = []
    monkeypatch.setattr(check_links.time, "sleep", recorded.append)
    return recorded


@pytest.fixture
def respond(monkeypatch: pytest.MonkeyPatch):
    """Make ``check_url`` return the given statuses in order, and record its calls."""

    def install(statuses: dict[str, list[int | str]]) -> list[str]:
        calls: list[str] = []

        def fake_check_url(url: str) -> tuple[str, int | str]:
            calls.append(url)
            return url, statuses[url].pop(0)

        monkeypatch.setattr(check_links, "check_url", fake_check_url)
        return calls

    return install


def test_link_that_recovers_passes(sleeps, respond):
    calls = respond({URL: [UNREACHABLE, 200], OTHER: [200]})

    assert check_links.check_external({URL, OTHER}) == 0
    assert calls.count(URL) == 2
    assert calls.count(OTHER) == 1, "a link that loaded must not be checked again"
    assert sleeps == [check_links.SECOND_PASS_DELAY_SECONDS]


def test_link_that_stays_unreachable_fails(sleeps, respond):
    calls = respond({URL: [UNREACHABLE, UNREACHABLE]})

    assert check_links.check_external({URL}) == 1
    assert len(calls) == 2, "there is one second pass, not an endless retry"


def test_one_wait_covers_every_unreachable_link(sleeps, respond):
    respond({URL: [UNREACHABLE, 200], OTHER: ["ERROR: TimeoutError", UNREACHABLE]})

    assert check_links.check_external({URL, OTHER}) == 1
    assert sleeps == [check_links.SECOND_PASS_DELAY_SECONDS]


@pytest.mark.parametrize(
    ("status", "failures"),
    [
        (200, 0),
        (404, 1),
        (500, 1),
        ("INVALID URL: ValueError", 1),
        (403, 0),
        (check_links.CLOSED_WITHOUT_RESPONSE, 0),
    ],
)
def test_only_connection_errors_are_retried(sleeps, respond, status, failures):
    calls = respond({URL: [status]})

    assert check_links.check_external({URL}) == failures
    assert calls == [URL]
    assert sleeps == []


@pytest.mark.parametrize(
    ("second", "failures"), [(404, 1), (403, 0), (check_links.CLOSED_WITHOUT_RESPONSE, 0)]
)
def test_second_result_follows_the_normal_rules(sleeps, respond, second, failures):
    respond({URL: [UNREACHABLE, second]})

    assert check_links.check_external({URL}) == failures


@pytest.mark.parametrize(
    ("error", "expected", "attempts"),
    [
        (urllib.error.URLError("refused"), UNREACHABLE, check_links.CONNECTION_ATTEMPTS),
        (TimeoutError(), "ERROR: TimeoutError", check_links.CONNECTION_ATTEMPTS),
        (
            http.client.RemoteDisconnected(),
            check_links.CLOSED_WITHOUT_RESPONSE,
            check_links.CONNECTION_ATTEMPTS,
        ),
        (urllib.error.HTTPError(URL, 404, "Not Found", None, None), 404, 1),
        (ValueError("bad URL"), "INVALID URL: ValueError", 1),
    ],
)
def test_check_url_classifies_each_failure(sleeps, monkeypatch, error, expected, attempts):
    calls: list[int] = []

    def failing_urlopen(request, timeout):
        calls.append(1)
        raise error

    monkeypatch.setattr(check_links.urllib.request, "urlopen", failing_urlopen)

    assert check_links.check_url(URL) == (URL, expected)
    assert len(calls) == attempts
