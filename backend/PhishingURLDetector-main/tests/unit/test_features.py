import numpy as np
import pytest

from phishing_url_detector.features import FEATURE_NAMES, extract_features, hostname_of


def test_features_are_deterministic() -> None:
    url = "https://xn--example-9d0b.example/login?ref=4"
    first = extract_features(url)
    assert np.array_equal(first, extract_features(url))
    assert len(first) == len(FEATURE_NAMES)
    assert first[FEATURE_NAMES.index("has_punycode")] == 1
    assert first[FEATURE_NAMES.index("uses_https")] == 1
    assert hostname_of(url) == "xn--example-9d0b.example"


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://user:pass@example.org/",
        "http://example.org:99999/",
        "http://exa mple.org/",
        "http://",
        "https://example.org/\n",
        "http://[::1",
    ],
)
def test_rejects_invalid_url(url: str) -> None:
    with pytest.raises(ValueError):
        extract_features(url)
