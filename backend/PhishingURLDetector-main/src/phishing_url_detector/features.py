"""Deterministic URL-only features. This module never performs network I/O."""

from __future__ import annotations

from collections import Counter
from ipaddress import ip_address
from math import log2
from urllib.parse import SplitResult, urlsplit

import numpy as np

FEATURE_NAMES = (
    "url_length",
    "hostname_length",
    "dot_count",
    "subdomain_count",
    "digit_ratio",
    "special_character_ratio",
    "uses_https",
    "host_is_ip",
    "suspicious_keyword_count",
    "path_length",
    "query_length",
    "url_entropy",
    "has_punycode",
    "hyphen_count",
    "at_count",
    "percent_count",
)
SUSPICIOUS_KEYWORDS = ("login", "verify", "account", "secure", "update", "password", "wallet")
MAX_URL_LENGTH = 2048


def parse_url(value: str) -> SplitResult:
    if not isinstance(value, str) or not value or len(value) > MAX_URL_LENGTH:
        raise ValueError("URL length must be between 1 and 2048 characters")
    if any(ord(char) < 33 or ord(char) == 127 for char in value):
        raise ValueError("URL contains whitespace or control characters")
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port  # Validate malformed ports.
    except ValueError as exc:
        raise ValueError("Malformed URL") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not hostname:
        raise ValueError("Only absolute HTTP(S) URLs with a hostname are supported")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Embedded URL credentials are not supported")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Invalid port")
    if len(hostname) > 253 or hostname.startswith(".") or hostname.endswith("."):
        raise ValueError("Invalid hostname")
    try:
        ascii_host = hostname.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError("Invalid hostname encoding") from exc
    if any(len(label) > 63 or not label for label in ascii_host.split(".")):
        raise ValueError("Invalid hostname labels")
    return parsed


def hostname_of(value: str) -> str:
    return (parse_url(value).hostname or "").lower()


def _entropy(value: str) -> float:
    counts = Counter(value)
    length = len(value)
    return -sum((count / length) * log2(count / length) for count in counts.values())


def extract_features(value: str) -> np.ndarray:
    parsed = parse_url(value)
    hostname = (parsed.hostname or "").lower()
    try:
        ip_address(hostname)
        is_ip = 1.0
    except ValueError:
        is_ip = 0.0
    lowered = value.lower()
    special = sum(not char.isalnum() for char in value)
    features = (
        len(value),
        len(hostname),
        hostname.count("."),
        max(0, hostname.count(".") - 1),
        sum(char.isdigit() for char in value) / len(value),
        special / len(value),
        float(parsed.scheme.lower() == "https"),
        is_ip,
        sum(lowered.count(word) for word in SUSPICIOUS_KEYWORDS),
        len(parsed.path),
        len(parsed.query),
        _entropy(value),
        float("xn--" in hostname),
        value.count("-"),
        value.count("@"),
        value.count("%"),
    )
    return np.asarray(features, dtype=np.float64)


def feature_matrix(urls: list[str]) -> np.ndarray:
    if not urls:
        raise ValueError("At least one URL is required")
    return np.vstack([extract_features(url) for url in urls])
