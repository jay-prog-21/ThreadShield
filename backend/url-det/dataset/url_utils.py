"""Shared URL validation, domain grouping, and source fingerprint helpers."""

import hashlib
import re
from pathlib import Path
from urllib.parse import urlsplit
from typing import Any

import tldextract


_TLD_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    cache_dir=None,
    include_psl_private_domains=True,
)
_DOMAIN_LABEL_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _url_error(value: Any) -> str | None:
    if value is None:
        return "URL is missing"
    url = str(value)
    if not url:
        return "URL is empty"
    if url != url.strip() or any(
        character.isspace() or ord(character) < 32 for character in url
    ):
        return "URL contains whitespace or control characters"
    if re.search(r"%(?![0-9a-fA-F]{2})", url):
        return "URL contains malformed percent-encoding"
    try:
        parsed = urlsplit(url)
        if parsed.scheme.lower() not in {"http", "https", "ftp"}:
            return "URL scheme must be http, https, or ftp"
        if not parsed.netloc or not parsed.hostname:
            return "URL must include a host"
        _ = parsed.port
    except ValueError as error:
        return f"malformed URL: {error}"
    return None


def _normalize_domain(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("domain must be a string")
    domain = value.strip().rstrip(".").lower()
    if not domain or len(domain) > 253:
        raise ValueError("domain must be non-empty and at most 253 characters")
    try:
        domain = domain.encode("idna").decode("ascii")
    except UnicodeError as error:
        raise ValueError(f"domain is not valid IDNA: {error}") from error
    labels = domain.split(".")
    if any(not _DOMAIN_LABEL_PATTERN.fullmatch(label) for label in labels):
        raise ValueError("domain contains an invalid DNS label")
    if _url_error(f"https://{domain}/") is not None:
        raise ValueError("domain is not a valid URL hostname")
    if (urlsplit(f"https://{domain}/").hostname or "").lower() != domain:
        raise ValueError("domain must be a hostname without a scheme, port, or path")
    return domain


def _domains_for_url(url: str) -> tuple[str | None, str]:
    hostname = (urlsplit(url).hostname or "").rstrip(".").lower()
    extracted = _TLD_EXTRACTOR(hostname)
    registrable_domain = extracted.top_domain_under_public_suffix or None
    if registrable_domain is not None:
        registrable_domain = registrable_domain.lower()
    return registrable_domain, registrable_domain or hostname
