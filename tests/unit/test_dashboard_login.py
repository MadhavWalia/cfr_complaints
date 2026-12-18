"""Grafana's login command (LDR-0054): the verifier, and the dev-only password kept to local databases."""

from __future__ import annotations

import base64
import hashlib
import hmac

import pytest

from cfr_v2.state import dashboard_login
from cfr_v2.state.dashboard_login import LoginError, scram_verifier


def test_the_verifier_is_postgres_scram_sha_256():
    """RFC 7677's construction, checked by recomputing a login's proof from the stored keys."""
    salt = b"0123456789abcdef"
    verifier = scram_verifier("pencil-pencil", salt=salt)
    head, keys = verifier.split("$", 2)[1:]
    iterations, salt64 = head.split(":")
    stored64, server64 = keys.split(":")
    assert verifier.startswith("SCRAM-SHA-256$") and int(iterations) == 4096
    assert base64.b64decode(salt64) == salt
    salted = hashlib.pbkdf2_hmac("sha256", b"pencil-pencil", salt, 4096)
    client_key = hmac.new(salted, b"Client Key", hashlib.sha256).digest()
    assert base64.b64decode(stored64) == hashlib.sha256(client_key).digest()
    assert base64.b64decode(server64) == hmac.new(salted, b"Server Key", hashlib.sha256).digest()
    assert scram_verifier("pencil-pencil") != scram_verifier("pencil-pencil")  # a new salt each time
    with pytest.raises(LoginError, match="ASCII"):
        scram_verifier("pässwort-pässwort")


@pytest.mark.parametrize("host", ["db.internal.example", "10.0.0.5"])
def test_the_dev_password_is_refused_for_a_database_elsewhere(monkeypatch, capsys, host):
    monkeypatch.delenv("CFR_GRAFANA_DB_PASSWORD", raising=False)
    monkeypatch.setenv("CFR_STATE_DATABASE_URL", f"postgresql://cfr:x@{host}:5432/cfr_state")
    monkeypatch.setattr(dashboard_login, "Database", lambda *a, **k: pytest.fail("never connects"))
    assert dashboard_login.main() == 2
    assert "set CFR_GRAFANA_DB_PASSWORD" in capsys.readouterr().err
