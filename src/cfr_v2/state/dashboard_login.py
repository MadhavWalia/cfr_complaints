"""Grafana's login to the state database (LDR-0054): it may read the ``dashboard`` views and nothing else.

    python -m cfr_v2.state.dashboard_login   # uses CFR_STATE_DATABASE_URL and CFR_GRAFANA_DB_PASSWORD

Creates the login ``cfr_grafana``, or sets its password again, as a member of ``cfr_dashboard`` (migration
0011) and of no other role. Run it once per Postgres server, with the password Grafana's data source is
given. Without ``CFR_GRAFANA_DB_PASSWORD`` it uses docker-compose.yml's dev-only default, and only for a
database on this machine or the compose network.

What keeps it from writing is its privileges: it has none but SELECT on the views. Its read-only default
and 10 s statement timeout are only defaults, which a session may change.

The password never leaves this process: the server is sent its SCRAM-SHA-256 verifier, so no statement
that a server logs holds it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import sys
from urllib.parse import urlsplit

from .db import Database

ROLE = "cfr_grafana"
GROUP = "cfr_dashboard"
DEV_PASSWORD = "cfr-grafana-dev-only"  # docker-compose.yml's default: local use only
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "postgres"})
_NAME = re.compile(r"[a-z_][a-z0-9_]{0,62}")
_ITERATIONS = 4096  # Postgres's own default for scram_iterations


class LoginError(ValueError):
    """The login can't be made as asked; the message says why."""


def scram_verifier(password: str, *, salt: bytes | None = None, iterations: int = _ITERATIONS) -> str:
    """The SCRAM-SHA-256 verifier Postgres stores for ``password`` (RFC 5802/7677), as ``CREATE ROLE ...
    PASSWORD`` accepts it. ASCII passwords only, as SASLprep would change nothing for them."""
    if not password.isascii():
        raise LoginError("use an ASCII password")
    salt = salt or secrets.token_bytes(16)
    salted = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    client_key = hmac.new(salted, b"Client Key", hashlib.sha256).digest()
    stored_key = hashlib.sha256(client_key).digest()
    server_key = hmac.new(salted, b"Server Key", hashlib.sha256).digest()
    b64 = lambda b: base64.b64encode(b).decode()
    return f"SCRAM-SHA-256${iterations}:{b64(salt)}${b64(stored_key)}:{b64(server_key)}"


def ensure_login(db: Database, password: str, role: str = ROLE) -> bool:
    """True when the login was created, False when it existed and was set again."""
    if not _NAME.fullmatch(role):
        raise LoginError(f"not a role name: {role!r}")
    if len(password) < 12:
        raise LoginError("the password needs at least 12 characters")
    verifier = scram_verifier(password)
    with db.transaction() as tx:
        if tx.scalar("SELECT to_regnamespace('dashboard')") is None:
            raise LoginError("no dashboard schema: run python -m cfr_v2.state.migrate first")
        exists = tx.scalar("SELECT 1 FROM pg_roles WHERE rolname = %(r)s", {"r": role}) is not None
        if exists:
            granted = tx.scalar(
                "SELECT count(*) FROM information_schema.role_table_grants WHERE grantee = %(r)s", {"r": role}
            )
            if granted:
                raise LoginError(f"{role} was given access to {granted} tables or views directly: revoke it first")
            for other in tx.column(
                "SELECT g.rolname FROM pg_auth_members m JOIN pg_roles g ON g.oid = m.roleid"
                " JOIN pg_roles u ON u.oid = m.member WHERE u.rolname = %(r)s AND g.rolname <> %(g)s",
                {"r": role, "g": GROUP},
            ):
                _run(tx, "REVOKE %I FROM %I", other, role)
        verb = "ALTER" if exists else "CREATE"
        _run(
            tx,
            f"{verb} ROLE %I LOGIN PASSWORD %L NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS"
            " CONNECTION LIMIT 4",
            role,
            verifier,
        )
        _run(tx, "GRANT %I TO %I", GROUP, role)
        _run(tx, "ALTER ROLE %I SET default_transaction_read_only = on", role)
        _run(tx, "ALTER ROLE %I SET statement_timeout = '10s'", role)
    return not exists


def _run(tx, template: str, *values: str) -> None:
    """A statement with names and literals quoted by the server (format's %I and %L)."""
    placeholders = ", ".join(f"%(v{i})s::text" for i in range(len(values)))
    params = {"t": template, **{f"v{i}": v for i, v in enumerate(values)}}
    tx.execute(tx.scalar(f"SELECT format(%(t)s::text, {placeholders})", params))


def main() -> int:
    url = os.environ.get("CFR_STATE_DATABASE_URL", "postgresql://cfr:cfr@localhost:5432/cfr_state")
    password = os.environ.get("CFR_GRAFANA_DB_PASSWORD") or DEV_PASSWORD
    if password == DEV_PASSWORD:
        host = urlsplit(url.replace("+psycopg", "")).hostname or "localhost"
        if host not in LOCAL_HOSTS:
            print(
                f"The database is on {host}: set CFR_GRAFANA_DB_PASSWORD. The dev-only default is for a local one.",
                file=sys.stderr,
            )
            return 2
        print("CFR_GRAFANA_DB_PASSWORD isn't set: using the dev-only default, as docker-compose.yml does.")
    db = Database(url, max_connections=1)
    try:
        created = ensure_login(db, password)
    except LoginError as exc:
        print(exc, file=sys.stderr)
        return 2
    finally:
        db.close()
    print(f"{ROLE}: {'created' if created else 'set again'}; it reads the dashboard views and nothing else")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
