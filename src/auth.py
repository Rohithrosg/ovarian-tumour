"""Login for the demo app. Research prototype. Not a medical diagnosis.

How accounts are stored
- Only a salted PBKDF2-SHA256 hash (600,000 rounds) of each password is kept, never the password.
- The account is looked up by SHA-256 of the lower-case e-mail, so the e-mail is not in the repo.
- More accounts or a new password can be supplied without changing code: set the environment
  variable OVARIAN_USERS (or the Streamlit secret ``auth_users``) to a JSON object
  ``{"<sha256 of e-mail>": "<pbkdf2 hash>"}``. Those replace the built-in account.
  Create entries with:  python -m src.auth you@example.com
Protection
- Constant-time hash comparison, same error for unknown e-mail and wrong password.
- Lock-out: 5 wrong tries lock that e-mail for 5 minutes (doubles after each further lock-out).
- Idle timeout 30 minutes, absolute session limit 8 hours, explicit logout.
- Audit log of sign-in events (no passwords) kept in memory and shown to the signed-in user.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field

ITERATIONS = 600_000
MAX_FAILS = 5
LOCK_SECONDS = 300
IDLE_SECONDS = 30 * 60
ABSOLUTE_SECONDS = 8 * 60 * 60
MIN_PASSWORD = 8

# Built-in account: salted hash only (no password, no plain e-mail).
_DEFAULT_USERS = {
    "913db025bed981421caf9e735be996db63e17d801e08d26908256eab6cf140b3":
        "pbkdf2_sha256$600000$3c94bba91a3a2692d2f6cceb7966d72e$"
        "2cd5ae688a5b026f5109f75535fec3904d14f91f9408046e4800ebb96dc1b78f",
}
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DUMMY = "pbkdf2_sha256$600000$" + "00" * 16 + "$" + "00" * 32


def email_key(email: str) -> str:
    return hashlib.sha256(email.strip().lower().encode()).hexdigest()


def hash_password(password: str, salt: bytes | None = None, iterations: int = ITERATIONS) -> str:
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, it, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(it))
        return hmac.compare_digest(dk.hex(), digest)
    except (ValueError, TypeError):
        return False


def load_users(extra: dict | None = None) -> dict[str, str]:
    """Built-in account unless OVARIAN_USERS / secret `auth_users` / `extra` supply accounts."""
    users = None
    raw = os.environ.get("OVARIAN_USERS")
    if raw:
        users = json.loads(raw)
    if users is None and extra:
        users = dict(extra)
    return users if users else dict(_DEFAULT_USERS)


@dataclass
class Result:
    ok: bool
    message: str = ""
    locked_for: int = 0


@dataclass
class AuthService:
    """Shared across all browser sessions (lock-out and log must not reset on refresh)."""
    users: dict[str, str]
    clock: callable = time.time
    fails: dict = field(default_factory=dict)       # key -> [count, locked_until, lock_level]
    log: list = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def _event(self, what: str, key: str):
        self.log.append({"time": self.clock(), "event": what, "account": key[:8]})
        del self.log[:-200]

    def login(self, email: str, password: str) -> Result:
        email = (email or "").strip()
        if not _EMAIL_RE.match(email) or not password:
            return Result(False, "Enter your e-mail and password.")
        key = email_key(email)
        now = self.clock()
        with self._lock:
            st = self.fails.setdefault(key, [0, 0.0, 0])
            if st[1] > now:
                self._event("blocked_while_locked", key)
                return Result(False, "Too many wrong tries.", int(st[1] - now) + 1)
        stored = self.users.get(key)
        good = verify_password(password, stored or _DUMMY) and stored is not None
        with self._lock:
            if good:
                self.fails[key] = [0, 0.0, st[2]]
                self._event("login_ok", key)
                return Result(True)
            st[0] += 1
            self._event("login_failed", key)
            if st[0] >= MAX_FAILS:
                st[2] += 1
                st[1] = now + LOCK_SECONDS * 2 ** (st[2] - 1)
                st[0] = 0
                self._event("locked", key)
                return Result(False, "Too many wrong tries.", int(st[1] - now))
            left = MAX_FAILS - st[0]
            return Result(False, f"Wrong e-mail or password. {left} "
                                 f"{'try' if left == 1 else 'tries'} left.")


def new_session(email: str, now: float) -> dict:
    return {"email": email.strip().lower(), "start": now, "last": now}


def session_state_check(sess: dict | None, now: float) -> str:
    """'ok', 'none', 'idle' or 'expired'."""
    if not sess:
        return "none"
    if now - sess["start"] > ABSOLUTE_SECONDS:
        return "expired"
    if now - sess["last"] > IDLE_SECONDS:
        return "idle"
    return "ok"


def mask_email(email: str) -> str:
    name, _, dom = email.partition("@")
    return f"{name[:2]}{'•' * max(len(name) - 2, 1)}@{dom}"


if __name__ == "__main__":  # helper to make a users entry
    import getpass
    import sys
    em = sys.argv[1]
    pw = getpass.getpass("Password: ")
    if len(pw) < MIN_PASSWORD:
        raise SystemExit(f"Use at least {MIN_PASSWORD} characters.")
    print(json.dumps({email_key(em): hash_password(pw)}))
