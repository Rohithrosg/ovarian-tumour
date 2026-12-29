"""Login system tests. Passwords here are made up for the tests only."""
import json
import time
from pathlib import Path

import pytest

from src import auth

PW = "correct-horse-9"


@pytest.fixture
def svc():
    t = [1000.0]
    s = auth.AuthService(users={auth.email_key("a@b.org"): auth.hash_password(PW, iterations=1000)},
                         clock=lambda: t[0])
    s.t = t
    return s


def test_hash_is_salted_and_verifies():
    h1, h2 = auth.hash_password(PW, iterations=1000), auth.hash_password(PW, iterations=1000)
    assert h1 != h2 and PW not in h1
    assert auth.verify_password(PW, h1) and not auth.verify_password("nope", h1)
    assert not auth.verify_password(PW, "garbage")


def test_login_ok_and_email_case(svc):
    assert svc.login(" A@B.org ", PW).ok


def test_wrong_and_unknown_look_the_same(svc):
    a, b = svc.login("a@b.org", "bad"), svc.login("x@y.org", "bad")
    assert not a.ok and not b.ok and a.message.split(".")[0] == b.message.split(".")[0]


def test_empty_and_malformed(svc):
    assert not svc.login("", "").ok and not svc.login("not-an-email", PW).ok


def test_lockout_then_release_and_correct_password_blocked_while_locked(svc):
    for _ in range(auth.MAX_FAILS):
        r = svc.login("a@b.org", "bad")
    assert r.locked_for > 0
    assert not svc.login("a@b.org", PW).ok            # even the right password
    svc.t[0] += auth.LOCK_SECONDS + 1
    assert svc.login("a@b.org", PW).ok


def test_second_lockout_is_longer(svc):
    for _ in range(auth.MAX_FAILS):
        svc.login("a@b.org", "bad")
    svc.t[0] += auth.LOCK_SECONDS + 1
    for _ in range(auth.MAX_FAILS):
        r = svc.login("a@b.org", "bad")
    assert r.locked_for > auth.LOCK_SECONDS


def test_log_has_no_password_or_full_email(svc):
    svc.login("a@b.org", PW)
    text = json.dumps(svc.log)
    assert PW not in text and "a@b.org" not in text


def test_session_timeouts():
    s = auth.new_session("A@b.org", 0)
    assert auth.session_state_check(s, 10) == "ok"
    assert auth.session_state_check(s, auth.IDLE_SECONDS + 1) == "idle"
    s["last"] = auth.ABSOLUTE_SECONDS
    assert auth.session_state_check(s, auth.ABSOLUTE_SECONDS + 1) == "expired"
    assert auth.session_state_check(None, 0) == "none"


def test_default_account_exists_without_plaintext():
    users = auth.load_users()
    assert "913db025bed981421caf9e735be996db63e17d801e08d26908256eab6cf140b3" in users
    src = (Path(auth.__file__)).read_text()
    assert "@" not in src.split("_DEFAULT_USERS")[1].split("_EMAIL_RE")[0]


def test_env_users_replace_default(monkeypatch):
    monkeypatch.setenv("OVARIAN_USERS", json.dumps({"k": "v"}))
    assert auth.load_users() == {"k": "v"}


# ---- app flow --------------------------------------------------------------
APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
needs_models = pytest.mark.skipif(
    not (Path(APP).parents[1] / "models" / "ensemble.joblib").exists(), reason="run run_all.py")


@needs_models
def test_app_shows_login_first_then_signs_in_and_out(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("OVARIAN_USERS", json.dumps(
        {auth.email_key("t@t.org"): auth.hash_password(PW, iterations=1000)}))
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception and at.text_input(key="login_email") and not at.sidebar.radio
    at.text_input(key="login_email").input("t@t.org")
    at.text_input(key="login_pw").input("wrong-pass")
    at.button[0].click().run()
    assert any("Wrong e-mail or password" in e.value for e in at.error)
    at.text_input(key="login_email").input("t@t.org")
    at.text_input(key="login_pw").input(PW)
    at.button[0].click().run()
    assert not at.exception and at.sidebar.radio                       # signed in
    at.button(key="logout").click().run()
    assert at.text_input(key="login_email") and "auth" not in at.session_state


@needs_models
def test_refresh_keeps_the_user_signed_in_on_the_same_page(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("OVARIAN_USERS", json.dumps(
        {auth.email_key("t@t.org"): auth.hash_password(PW, iterations=1000)}))
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.text_input(key="login_email").input("t@t.org")
    at.text_input(key="login_pw").input(PW)
    at.button[0].click().run()
    assert at.sidebar.radio and at.query_params["s"]
    at.sidebar.radio(key="nav").set_value("About").run()
    assert at.query_params["page"][0] == "About" if isinstance(at.query_params["page"], list) \
        else at.query_params["page"] == "About"
    # "refresh": a brand-new browser session that only has the URL parameters
    again = AppTest.from_file(APP, default_timeout=180)
    for k in ("s", "page"):
        v = at.query_params[k]
        again.query_params[k] = v[0] if isinstance(v, list) else v
    again.run()
    assert not again.exception and again.sidebar.radio            # not sent back to the login page
    assert again.session_state["nav"] == "About"                 # and the same page is open
    # a wrong token does not sign anybody in
    bad = AppTest.from_file(APP, default_timeout=180)
    bad.query_params["s"] = "not-a-token"
    assert bad.run().text_input(key="login_email")
