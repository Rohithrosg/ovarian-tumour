"""Streamlit login screen and session handling. Research prototype. Not a medical diagnosis."""
from __future__ import annotations

import json
import os
import secrets
import time

import streamlit as st

from src import auth

DISCLAIMER = "Research prototype. Not a medical diagnosis."

_CSS = """<style>
[data-testid=stSidebar], [data-testid=stSidebarCollapsedControl]{display:none}
.login-hero{text-align:center;margin:6vh 0 18px}
.login-hero .logo{display:inline-grid;place-items:center;width:56px;height:56px;border-radius:16px;
 background:linear-gradient(135deg,#1e3a8a,#3b82f6);color:#fff;font-weight:800;font-size:20px;
 box-shadow:0 8px 24px rgba(30,58,138,.35)}
.login-hero h1{font-size:26px;margin:12px 0 2px;color:#0f172a}
.login-hero p{color:#64748b;margin:0;font-size:14px}
.login-foot{text-align:center;color:#64748b;font-size:12px;margin-top:14px}
</style>"""


def _users() -> dict:
    extra = None
    try:
        extra = json.loads(st.secrets["auth_users"]) if isinstance(st.secrets.get("auth_users"), str) \
            else (dict(st.secrets["auth_users"]) if "auth_users" in st.secrets else None)
    except Exception:  # no secrets file
        extra = None
    return auth.load_users(extra)


@st.cache_resource(show_spinner=False)
def _service(users_json: str) -> auth.AuthService:
    return auth.AuthService(users=json.loads(users_json))


@st.cache_resource(show_spinner=False)
def _tokens() -> dict:
    """Server-side sign-in tokens (token -> session). A page refresh starts a new browser session,
    so the token kept in the URL (?s=...) brings the signed-in session back. Lost on app restart."""
    return {}


def _forget_token():
    tok = st.query_params.get("s")
    if tok:
        _tokens().pop(tok, None)
    if "s" in st.query_params:
        del st.query_params["s"]


def service() -> auth.AuthService:
    return _service(json.dumps(_users(), sort_keys=True))


def _login_screen(svc: auth.AuthService, notice: str = ""):
    st.markdown(_CSS, unsafe_allow_html=True)
    st.markdown("<div class='login-hero'><div class='logo'>OR</div><h1>Ovarian Risk</h1>"
                "<p>Sign in to continue</p></div>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        with st.container(border=True):
            if notice:
                st.info(notice)
            with st.form("login", border=False):
                email = st.text_input("E-mail", key="login_email", autocomplete="username",
                                      placeholder="name@example.com")
                pw = st.text_input("Password", type="password", key="login_pw",
                                   autocomplete="current-password")
                go = st.form_submit_button("Sign in", type="primary", width="stretch")
            if go:
                res = svc.login(email, pw)
                if res.ok:
                    sess = auth.new_session(email, time.time())
                    st.session_state["auth"] = sess
                    tok = secrets.token_urlsafe(24)
                    _tokens()[tok] = sess
                    st.query_params["s"] = tok
                    st.rerun()
                elif res.locked_for:
                    m, s = divmod(res.locked_for, 60)
                    st.error(f"Too many wrong tries. This account is locked for "
                             f"{m} min {s:02d} s.")
                else:
                    st.error(res.message)
        st.markdown(f"<div class='login-foot'>{DISCLAIMER}<br>Accounts are protected with salted "
                    f"password hashes. Sessions end after 30 minutes without activity.</div>",
                    unsafe_allow_html=True)


def require_login() -> str:
    """Call near the top of the app. Returns the signed-in e-mail or stops the script."""
    svc = service()
    now = time.time()
    sess = st.session_state.get("auth")
    if sess is None:                                   # page refreshed: restore from the URL token
        sess = _tokens().get(st.query_params.get("s"))
        if sess is not None:
            st.session_state["auth"] = sess
    status = auth.session_state_check(sess, now)
    if status == "ok":
        sess["last"] = now
        return sess["email"]
    st.session_state.pop("auth", None)
    _forget_token()
    notice = {"idle": "You were signed out after 30 minutes without activity.",
              "expired": "Your session ended after 8 hours. Please sign in again.",
              "none": st.session_state.pop("signed_out_msg", "")}[status]
    _login_screen(svc, notice)
    st.stop()


def sidebar_account(email: str):
    svc = service()
    with st.sidebar:
        st.markdown(f"<div class='side-note'>Signed in as<br><b>{auth.mask_email(email)}</b></div>",
                    unsafe_allow_html=True)
        if st.button("Sign out", key="logout", width="stretch"):
            svc._event("logout", auth.email_key(email))
            _forget_token()
            st.session_state.clear()
            st.session_state["signed_out_msg"] = "You have been signed out."
            st.rerun()
        with st.expander("Sign-in activity"):
            rows = [e for e in svc.log if e["account"] == auth.email_key(email)[:8]][-8:]
            for e in reversed(rows):
                st.caption(f"{time.strftime('%d %b %H:%M:%S', time.localtime(e['time']))} · "
                           f"{e['event'].replace('_', ' ')}")
