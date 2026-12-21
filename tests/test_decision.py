import pytest

from src.uncertainty import DEFER, HIGH, LOW, decide

TAU, SMAX = 0.70, 0.20


@pytest.mark.parametrize("p,s,expected", [
    (0.95, 0.05, HIGH),
    (0.05, 0.05, LOW),
    (0.60, 0.05, DEFER),          # max(p,1-p)=0.60 < tau
    (0.40, 0.05, DEFER),
    (0.95, 0.25, DEFER),          # s > s_max
    (0.70, 0.05, HIGH),           # boundary: max(p,1-p) == tau is NOT deferred
    (0.30, 0.05, LOW),            # boundary on the LOW side
    (0.699, 0.05, DEFER),         # just below tau
    (0.95, 0.20, HIGH),           # boundary: s == s_max is NOT deferred
    (0.95, 0.2001, DEFER),        # just above s_max
    (0.50, 0.0, DEFER),           # p = 0.5 with tau > 0.5
])
def test_rule(p, s, expected):
    assert decide(p, s, TAU, SMAX) == expected


def test_p_half_with_tau_half_is_high():
    # p >= 0.5 -> HIGH when not deferred
    assert decide(0.5, 0.0, 0.50, SMAX) == HIGH


from src.uncertainty import decide_main  # noqa: E402


@pytest.mark.parametrize("p_dnn,p_ens,s,expected", [
    (0.95, 0.95, 0.05, HIGH),
    (0.05, 0.05, 0.05, LOW),
    (0.95, 0.30, 0.05, DEFER),    # DNN and ensemble disagree on the side
    (0.20, 0.95, 0.05, DEFER),
    (0.95, 0.95, 0.30, DEFER),    # paper rule: s > s_max
    (0.55, 0.60, 0.05, DEFER),    # paper rule: max(p,1-p) < tau (0.70 here)
])
def test_decide_main(p_dnn, p_ens, s, expected):
    assert decide_main(p_dnn, p_ens, s, TAU, SMAX) == expected
