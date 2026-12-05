"""Validated numerical primitives; no external data, training, or bet placement."""
from math import exp, isfinite, log, fsum

OUTCOMES = ('WIN', 'LOSS', 'VOID', 'HALF_WIN', 'HALF_LOSS')


def _odds(k):
    if not isfinite(k) or k <= 1:
        raise ValueError('Decimal odds must be finite and > 1')
    return k


def _p(p):
    if not isfinite(p) or not 0 <= p <= 1:
        raise ValueError('Probability must be finite and in [0,1]')
    return p


def returns(k):
    k = _odds(k)
    return dict(WIN=k-1, LOSS=-1, VOID=0, HALF_WIN=(k-1)/2, HALF_LOSS=-0.5)


def expected_value(k, probabilities):
    if set(probabilities) != set(OUTCOMES):
        raise ValueError('Supply all five settlement probabilities, including explicit zeros')
    vals = [_p(probabilities[s]) for s in OUTCOMES]
    if abs(fsum(vals)-1) > 1e-10:
        raise ValueError('Probabilities must sum to 1')
    r = returns(k)
    return fsum(probabilities[s]*r[s] for s in OUTCOMES)


def binary_ev(k, p):
    return _odds(k)*_p(p)-1


def binary_break_even(k):
    return 1/_odds(k)


def payout(k, stake, outcome):
    if not isfinite(stake) or stake < 0:
        raise ValueError('Invalid stake')
    return stake*(1+returns(k)[outcome])


def proportional_no_vig(odds):
    """Only for complete, mutually exclusive outcomes with matching rules."""
    q = [1/_odds(k) for k in odds]
    if len(q) < 2:
        raise ValueError('Need full market, at least two outcomes')
    total = fsum(q)
    return {'overround': total-1, 'probabilities': [x/total for x in q]}


def price_clv(k_observed, k_closing):
    """Same line, settlement rules, predefined closing benchmark."""
    return _odds(k_observed)/_odds(k_closing)-1


def _binary_pairs(predictions, outcomes):
    ps, ys = list(predictions), list(outcomes)
    if not ps or len(ps) != len(ys):
        raise ValueError('Nonempty aligned predictions and outcomes required')
    for p,y in zip(ps,ys):
        _p(p)
        if y not in (0,1):
            raise ValueError('Binary labels only; define VOID handling outside this function')
    return list(zip(ps,ys))


def brier(predictions, outcomes):
    pairs = _binary_pairs(predictions, outcomes)
    return fsum((p-y)**2 for p,y in pairs)/len(pairs)


def log_loss(predictions, outcomes):
    """No hidden clipping: confidently false predictions have infinite loss."""
    pairs = _binary_pairs(predictions, outcomes)
    terms = [p if y else 1-p for p,y in pairs]
    return float('inf') if 0 in terms else -fsum(log(t) for t in terms)/len(terms)


def poisson_pmf(lam, tail_tolerance=1e-10):
    """Small-rate sports score model; reject unsupported rates explicitly."""
    if not isfinite(lam) or not 0 <= lam <= 50:
        raise ValueError('Supported rate range is 0..50')
    if not isfinite(tail_tolerance) or not 1e-12 <= tail_tolerance <= 1e-3:
        raise ValueError('Tail tolerance must be 1e-12..1e-3')
    probs = [exp(-lam)]
    while 1-fsum(probs) > tail_tolerance:
        n = len(probs)
        if n > 500:
            raise ArithmeticError('Tail did not converge')
        probs.append(probs[-1]*lam/n)
    return probs


def score_matrix(home_rate, away_rate, tail_tolerance=1e-10):
    """Independent score model. Rates must be estimated and validated externally.
    Returns a truncated matrix and omitted probability; never renormalizes silently.
    """
    a,b = poisson_pmf(home_rate, tail_tolerance), poisson_pmf(away_rate, tail_tolerance)
    matrix = [[x*y for y in b] for x in a]
    tail = max(0.0, 1-fsum(fsum(row) for row in matrix))
    return matrix, tail


def football_markets(home_rate, away_rate):
    """Demonstration only: 1X2, BTTS and total >2.5 from independent scores."""
    m, tail = score_matrix(home_rate, away_rate)
    cells = [(i,j,p) for i,row in enumerate(m) for j,p in enumerate(row)]
    return {'home': fsum(p for i,j,p in cells if i>j),
            'draw': fsum(p for i,j,p in cells if i==j),
            'away': fsum(p for i,j,p in cells if i<j),
            'btts_yes': fsum(p for i,j,p in cells if i>0 and j>0),
            'over_2_5': fsum(p for i,j,p in cells if i+j>=3),
            'omitted_probability': tail}
