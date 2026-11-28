"""Frozen numeric candidate; inputs and parameters come from the run ledger."""
import numpy as np


def predict(panel, spec, extra):
    px = panel.close
    shares = panel.float_shares.copy()
    vol = panel.vol_shares.copy()
    mask = np.isin(panel.board, ['main_a', 'star_a', 'growth_a'])
    if spec.get('expand_prefix'):
        mask |= np.char.startswith(panel.codes, '302')
    if spec.get('receipt_exclusion'):
        mask &= ~np.char.startswith(panel.codes, '689')
    if 'block_factor' in spec:
        with np.load(extra / 'blocks.npz') as z:
            assert np.array_equal(z['dates'], panel.dates) and np.array_equal(z['codes'], panel.codes)
            block = z['block_shares']
        exchange = spec.get('exchange')
        if exchange:
            block = block * np.char.endswith(panel.codes, exchange)
        vol = np.maximum(0.0, vol + spec['block_factor'] * block)
    finite = np.isfinite(px) & (px > 0) & np.isfinite(shares) & (shares > 0)
    cap = np.where(finite, px * shares, 0.0)
    if spec.get('circ_mv'):
        cap = np.where(finite & np.isfinite(panel.circ_mv), panel.circ_mv, cap)
    q = np.clip(np.divide(vol, shares, out=np.zeros_like(vol), where=finite & np.isfinite(vol)), 0, 1)
    if spec.get('reported_turnover'):
        q = np.where(finite & np.isfinite(panel.turnover_rate), np.clip(panel.turnover_rate / 100, 0, 1), q)
    if spec.get('nonlinear_replacement'):
        q = -np.expm1(-q)
    if spec.get('ipo_value'):
        with np.load(extra / 'lifecycle.npz') as z:
            assert np.array_equal(z['codes'], panel.codes)
            at_ipo = panel.dates[:,None] == z['list_date'][None,:]
        vwap = np.divide(panel.amount_cny, vol, out=px.copy(), where=vol > 0)
        adjust = np.where(at_ipo & finite & (vwap > 0), (px + vwap) / (2*px), 1)
        cap = cap * adjust
    lam = spec.get('decay', 0.9235)
    init = spec.get('initial_stat', 'mean')
    width = spec.get('init_window', 20)
    qbar = np.median(q[:width], axis=0) if init == 'median' else q[:width].mean(axis=0)
    prev = qbar / (1 - lam * (1 - qbar))
    if init == 'zero':
        prev = np.zeros_like(prev)
    turnover_cap = spec.get('turnover_cap', 1.0)
    q = np.minimum(q, turnover_cap)
    end_dates = None
    if spec.get('delist'):
        with np.load(extra / 'lifecycle.npz') as z:
            assert np.array_equal(z['codes'], panel.codes)
            end_dates = z['delist_date']
    levels = []
    mark = np.zeros_like(prev)
    for t, day in enumerate(q):
        fraction = day + lam * (1 - day) * prev
        if spec.get('pause_pool'):
            fraction = np.where(finite[t], fraction, prev)
        if spec.get('reset_gap'):
            fraction = np.where(finite[t], fraction, 0.0)
        value = cap[t] * fraction
        if spec.get('carry_mark'):
            value = np.where(finite[t], value, mark)
        if end_dates is not None:
            value = np.where(panel.dates[t] < end_dates, value, 0.0)
        mark = value
        prev = fraction
        levels.append(value[mask].sum())
    return np.asarray(levels)
