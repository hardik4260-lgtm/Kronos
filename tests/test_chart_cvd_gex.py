"""Unit tests for CVD and GEX chart panes. No network and no model download."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from plotly.subplots import make_subplots

WEBUI_DIR = Path(__file__).resolve().parents[1] / 'webui'
if str(WEBUI_DIR) not in sys.path:
    sys.path.insert(0, str(WEBUI_DIR))

def _axis_title(fig, axis_id):
    key = axis_id[0] + 'axis' + axis_id[1:]
    return getattr(fig.layout, key).title.text


from chart_panes import (  # noqa: E402
    NEGATIVE_COLOR,
    POSITIVE_COLOR,
    ZERO_DELTA_COLOR,
    add_cvd_pane,
    add_gex_pane,
    bar_volume_delta,
    cumulative_volume_delta,
    delta_moving_average,
    gamma_wall_strike,
    net_gamma_exposure,
    positive_negative_colors,
    prepared_gex,
)


def test_cumulative_volume_delta_uses_bar_split():
    # First bar: close >= open, so the whole volume is up volume.
    # Later bars: close >= previous close, not close >= open.
    open_prices = [10, 8, 14, 11]
    close_prices = [11, 10, 12, 12]
    volume = [5, 4, 6, 2]
    delta = bar_volume_delta(open_prices, close_prices, volume)

    # bar 0: 11 >= 10 -> +5
    # bar 1: close 10 >= previous close 11? no, even though 10 > open 8 -> -4
    # bar 2: 12 >= 10 -> +6, even though the candle itself closed down (12 < 14)
    # bar 3: 12 >= 12 -> +2
    assert np.allclose(delta, [5, -4, 6, 2])
    assert np.allclose(cumulative_volume_delta(open_prices, close_prices, volume), [5, 1, 7, 9])


def test_first_bar_down_when_close_below_open():
    delta = bar_volume_delta([10], [9], [7])
    assert np.allclose(delta, [-7])
    assert np.allclose(cumulative_volume_delta([10], [9], [7]), [-7])


def test_cvd_colors_follow_delta_sign_not_cumulative_sign():
    delta = np.array([10.0, 10.0, -3.0])
    cvd = np.cumsum(delta)
    assert np.all(cvd > 0)
    colors = positive_negative_colors(delta)
    assert colors == [POSITIVE_COLOR, POSITIVE_COLOR, NEGATIVE_COLOR]
    assert positive_negative_colors([0.0]) == [ZERO_DELTA_COLOR]


def test_delta_moving_average_and_omit_flag():
    averaged = delta_moving_average([1, 2, 3, 4], 2)
    assert np.isnan(averaged[0])
    assert np.allclose(averaged[1:], [1.5, 2.5, 3.5])
    from chart_panes import show_delta_ma
    assert show_delta_ma(20) is True
    assert show_delta_ma(None) is False
    assert show_delta_ma(0) is False


def test_net_gamma_exposure_keeps_gamma_sign():
    net = net_gamma_exposure([10, 20, 4], [0.2, -0.5, -1.5])
    assert np.allclose(net, [2.0, -10.0, -6.0])
    colors = positive_negative_colors(net)
    assert colors == [POSITIVE_COLOR, NEGATIVE_COLOR, NEGATIVE_COLOR]


def test_gamma_wall_is_max_absolute_gamma_not_max_net():
    # Strike 100 has the larger |OI * gamma|. Strike 110 has the larger |gamma|.
    strikes = [100, 110]
    gamma = [0.1, -0.9]
    open_interest = [1000, 10]
    net = net_gamma_exposure(open_interest, gamma)
    assert abs(net[0]) > abs(net[1])
    assert gamma_wall_strike(strikes, gamma) == 110


def test_gamma_wall_tie_keeps_the_first_strike():
    assert gamma_wall_strike([100, 105, 110], [0.2, -0.5, 0.5]) == 105


def test_prepared_gex_requires_real_rows():
    assert prepared_gex(None) is None
    assert prepared_gex(pd.DataFrame(columns=['strike', 'gamma', 'open_interest'])) is None
    assert prepared_gex(pd.DataFrame({'strike': [100], 'gamma': [0.2]})) is None
    assert prepared_gex(pd.DataFrame({
        'strike': [np.nan],
        'gamma': [0.2],
        'open_interest': [10],
    })) is None
    strikes, gamma, open_interest = prepared_gex(pd.DataFrame({
        'strike': [100, 105],
        'gamma': [0.2, -0.4],
        'open_interest': [10, 8],
    }))
    assert np.allclose(strikes, [100, 105])
    assert np.allclose(gamma, [0.2, -0.4])
    assert np.allclose(open_interest, [10, 8])


def _pane_figure(rows, secondary_on=()):
    specs = [[{'secondary_y': row in secondary_on}] for row in range(1, rows + 1)]
    return make_subplots(rows=rows, cols=1, shared_xaxes=False, specs=specs, subplot_titles=['Price'] + [''] * (rows - 1))


def test_cvd_pane_plots_cumulative_sum_and_delta_colors():
    # Bar 1 closes below the previous close, so its delta is negative, while
    # the running sum stays positive. Color follows the delta.
    open_prices = [10, 12, 9]
    close_prices = [11, 10, 12]
    volume = [10, 3, 4]
    delta = bar_volume_delta(open_prices, close_prices, volume)
    fig = _pane_figure(2, secondary_on={2})
    fig.add_trace(go.Candlestick(x=[1, 2, 3], open=open_prices, high=close_prices, low=open_prices, close=close_prices, name='Historical Data (400 data points)'), row=1, col=1)
    add_cvd_pane(fig, [1, 2, 3], open_prices, close_prices, volume, row=2, delta_ma_period=2)

    cvd_trace = next(trace for trace in fig.data if trace.name == 'CVD')
    assert np.allclose(delta, [10, -3, 4])
    assert np.allclose(cvd_trace.y, np.cumsum(delta))
    assert list(cvd_trace.marker.color) == positive_negative_colors(delta)
    assert cvd_trace.y[1] > 0
    assert list(cvd_trace.marker.color)[1] == NEGATIVE_COLOR
    zero_line = next(shape for shape in fig.layout.shapes if shape.y0 == 0 and shape.y1 == 0)
    assert zero_line.yref == cvd_trace.yaxis
    assert zero_line.yref != fig.data[0].yaxis
    ma_trace = next(trace for trace in fig.data if trace.name == 'Delta MA(2)')
    assert ma_trace.yaxis != cvd_trace.yaxis
    assert _axis_title(fig, cvd_trace.yaxis) == 'CVD'
    assert _axis_title(fig, ma_trace.yaxis) == 'Delta MA(2)'
    assert np.isnan(ma_trace.y[0])
    assert np.allclose(ma_trace.y[1:], delta_moving_average(delta, 2)[1:])


def test_cvd_moving_average_can_be_omitted():
    fig = _pane_figure(1)
    add_cvd_pane(fig, [1], [10], [11], [4], row=1, delta_ma_period=None)
    assert [trace.name for trace in fig.data] == ['CVD']


def test_gex_pane_uses_net_exposure_and_wall_on_its_own_axis():
    strikes = [100, 110, 120]
    gamma = [0.1, -0.9, 0.4]
    open_interest = [1000, 10, 20]
    fig = _pane_figure(2)
    fig.add_trace(go.Scatter(x=pd.date_range('2024-01-01', periods=3, freq='h'), y=[1, 2, 3], name='Price'), row=1, col=1)
    add_gex_pane(fig, strikes, gamma, open_interest, row=2)

    gex_trace = next(trace for trace in fig.data if trace.name == 'GEX')
    price_trace = fig.data[0]
    assert np.allclose(gex_trace.y, net_gamma_exposure(open_interest, gamma))
    assert list(gex_trace.marker.color) == positive_negative_colors(gex_trace.y)
    assert np.allclose(list(gex_trace.x), strikes)
    wall = gamma_wall_strike(strikes, gamma)
    assert wall == 110
    wall_line = next(shape for shape in fig.layout.shapes if shape.x0 == float(wall))
    assert wall_line.xref == gex_trace.xaxis
    assert wall_line.xref != price_trace.xaxis
    assert wall_line.yref == '%s domain' % gex_trace.yaxis
    labels = [ann.text for ann in fig.layout.annotations]
    assert 'Gamma wall 110' in labels


def test_empty_gex_pane_adds_nothing():
    fig = _pane_figure(1)
    add_gex_pane(fig, [], [], [], row=1)
    assert len(fig.data) == 0
    assert len(fig.layout.shapes) == 0


def _ohlcv_frame(rows, with_volume=True):
    close = np.linspace(100, 100 + rows - 1, rows)
    frame = pd.DataFrame({
        'timestamps': pd.date_range('2024-01-01', periods=rows, freq='h'),
        'open': close - 0.4,
        'high': close + 0.6,
        'low': close - 0.8,
        'close': close,
    })
    if with_volume:
        frame['volume'] = np.arange(1, rows + 1, dtype=float)
    return frame


def _load_chart(df, pred_df, gex_df=None, actual_df=None, delta_ma_period=20, lookback=20, pred_len=5):
    import app as webui_app
    chart_json = webui_app.create_prediction_chart(
        df,
        pred_df,
        lookback,
        pred_len,
        actual_df=actual_df,
        historical_start_idx=0,
        gex_df=gex_df,
        delta_ma_period=delta_ma_period,
    )
    return json.loads(chart_json)


def test_prediction_chart_omits_gex_without_rows_and_keeps_candles():
    df = _ohlcv_frame(30)
    pred_df = df.iloc[20:25][['open', 'high', 'low', 'close']].reset_index(drop=True)
    actual_df = df.iloc[20:25]
    payload = _load_chart(df, pred_df, actual_df=actual_df)
    names = [trace.get('name') for trace in payload['data']]
    assert names[0] == 'Historical Data (400 data points)'
    assert 'Prediction Data (120 data points)' in names
    assert 'Actual Data (120 data points)' in names
    assert 'CVD' in names
    assert 'Delta MA(20)' in names
    assert 'GEX' not in names
    assert payload['layout']['height'] == 880
    annotations = payload['layout'].get('annotations', [])
    assert any(item.get('text') == 'CVD' for item in annotations)
    assert not any('Gamma wall' in (item.get('text') or '') for item in annotations)
    assert not any(item.get('text') == 'GEX' for item in annotations)

    historical = payload['data'][0]
    assert historical['type'] == 'candlestick'
    assert np.allclose(historical['open'], df.iloc[:20]['open'])
    assert np.allclose(historical['close'], df.iloc[:20]['close'])
    prediction = next(trace for trace in payload['data'] if trace.get('name') == 'Prediction Data (120 data points)')
    assert prediction['type'] == 'candlestick'
    assert np.allclose(prediction['open'], pred_df['open'])
    assert np.allclose(prediction['close'], pred_df['close'])

    cvd = next(trace for trace in payload['data'] if trace.get('name') == 'CVD')
    plotted = pd.concat([df.iloc[:20], actual_df], ignore_index=True)
    expected = cumulative_volume_delta(plotted['open'], plotted['close'], plotted['volume'])
    assert np.allclose(cvd['y'], expected)
    assert cvd['marker']['color'] == positive_negative_colors(bar_volume_delta(plotted['open'], plotted['close'], plotted['volume']))
    ma = next(trace for trace in payload['data'] if trace.get('name') == 'Delta MA(20)')
    ma_key = 'yaxis' + ma['yaxis'][1:]
    cvd_key = 'yaxis' + cvd['yaxis'][1:]
    assert payload['layout'][cvd_key]['title']['text'] == 'CVD'
    assert payload['layout'][ma_key]['title']['text'] == 'Delta MA(20)'
    # Price domain sits above the CVD domain.
    assert payload['layout']['yaxis']['domain'][0] > payload['layout']['yaxis2']['domain'][1]


def test_prediction_chart_draws_gex_only_when_rows_are_supplied():
    df = _ohlcv_frame(30)
    pred_df = df.iloc[20:25][['open', 'high', 'low', 'close']].reset_index(drop=True)
    gex_df = pd.DataFrame({
        'strike': [100, 110, 120],
        'gamma': [0.1, -0.9, 0.4],
        'open_interest': [1000, 10, 20],
    })
    payload = _load_chart(df, pred_df, gex_df=gex_df)
    gex = next(trace for trace in payload['data'] if trace.get('name') == 'GEX')
    assert np.allclose(gex['y'], net_gamma_exposure(gex_df['open_interest'], gex_df['gamma']))
    assert np.allclose(gex['x'], gex_df['strike'])
    price = payload['data'][0]
    assert price['xaxis'] != gex['xaxis']
    assert gex['xaxis'] != 'x'
    annotations = [item.get('text') for item in payload['layout'].get('annotations', [])]
    assert 'Gamma wall 110' in annotations
    assert 'GEX' in annotations
    assert payload['layout']['height'] == 1080
    axis_key = 'xaxis' if gex['xaxis'] == 'x' else 'xaxis' + gex['xaxis'][1:]
    gex_axis = payload['layout'][axis_key]
    assert gex_axis['type'] == 'linear'
    assert gex_axis['title']['text'] == 'Strike'
    no_ma = _load_chart(df, pred_df, gex_df=gex_df, delta_ma_period=None)
    no_ma_names = [trace.get('name') for trace in no_ma['data']]
    assert 'CVD' in no_ma_names
    assert not any(name and str(name).startswith('Delta MA') for name in no_ma_names)


def test_prediction_chart_without_volume_or_gex_stays_a_single_price_pane():
    df = _ohlcv_frame(30, with_volume=False)
    pred_df = df.iloc[20:25][['open', 'high', 'low', 'close']].reset_index(drop=True)
    payload = _load_chart(df, pred_df)
    names = [trace.get('name') for trace in payload['data']]
    assert names == ['Historical Data (400 data points)', 'Prediction Data (120 data points)']
    assert payload['layout']['height'] == 600
    assert 'yaxis2' not in payload['layout']


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        bar_volume_delta([1, 2], [1, 2], [1])
    with pytest.raises(ValueError):
        net_gamma_exposure([1, 2], [0.1])
    with pytest.raises(ValueError):
        gamma_wall_strike([100], [0.1, 0.2])
