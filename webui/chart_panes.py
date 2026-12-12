"""CVD and GEX panes for the Kronos prediction chart.

CVD is computed from OHLCV bars. GEX is drawn only from strike, gamma, and
open interest values the caller supplies. This module does not load market
data and does not invent strikes, gamma, or open interest.
"""
import numpy as np
import pandas as pd

# Same green and red as the historical candles, so the lower panes match.
POSITIVE_COLOR = '#26A69A'
NEGATIVE_COLOR = '#EF5350'
ZERO_DELTA_COLOR = '#90A4AE'

GEX_COLUMNS = ('strike', 'gamma', 'open_interest')


def _as_float_array(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError('%s must be one-dimensional' % name)
    return array


def _same_length(arrays):
    length = arrays[0].shape[0]
    if any(array.shape[0] != length for array in arrays[1:]):
        raise ValueError('inputs must have the same length')
    return length


def bar_volume_delta(open_prices, close_prices, volume):
    """Per-bar volume delta from an OHLCV series.

    The feed is OHLCV bars, not ticks. A bar is an up bar when close >=
    previous close (first bar: close >= open). Its whole volume is up
    volume; otherwise the whole volume is down volume. Delta is +volume
    or -volume.
    """
    open_prices = _as_float_array(open_prices, 'open')
    close_prices = _as_float_array(close_prices, 'close')
    volume = _as_float_array(volume, 'volume')
    count = _same_length((open_prices, close_prices, volume))
    if count == 0:
        return np.asarray([], dtype=float)

    # The feed is OHLCV bars, not ticks. A bar is an up bar when close >=
    # previous close (first bar: close >= open). Its whole volume is up
    # volume; otherwise the whole volume is down volume. Delta is +volume
    # or -volume.
    up_bar = np.empty(count, dtype=bool)
    up_bar[0] = close_prices[0] >= open_prices[0]
    if count > 1:
        up_bar[1:] = close_prices[1:] >= close_prices[:-1]
    return np.where(up_bar, volume, -volume)


def cumulative_volume_delta(open_prices, close_prices, volume):
    """Running sum of per-bar volume delta."""
    delta = bar_volume_delta(open_prices, close_prices, volume)
    if delta.size == 0:
        return delta
    return np.cumsum(delta)


def positive_negative_colors(values, positive=POSITIVE_COLOR, negative=NEGATIVE_COLOR, zero=ZERO_DELTA_COLOR):
    """Green when a value is positive, red when it is negative.

    Zero is neither, so it keeps a neutral color. CVD passes each bar's
    delta (not the cumulative sum). GEX passes net open-interest * gamma.
    """
    signed = _as_float_array(values, 'values')
    colors = []
    for value in signed:
        if value > 0:
            colors.append(positive)
        elif value < 0:
            colors.append(negative)
        else:
            colors.append(zero)
    return colors


def show_delta_ma(period):
    """True when the per-bar delta moving average should be drawn."""
    if period is None:
        return False
    return int(period) > 0


def delta_moving_average(delta, period):
    """Simple moving average of per-bar delta. Earlier samples stay NaN."""
    period = int(period)
    if period <= 0:
        raise ValueError('moving-average period must be positive')
    values = _as_float_array(delta, 'delta')
    averaged = np.full(values.shape, np.nan, dtype=float)
    if values.size < period:
        return averaged
    cumulative = np.cumsum(values)
    window_sum = cumulative[period - 1:].copy()
    if period > 1:
        window_sum[1:] -= cumulative[:-period]
    averaged[period - 1:] = window_sum / float(period)
    return averaged


def net_gamma_exposure(open_interest, gamma):
    """Net gamma exposure at each strike: open interest * gamma.

    The sign of gamma is kept. A negative gamma stays negative exposure
    when open interest is positive.
    """
    open_interest = _as_float_array(open_interest, 'open_interest')
    gamma = _as_float_array(gamma, 'gamma')
    _same_length((open_interest, gamma))
    return open_interest * gamma


def gamma_wall_strike(strikes, gamma):
    """Strike with the highest absolute gamma.

    Ties keep the first strike. This is max |gamma|, not max |open interest * gamma|.
    """
    strike_values = np.asarray(strikes)
    gamma_values = _as_float_array(gamma, 'gamma')
    if strike_values.ndim != 1:
        raise ValueError('strikes must be one-dimensional')
    if strike_values.shape != gamma_values.shape:
        raise ValueError('strikes and gamma must have the same length')
    if strike_values.size == 0:
        raise ValueError('gamma wall requires at least one strike')
    if not np.any(np.isfinite(gamma_values)):
        raise ValueError('gamma wall requires a finite gamma')
    index = int(np.nanargmax(np.abs(gamma_values)))
    return strike_values[index]


def prepared_gex(gex_df):
    """Return finite strike, gamma, and open_interest columns, or None.

    None means the caller did not supply real rows. Callers must leave the
    GEX pane out in that case. Missing columns are not filled in.
    """
    if gex_df is None or not hasattr(gex_df, 'columns'):
        return None
    if any(column not in gex_df.columns for column in GEX_COLUMNS):
        return None
    if len(gex_df) == 0:
        return None
    strikes = pd.to_numeric(gex_df['strike'], errors='coerce')
    gamma = pd.to_numeric(gex_df['gamma'], errors='coerce')
    open_interest = pd.to_numeric(gex_df['open_interest'], errors='coerce')
    mask = strikes.notna() & gamma.notna() & open_interest.notna()
    if not bool(mask.any()):
        return None
    return (
        strikes[mask].to_numpy(dtype=float),
        gamma[mask].to_numpy(dtype=float),
        open_interest[mask].to_numpy(dtype=float),
    )


def series_x(frame):
    """X values for a frame, matching the price candles."""
    if 'timestamps' in frame.columns:
        return frame['timestamps'].tolist()
    return list(frame.index)


def _format_strike(strike):
    value = float(strike)
    if value.is_integer():
        return str(int(value))
    return format(value, 'g')


def add_cvd_pane(fig, x, open_prices, close_prices, volume, row, delta_ma_period=20):
    """Draw the CVD histogram on an existing subplot row.

    Bar height is the running cumulative sum of delta. Color is the sign of
    that bar's delta. The row must be created with a secondary y-axis when
    the moving average is enabled. Pass delta_ma_period=None to omit it.
    """
    import plotly.graph_objects as go

    delta = bar_volume_delta(open_prices, close_prices, volume)
    cvd = np.cumsum(delta) if delta.size else delta
    fig.add_trace(
        go.Bar(
            x=list(x),
            y=cvd,
            marker_color=positive_negative_colors(delta),
            name='CVD',
        ),
        row=row,
        col=1,
    )
    cvd_trace = fig.data[-1]
    fig.add_shape(
        type='line',
        x0=0,
        x1=1,
        y0=0,
        y1=0,
        xref='%s domain' % cvd_trace.xaxis,
        yref=cvd_trace.yaxis,
        line=dict(color='#78909C', width=1, dash='dash'),
        layer='below',
    )
    if show_delta_ma(delta_ma_period):
        period = int(delta_ma_period)
        fig.add_trace(
            go.Scatter(
                x=list(x),
                y=delta_moving_average(delta, period),
                mode='lines',
                name='Delta MA(%d)' % period,
                line=dict(color='#5C6BC0', width=1.5),
            ),
            row=row,
            col=1,
            secondary_y=True,
        )
        _set_axis_title(fig, fig.data[-1].yaxis, 'Delta MA(%d)' % period)
    # Set the primary title by axis id. update_yaxes(row, col) also rewrites
    # the secondary axis title on a pane that has one.
    _set_axis_title(fig, cvd_trace.yaxis, 'CVD')
    return fig


def _set_axis_title(fig, axis_id, title):
    key = axis_id[0] + 'axis' + axis_id[1:]
    getattr(fig.layout, key).title.text = title


def add_gex_pane(fig, strikes, gamma, open_interest, row):
    """Draw net gamma exposure with strike on the x-axis.

    Takes strike, gamma, and open interest columns and plots
    open interest * gamma. Positive bars are green and negative bars are
    red. The strike with the highest absolute gamma is marked with a
    vertical line and a "Gamma wall" label, on this pane only.

    Do not call this without real rows. An empty series leaves `fig`
    unchanged so the caller can omit the pane entirely.
    """
    import plotly.graph_objects as go

    strike_values = np.asarray(strikes, dtype=float)
    if strike_values.size == 0:
        return fig

    net = net_gamma_exposure(open_interest, gamma)
    wall = gamma_wall_strike(strike_values, gamma)
    fig.add_trace(
        go.Bar(
            x=strike_values,
            y=net,
            marker_color=positive_negative_colors(net),
            name='GEX',
            orientation='v',
        ),
        row=row,
        col=1,
    )
    gex_trace = fig.data[-1]
    fig.add_shape(
        type='line',
        x0=float(wall),
        x1=float(wall),
        y0=0,
        y1=1,
        xref=gex_trace.xaxis,
        yref='%s domain' % gex_trace.yaxis,
        line=dict(color='#F9A825', width=1.5, dash='dash'),
    )
    fig.add_annotation(
        x=float(wall),
        y=1,
        xref=gex_trace.xaxis,
        yref='%s domain' % gex_trace.yaxis,
        text='Gamma wall %s' % _format_strike(wall),
        showarrow=False,
        yanchor='bottom',
        font=dict(color='#F9A825', size=12),
    )
    fig.update_xaxes(title_text='Strike', type='linear', row=row, col=1)
    fig.update_yaxes(title_text='GEX', row=row, col=1)
    return fig
