"""
Alignmentfinder.py -- compare where saved CIR events sit in Carrington longitude, to find
alignments between spacecraft.

    import Alignmentfinder            # or: from CIRID import Alignmentfinder

    event_list = sorted(glob.glob('CIR_Database/*.json'))   # paths, event dicts or selectors
    fig = Alignmentfinder.polar(event_list)    # R vs Carrington longitude, coloured by region
    fig = Alignmentfinder.linear(event_list)   # one panel per event: V and N vs longitude

Colours come from the ColorScheme in CIR_plotting (REGION_COLOR).
The spacecraft data of each event is loaded with CIR_events.load_event_data (CIRID.dataloader
unless you pass loader=...). Needed columns: R, CARR_LON, CARR_LON_RAD, LAT, V, N.
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:                                  # inside the CIRID package
    from .CIR_plotting import REGION_COLOR, REGION_LABEL, REGIONS
    from .CIR_events import _as_event, load_event_data, _BOUND_ORDER, _BOUND_NAMES
except ImportError:                   # the files in one folder
    from CIR_plotting import REGION_COLOR, REGION_LABEL, REGIONS
    from CIR_events import _as_event, load_event_data, _BOUND_ORDER, _BOUND_NAMES


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _events(event_list):
    """One event or a list of events -> list of event dicts."""
    if isinstance(event_list, (str, os.PathLike, dict)) or hasattr(event_list, 'event'):
        event_list = [event_list]
    return [_as_event(e) for e in event_list]


def _bounds(e):
    """[{'fw','si','bw','te': Timestamp}, ...], one per CIR of the event."""
    return [{b: pd.Timestamp(c['boundaries'][_BOUND_NAMES[b]]['time']) for b in _BOUND_ORDER}
            for c in e['CIRs']]


def _extent(bounds):
    """First forward wave and last trailing edge of the event."""
    return min(b['fw'] for b in bounds), max(b['te'] for b in bounds)


def _name(e, bounds):
    t0, t1 = _extent(bounds)
    return f"{e['spacecraft']} {t0:%Y-%m-%d}\u2013{t1:%m-%d}"


def _nearest(index, t):
    return index.get_indexer([pd.Timestamp(t)], method='nearest')[0]


# --------------------------------------------------------------------------
# polar plot
# --------------------------------------------------------------------------
def polar(event_list, loader=None, marker_size=4, webgl=False, title=None,
          show=False, html_path=None):
    """Scatter plot in polar coordinates: radius = R, angle = CARR_LON_RAD, one dot per data
    point inside a CIR, coloured by region (perturbed slow / perturbed fast / unperturbed
    fast wind). The first and the last point of every event are labelled with the latitude
    (LAT) and the month-day, e.g. '-3.2\u00b0 06-06'.

    event_list   saved event files (paths), event dicts or finished CIRSelectors
    loader       optional replacement for CIRID.dataloader.load
    webgl        True -> Scatterpolargl (faster for many events / long series)
    Returns a plotly Figure."""
    Scatter = go.Scatterpolargl if webgl else go.Scatterpolar
    pts = {r: {'r': [], 'th': [], 'hover': []} for r in REGION_COLOR}
    lab = {'r': [], 'th': [], 'text': [], 'pos': []}

    for e in _events(event_list):
        bounds = _bounds(e)
        data = load_event_data(e, padding='0D', loader=loader)
        name = _name(e, bounds)
        for bd in bounds:
            for region, a, z in REGIONS:
                seg = data.loc[bd[a]:bd[z], ['R', 'CARR_LON_RAD']].dropna()
                if len(seg) == 0:
                    continue
                pts[region]['r'].append(seg['R'].to_numpy())
                pts[region]['th'].append(seg['CARR_LON_RAD'].to_numpy())
                pts[region]['hover'].append(
                    np.asarray([f'{name}<br>{t:%Y-%m-%d %H:%M}' for t in seg.index]))

        # labels at the beginning and at the end of the event
        t_first, t_last = _extent(bounds)
        for t, pos in ((t_first, 'top center'), (t_last, 'bottom center')):
            i = _nearest(data.index, t)
            row = data.iloc[i]
            if not (np.isfinite(row['R']) and np.isfinite(row['CARR_LON_RAD'])):
                continue
            lat = row['LAT']
            lab['r'].append(row['R'])
            lab['th'].append(row['CARR_LON_RAD'])
            lab['text'].append(f"{lat:.1f}\u00b0 {data.index[i]:%m-%d}" if np.isfinite(lat)
                               else f"{data.index[i]:%m-%d}")
            lab['pos'].append(pos)

    fig = go.Figure()
    for region, d in pts.items():
        cat = lambda k: np.concatenate(d[k]) if d[k] else []
        fig.add_trace(Scatter(r=cat('r'), theta=cat('th'), thetaunit='radians', mode='markers',
                              marker=dict(size=marker_size, color=REGION_COLOR[region]),
                              name=REGION_LABEL[region], text=cat('hover'), hoverinfo='text'))
    fig.add_trace(Scatter(r=lab['r'], theta=lab['th'], thetaunit='radians',
                          mode='markers+text', text=lab['text'], textposition=lab['pos'],
                          textfont=dict(size=10), marker=dict(size=7, color='black',
                                                              symbol='circle-open'),
                          name='start / end', hoverinfo='skip', showlegend=False))

    ticks = np.arange(0, 360, 45)
    fig.update_layout(
        template='simple_white', height=700, title=title,
        legend=dict(orientation='h', y=-0.05, x=0.5, xanchor='center', itemsizing='constant'),
        polar=dict(
            angularaxis=dict(thetaunit='radians', direction='counterclockwise', rotation=0,
                             tickmode='array', tickvals=np.radians(ticks).tolist(),
                             ticktext=[f'{t}\u00b0' for t in ticks], showgrid=True),
            radialaxis=dict(title='R', rangemode='normal', showgrid=True)))
    if html_path:
        fig.write_html(html_path)
    if show:
        fig.show()
    return fig


# --------------------------------------------------------------------------
# linear plot
# --------------------------------------------------------------------------
def _unwrap_lon(lon):
    """Carrington longitude [deg] without the jump at 360 -> 0: it decreases continuously
    (e.g. 358, 359, 360, 361 ... instead of 358, 359, 0, 1 ...; the values are only the same
    modulo 360, the tick labels are written modulo 360)."""
    return np.degrees(np.unwrap(np.radians(lon)))


def _nice_step(span):
    for step in (1, 2, 5, 10, 15, 30, 45, 90):
        if span / step <= 8:
            return step
    return 90


def linear(event_list, padding='12h', loader=None, reverse_axis=True, panel_height=260,
           title=None, show=False, html_path=None):
    """One panel per event. V (black, left axis) and N (blue, right axis) against the
    Carrington longitude, with the three regions of every CIR shaded.

    Events that cross the 0/360 degree edge are not cut in two: the longitude is unwrapped
    so that the curve is continuous, and the axis is labelled modulo 360 (a dotted line marks
    the 360/0 crossing). Because the longitude of a spacecraft *decreases* with time, the axis
    runs from large to small values (reverse_axis=True) so that time still goes left to right.

    padding   extra time before / after the event (default 12 hours)
    Returns a plotly Figure."""
    events = _events(event_list)
    n = len(events)
    if n == 0:
        raise ValueError('event_list is empty')
    total = panel_height * n + 110
    gap = min(80 / total, 0.9 / (n - 1)) if n > 1 else 0.0
    titles = [_name(e, _bounds(e)) for e in events]
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, subplot_titles=titles,
                        vertical_spacing=gap,
                        specs=[[{'secondary_y': True}] for _ in range(n)])

    # Keep each event on the same Carrington-longitude branch.  Unwrap first
    # (so crossings remain continuous), then shift by whole rotations so its
    # first sample lies in [0, 360).  This also works for values already above
    # 360 degrees and for events spanning more than one rotation.
    event_data = []
    global_lo, global_hi = np.inf, -np.inf
    for e in events:
        data = load_event_data(e, padding=padding, loader=loader)
        data = data[data['CARR_LON'].notna()].copy()
        lon_values = _unwrap_lon(data['CARR_LON'].to_numpy())
        if len(lon_values):
            lon_values -= 360 * np.floor(lon_values[0] / 360)
            global_lo = min(global_lo, np.nanmin(lon_values))
            global_hi = max(global_hi, np.nanmax(lon_values))
        event_data.append((data, pd.Series(lon_values, index=data.index)))

    # One common tick grid and range for every panel.
    if np.isfinite(global_lo) and np.isfinite(global_hi):
        step = _nice_step(global_hi - global_lo)
        tickvals = np.arange(np.ceil(global_lo / step) * step,
                             global_hi + 1e-9, step)
        x_range = [global_hi, global_lo] if reverse_axis else [global_lo, global_hi]
    else:
        tickvals, x_range = np.array([]), None

    for i, (e, (data, lon)) in enumerate(zip(events, event_data), start=1):
        bounds = _bounds(e)
        fig.add_trace(go.Scatter(x=lon, y=data['V'], mode='lines', name='V',
                                 line=dict(color='black', width=1), showlegend=False,
                                 hovertemplate='%{x:.1f}\u00b0: %{y:.0f} km/s<extra></extra>'),
                      row=i, col=1, secondary_y=False)
        fig.add_trace(go.Scatter(x=lon, y=data['N'], mode='lines', name='N',
                                 line=dict(color='blue', width=1), showlegend=False,
                                 hovertemplate='%{x:.1f}\u00b0: %{y:.1f} cm\u207b\u00b3<extra></extra>'),
                      row=i, col=1, secondary_y=True)

        at = lambda t: lon.iloc[_nearest(lon.index, t)]
        for bd in bounds:                                  # shaded regions
            for region, a, z in REGIONS:
                x0, x1 = sorted((at(bd[a]), at(bd[z])))
                fig.add_vrect(x0=x0, x1=x1, fillcolor=REGION_COLOR[region], opacity=0.35,
                              line_width=0, layer='below', row=i, col=1)

        lo, hi = lon.min(), lon.max()
        for edge in np.arange(np.ceil(lo / 360) * 360, hi + 1e-9, 360):
            fig.add_vline(x=edge, line=dict(color='gray', width=1, dash='dot'),
                          row=i, col=1)
        fig.update_yaxes(row=i, col=1, secondary_y=False, title_text='V [km/s]')
        fig.update_yaxes(row=i, col=1, secondary_y=True, title_text='N [cm\u207b\u00b3]',
                         title_font_color='blue', tickfont_color='blue', showgrid=False)

    # Shared x-axis: identical limits and modulo-360 tick labels in every row.
    for i in range(1, n + 1):
        fig.update_xaxes(row=i, col=1, range=x_range, tickmode='array',
                         tickvals=tickvals.tolist(),
                         ticktext=[f'{v % 360:g}\u00b0' for v in tickvals],
                         title_text='Carrington longitude' if i == n else None,
                         showticklabels=(i == n))

    for region, color in REGION_COLOR.items():             # legend for the shades
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=REGION_LABEL[region],
                                 marker=dict(symbol='square', size=11, color=color, opacity=0.6)),
                      row=1, col=1, secondary_y=False)
    fig.update_layout(template='simple_white', height=total, title=title,
                      margin=dict(l=70, r=70, t=70 if title else 50, b=50),
                      legend=dict(orientation='h', y=1.0 + 30 / total, x=0.5, xanchor='center',
                                  yanchor='bottom'))
    if html_path:
        fig.write_html(html_path)
    if show:
        fig.show()
    return fig
