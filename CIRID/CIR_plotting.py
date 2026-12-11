"""
CIR_plotting.py -- the figures shared by the interactive tool (CIR_detector_plotly) and by
the plots made from saved events (CIR_events).

Module switches (set them before building a figure):
    MARKERS_WEBGL  click-pickers / B markers drawn with WebGL (default True)
    USE_WEBGL      draw the data lines with WebGL too (default False)
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

N_PANELS = 6
MARKERS_WEBGL = True   # click-pickers and B markers drawn with WebGL (keeps the DOM light);
                       # set False if clicking does nothing / markers are missing
USE_WEBGL = False   # set True for very long series (>~100k points) once everything works


def _tstr(index):
    """DatetimeIndex -> array of wall-clock date strings.

    Strings are used on purpose: plotly.js shifts numeric (epoch) times by the browser's
    UTC offset but not date strings, which put every click / marker a time-zone offset
    (2 h in Austria in summer) away from the data."""
    fmt = '%Y-%m-%d %H:%M:%S' if (index.microsecond == 0).all() else '%Y-%m-%d %H:%M:%S.%f'
    return np.asarray(index.strftime(fmt))


def _to_ts(v):
    """Plotly gives back a date string (or, rarely, a number of ms since the epoch)."""
    if isinstance(v, (int, float, np.number)):
        return pd.to_datetime(float(v), unit='ms')
    return pd.to_datetime(v)


def _scatter(gl=None, **kw):
    kw.setdefault('hoverinfo', 'skip')       # data traces take no part in hover/select
    use_gl = USE_WEBGL if gl is None else gl
    return (go.Scattergl if use_gl else go.Scatter)(**kw)

PICK_COLS = ['V', 'N', 'T', 'B', 'B_R', 'S_P']   # column used by the invisible
                                                        # "picker" trace in each panel

# ---------------------------------------------------------------------------
# ColorScheme -- the single place that defines every colour
# ---------------------------------------------------------------------------
REGION_COLOR = {'slow': 'red',            # perturbed slow wind      (fw -> si)
                'fast': 'gold',           # perturbed fast wind      (si -> bw)
                'unperturbed': 'gray'}    # unperturbed fast wind    (bw -> te)
REGION_LABEL = {'slow': 'perturbed slow wind', 'fast': 'perturbed fast wind',
                'unperturbed': 'unperturbed fast wind'}
REGIONS = [('slow', 'fw', 'si'), ('fast', 'si', 'bw'), ('unperturbed', 'bw', 'te')]

# Other structures. HCS / CME / PR are shown only in the two B panels, on top of the regions.
STRUCT_COLOR = {'HCS': 'magenta', 'CME': 'blue', 'PR': 'darkblue', 'CIR': 'dimgray'}
B_STRUCTS = ('HCS', 'CME', 'PR')
B_PANEL_ROWS = (4, 5)
N_PANEL_ROW = 2                      # the panel that carries the uncertainty whiskers

# key, label, line colour, Interface code
BOUNDS = [
    ('si', 'Stream Interface', 'black', 2),
    ('fw', 'Forward Wave', 'black', 1),
    ('bw', 'Back Wave', 'black', 3),
    ('te', 'Trailing Edge', 'black', 4),
]
BOUND_COLOR = {k: c for k, _, c, _ in BOUNDS}

# Other structures that can be marked with a time range. The order is the order in which
# they are asked for: CIR 1, CIR 2, ..., then HCS 1, ..., CME 1, ..., PR 1, ...
STRUCT_ORDER = ['CIR', 'HCS', 'CME', 'PR']
STRUCT_LABEL = {'CIR': 'other CIR',
                'HCS': 'Heliospheric Current Sheet (HCS)',
                'CME': 'Coronal Mass Ejection (CME)',
                'PR': 'Polarity Reversal (PR)'}


try:                       # several legends in one figure need plotly >= 5.15
    go.Scatter(legend='legend2')
    _MULTI_LEGEND = True
except Exception:
    _MULTI_LEGEND = False


def _legend(name):
    return {'legend': name} if _MULTI_LEGEND else {}


def build_figure(df, pickers=True, title=None, max_points=6000, max_pickers=10000):
    """The 6-panel stack of plots (V, N, T, B, B components, S_p). `pickers=True` adds one invisible marker trace per
    panel, which is what receives click / box-select events."""
    fig = make_subplots(rows=N_PANELS, cols=1, shared_xaxes=True,
                        vertical_spacing=0.015)
    # thin the drawn data for speed (selections still snap to the full-resolution index)
    full_df = df
    df = full_df.iloc[::max(1, len(full_df) // max_points)]
    x = _tstr(df.index)
    line = lambda c: dict(color=c, width=1)

    for row, (col, ylabel) in enumerate(
            [('V', 'V [km/s]'), ('N', 'N [cm⁻³]'), ('T', 'T [K]')], start=1):
        fig.add_trace(_scatter(x=x, y=df[col], mode='lines', line=line('black'),
                                   name=col, showlegend=False), row=row, col=1)
        fig.update_yaxes(title_text=ylabel, row=row, col=1)

    # |B| coloured by polarity
    positive = df['POL'] > 0
    for mask, color, name in [(positive, 'tab:red', 'B (+)'), (~positive, 'tab:blue', 'B (−)')]:
        fig.add_trace(_scatter(
            gl=MARKERS_WEBGL, x=x[mask.to_numpy()], y=df['B'][mask], mode='markers',
            marker=dict(size=3, color={'tab:red': '#d62728', 'tab:blue': '#1f77b4'}[color]),
            name=name, **_legend('legend2')), row=4, col=1)
    fig.update_yaxes(title_text='B [nT]', row=4, col=1)

    # B components
    for col, color in [('B_R', 'red'), ('B_T', 'green'), ('B_N', 'blue')]:
        fig.add_trace(_scatter(x=x, y=df[col], mode='lines', line=line(color),
                                   name=col, **_legend('legend3')), row=5, col=1)
    fig.update_yaxes(title_text='B [nT]', row=5, col=1)

    # Plasma-beta-like S_p with the shaded 2.69–4 band
    fig.add_trace(_scatter(x=x, y=df['S_P'], mode='lines', line=line('black'),
                               name='S_p', showlegend=False), row=6, col=1)
    fig.add_hrect(y0=2.69, y1=4, fillcolor='grey', opacity=0.5, line_width=0,
                  row=6, col=1)
    fig.update_yaxes(title_text='S_p [eV cm²]', row=6, col=1)

    if pickers:
        pdf = full_df.iloc[::max(1, len(full_df) // max_pickers)]
        px_ = _tstr(pdf.index)
        for row, col in enumerate(PICK_COLS, start=1):
            fig.add_trace(_scatter(
                gl=MARKERS_WEBGL, x=px_, y=pdf[col], mode='markers',
                marker=dict(size=8, opacity=0),
                hoverinfo='x', showlegend=False, name=f'picker_{col}'),
                row=row, col=1)

    fig.update_layout(
        height=900, margin=dict(l=70, r=20, t=60, b=40),
        template='simple_white', hovermode='x')
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, y=0.985, yanchor='top'))
    if _MULTI_LEGEND:          # the legends of the two B panels sit inside those panels
        for lg, row in (('legend2', 4), ('legend3', 5)):
            top = fig.get_subplot(row, 1).yaxis.domain[1]
            fig.update_layout(**{lg: dict(x=0.995, y=top, xanchor='right', yanchor='top',
                                          orientation='h', itemsizing='constant',
                                          bgcolor='rgba(255,255,255,0.75)')})
    else:
        fig.update_layout(legend=dict(orientation='h', y=1.03))
    fig.update_xaxes(type='date', range=[str(df.index[0]), str(df.index[-1])])
    return fig


def _vline(t, color, dash='solid', width=2):
    return dict(type='line', xref='x', yref='paper', x0=str(t), x1=str(t),
                y0=0, y1=1, line=dict(color=color, width=width, dash=dash))


def _vrect(t0, t1, color, opacity, outline=False):
    line = dict(color=color, width=2, dash='dash') if outline else dict(width=0)
    return dict(type='rect', xref='x', yref='paper', x0=str(t0), x1=str(t1),
                y0=0, y1=1, fillcolor=color, opacity=opacity,
                line=line, layer='below')


def _vbox(t0, t1, color='gray'):
    """Outline only (no fill): marks a time range without colouring it."""
    return dict(type='rect', xref='x', yref='paper', x0=str(t0), x1=str(t1), y0=0, y1=1,
                fillcolor='rgba(0,0,0,0)', line=dict(color=color, width=1, dash='dot'),
                layer='below')


def struct_shapes(name, rng, opacity=0.5, outline=False):
    """HCS / CME / PR range: drawn in the two B panels only (not across the whole figure).
    Append these after the region shapes so that they end up on top of them."""
    return [dict(_vrect(*rng, STRUCT_COLOR[name], opacity, outline),
                 yref=f'y{r} domain', y0=0, y1=1) for r in B_PANEL_ROWS]


def region_shapes(bd, opacity=0.35):
    """The three coloured regions of one CIR; bd = {'fw','si','bw','te': Timestamp}."""
    return [_vrect(bd[a], bd[z], REGION_COLOR[r], opacity) for r, a, z in REGIONS]


def whisker_shapes(df, t, rng, row=N_PANEL_ROW, col='N'):
    """Uncertainty of a boundary as a horizontal whisker (with end caps) in the N panel,
    drawn at the N value of the boundary. No colour is used for uncertainties."""
    t0, t1 = rng
    n = df[col]
    i = df.index.get_indexer([pd.Timestamp(t)], method='nearest')[0]
    y = n.iloc[i]
    if not np.isfinite(y):
        y = n.median()
    span = n.max() - n.min()
    cap = 0.03 * span if np.isfinite(span) and span > 0 else 0.05 * (abs(y) or 1.0)
    xref = 'x' if row == 1 else f'x{row}'
    yref = 'y' if row == 1 else f'y{row}'
    ln = dict(color='black', width=2)
    return [dict(type='line', xref=xref, yref=yref, x0=str(t0), x1=str(t1), y0=y, y1=y, line=ln),
            dict(type='line', xref=xref, yref=yref, x0=str(t0), x1=str(t0), y0=y - cap, y1=y + cap, line=ln),
            dict(type='line', xref=xref, yref=yref, x0=str(t1), x1=str(t1), y0=y - cap, y1=y + cap, line=ln)]


def bound_label(t, text):
    """Small label ('FW', 'SI', ...) above a boundary line (the boundaries are all black)."""
    return dict(x=str(t), y=1, xref='x', yref='paper', text=text, showarrow=False,
                yanchor='bottom', font=dict(size=10))


def plot_identified(df, cir_bounds, structures=None, uncertainties=None, title=None,
                    widget=False, show=False, html_path=None):
    """Data + identified CIRs / structures.

    cir_bounds    list of {'fw','si','bw','te': Timestamp}, one per CIR
    structures    {'HCS'|'CME'|'PR': [(t0, t1), ...]}  ('CIR' entries are ignored: the CIR
                  regions are coloured through cir_bounds)
    uncertainties optional list (one per CIR) of {'fw','si','bw','te': (t0, t1)}; drawn as
                  whiskers in the N panel
    widget        True -> go.FigureWidget (needed inside the interactive tool)"""
    fig = build_figure(df, pickers=False, title=title)

    shapes, annotations = [], []
    for i, bd in enumerate(cir_bounds):
        shapes += region_shapes(bd)
        for b, *_ in BOUNDS:
            shapes.append(_vline(bd[b], BOUND_COLOR[b]))
            annotations.append(bound_label(bd[b], b.upper() + (str(i + 1) if len(cir_bounds) > 1 else '')))
        if uncertainties:
            for b, rng in uncertainties[i].items():
                shapes += whisker_shapes(df, bd[b], rng)
    for name in B_STRUCTS:                       # last: always on top of the region colours
        for rng in (structures or {}).get(name, []):
            shapes += struct_shapes(name, rng)
    fig.update_layout(shapes=shapes, annotations=annotations, dragmode='zoom')
    if widget:
        fig = go.FigureWidget(fig)
    if html_path:
        fig.write_html(html_path)          # or fig.write_image('CIR.png') with kaleido
    if show:
        fig.show()
    return fig


def plot_identified_CIR(CIR, bounds=None, structures=None, show=False, html_path=None):
    """Plot a single CIR DataFrame (e.g. one built by CIRSelector)."""
    if bounds is None:
        bounds = CIR.attrs.get('bounds')          # kept by CIRSelector
    if bounds is None:                            # otherwise recover from the Interface column
        bounds = {}
        for k, _, _, code in BOUNDS:
            hit = CIR.index[CIR['Interface'] == code]
            if len(hit) == 0:
                raise ValueError(f"boundary '{k}' (Interface == {code}) not found; pass bounds=... "
                                 "(two boundaries on the same timestamp share one Interface value)")
            bounds[k] = hit[0]
    if structures is None:  # recover from the HCS / CME flag columns
        structures = {}
        for name in B_STRUCTS:
            if name in CIR:
                for k in sorted(set(CIR[name].unique()) - {0}):
                    idx = CIR.index[CIR[name] == k]
                    structures.setdefault(name, []).append((idx[0], idx[-1]))
    return plot_identified(CIR, [bounds], structures, show=show, html_path=html_path)
