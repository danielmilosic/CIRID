"""
Plotly rewrite of the CIR identification tool, for use in a Jupyter notebook.

Requirements:  pip install plotly ipywidgets anywidget pandas pyarrow

Usage in a notebook:
    from cir_plotly import CIRSelector
    sel = CIRSelector(spacecraft_df)
    sel.show()
    # ... click / drag in the figure ...
    CIR = sel.CIR            # available once the last step is done
    sel.CIRs                 # all CIRs: the main one first, then any additional CIRs
    sel.structures           # {'HCS': [(t0, t1), ...], 'CME': [...], 'CIR': [...]}
    save_to_CIR_data_base(CIR)
"""
import functools
from collections import namedtuple
import html
import traceback

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ipywidgets as widgets
from IPython.display import display

# --------------------------------------------------------------------------
# 1. Automatic suggestions (same logic as before, minus debug prints and
#    in-place mutation of the input)
# --------------------------------------------------------------------------
def _first_calm_window(index, ok, cand, window):
    """First label t in `cand` for which (t, t+window] is non-empty and `ok` is True
    for every sample in it. Vectorised replacement for the per-candidate loop."""
    bad_cs = np.cumsum(~ok)
    pos = index.get_indexer(cand)
    hi = index.searchsorted(cand + window, side='right')
    good = (hi > pos + 1) & (bad_cs[hi - 1] - bad_cs[pos] == 0)
    return cand[good][0] if good.any() else None


def suggest(spacecraft_df, si=None, fw=None, bw=None, te=None):
    df = spacecraft_df[['V', 'N', 'P', 'CARR_LON', 'S_P']].sort_index()
    df = df[~df.index.duplicated(keep='first')]
    df = df.fillna(df.min())

    max_v_index = df['V'].idxmax()
    max_n_index = df['N'].idxmax()
    low_p = 0.5 * (df['P'].max() - df['P'].min())

    def entry(t):
        return {'time': t, 'carr_lon': df.loc[t, 'CARR_LON']}

    # Stream interface
    stream_interface = entry(si if si is not None else max_n_index)

    # Trailing edge
    not_hss = df[max_v_index:]
    not_hss = not_hss[not_hss['S_P'] < 2.6]

    trailing_edge_index = df.index[-1]
    if len(not_hss) >= 2:
        found = _first_calm_window(df.index, (df['S_P'] < 2.6).to_numpy(),
                                   not_hss.index, pd.Timedelta(hours=5))
        if found is not None:
            trailing_edge_index = found
        ref = max_n_index if si is None else si
        if trailing_edge_index < ref:
            trailing_edge_index = df.index[-1]
    trailing_edge = entry(te if te is not None else trailing_edge_index)

    # Back wave
    fast_wind = df[stream_interface['time']:trailing_edge['time']]
    back_wave_index = fast_wind.index[-1]
    calm = fast_wind[fast_wind['P'] < low_p]
    if len(calm) > 2:
        found = _first_calm_window(fast_wind.index, (fast_wind['P'] < low_p).to_numpy(),
                                   calm.index, pd.Timedelta(hours=1))
        if found is not None:
            back_wave_index = found
    back_wave = entry(bw if bw is not None else back_wave_index)

    # Front wave
    slow_wind = df[:stream_interface['time']]
    front_wave_index = slow_wind.index[0]
    perturbed = slow_wind[slow_wind['P'] > low_p]
    if len(perturbed) > 2:
        front_wave_index = perturbed.index[0]
    front_wave = entry(fw if fw is not None else front_wave_index)

    return stream_interface, front_wave, back_wave, trailing_edge


# --------------------------------------------------------------------------
# 2. Figure construction
# --------------------------------------------------------------------------
N_PANELS = 6
MARKERS_WEBGL = True   # click-pickers and B markers drawn with WebGL (keeps the DOM light);
                       # set False if clicking does nothing / markers are missing
USE_WEBGL = False   # set True for very long series (>~100k points) once everything works


def _ms(index):
    """DatetimeIndex -> float ms since epoch (plotly date axes accept this; much
    lighter to send and parse than strings)."""
    return index.values.astype('datetime64[ms]').astype('int64').astype('float64')


def _to_ts(v):
    """Plotly gives back either a number (ms) or a date string."""
    if isinstance(v, (int, float, np.number)):
        return pd.to_datetime(float(v), unit='ms')
    return pd.to_datetime(v)


def _scatter(gl=None, **kw):
    kw.setdefault('hoverinfo', 'skip')       # data traces take no part in hover/select
    use_gl = USE_WEBGL if gl is None else gl
    return (go.Scattergl if use_gl else go.Scatter)(**kw)

PICK_COLS = ['V', 'N', 'T', 'B', 'B_R', 'S_P']   # column used by the invisible
                                                        # "picker" trace in each panel

# key, label, line colour, Interface code
BOUNDS = [
    ('si', 'Stream Interface', 'black', 2),
    ('fw', 'Forward Wave', 'red', 1),
    ('bw', 'Back Wave', 'red', 3),
    ('te', 'Trailing Edge', 'orange', 4),
]
BOUND_COLOR = {k: c for k, _, c, _ in BOUNDS}

# Other structures that can be marked with a time range
STRUCT_ORDER = ['HCS', 'CME', 'CIR']
STRUCT_LABEL = {'HCS': 'Heliospheric Current Sheet (HCS)',
                'CME': 'Coronal Mass Ejection (CME)',
                'CIR': 'other CIR'}
STRUCT_COLOR = {'HCS': 'purple', 'CME': 'teal', 'CIR': 'steelblue'}

MAX_PER_STRUCT = 9

Step = namedtuple('Step', 'key kind text bound unc cir struct', defaults=(None, False, 1, None))


def _prefix(cir):
    """Key prefix of CIR number `cir` ('' for the main CIR, 'c2_', 'c3_', ... for the others)."""
    return '' if cir == 1 else f'c{cir}_'


def _struct_ranges(picks):
    """{'HCS': [(t0, t1), ...], 'CME': [...], 'CIR': [...]} from the accepted picks."""
    out = {}
    for name in STRUCT_ORDER:
        rs = [picks[f'{name}_{i}'] for i in range(1, MAX_PER_STRUCT + 1) if f'{name}_{i}' in picks]
        if rs:
            out[name] = rs
    return out


def _cir_steps(cir, two):
    """Point + uncertainty-range steps for SI, FW, BW, TE of CIR number `cir`."""
    pre = _prefix(cir)
    tag = f' (CIR {cir})' if two else ''
    steps = []
    for b, label, _, _ in BOUNDS:
        steps.append(Step(pre + b, 'point', f'Click the <b>{label}</b>{tag}', b, False, cir))
        steps.append(Step(pre + b + '_unc', 'range',
                          f'Drag an uncertainty range for the <b>{label}</b>{tag}', b, True, cir))
    return steps


def build_figure(df, pickers=True, title=None, max_points=6000, max_pickers=10000):
    """The 7-panel stack of plots. `pickers=True` adds one invisible marker trace per
    panel, which is what receives click / box-select events."""
    fig = make_subplots(rows=N_PANELS, cols=1, shared_xaxes=True,
                        vertical_spacing=0.01)
    # thin the drawn data for speed (selections still snap to the full-resolution index)
    full_df = df
    df = full_df.iloc[::max(1, len(full_df) // max_points)]
    x = _ms(df.index)
    line = lambda c: dict(color=c, width=1)

    for row, (col, ylabel) in enumerate(
            #[('V', 'V [km/s]'), ('N', 'N [cm⁻³]'), ('P', 'P [nPa]'), ('T', 'T [K]')], start=1):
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
            name=name), row=4, col=1)
    fig.update_yaxes(title_text='B [nT]', row=4, col=1)

    # B components
    for col, color in [('B_R', 'red'), ('B_T', 'green'), ('B_N', 'blue')]:
        fig.add_trace(_scatter(x=x, y=df[col], mode='lines', line=line(color),
                                   name=col), row=5, col=1)
    fig.update_yaxes(title_text='B [nT]', row=5, col=1)

    # Plasma-beta-like S_p with the shaded 2.69–4 band
    fig.add_trace(_scatter(x=x, y=df['S_P'], mode='lines', line=line('black'),
                               name='S_p', showlegend=False), row=6, col=1)
    fig.add_hrect(y0=2.69, y1=4, fillcolor='grey', opacity=0.5, line_width=0,
                  row=6, col=1)
    fig.update_yaxes(title_text='S_p [eV cm²]', row=6, col=1)

    if pickers:
        pdf = full_df.iloc[::max(1, len(full_df) // max_pickers)]
        px_ = _ms(pdf.index)
        for row, col in enumerate(PICK_COLS, start=1):
            fig.add_trace(_scatter(
                gl=MARKERS_WEBGL, x=px_, y=pdf[col], mode='markers',
                marker=dict(size=8, opacity=0),
                hoverinfo='x', showlegend=False, name=f'picker_{col}'),
                row=row, col=1)

    fig.update_layout(
        height=800, margin=dict(l=70, r=20, t=40, b=40),
        template='simple_white', hovermode='x',
        legend=dict(orientation='h', y=1.03),
        title=title)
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


def _safe(method):
    """Widget callbacks swallow exceptions silently; show them in the status label instead."""
    @functools.wraps(method)
    def wrapper(self, *a, **k):
        try:
            return method(self, *a, **k)
        except Exception:
            self.label.value = ('<pre style="color:red">' +
                                html.escape(traceback.format_exc()) + '</pre>')
    return wrapper


# --------------------------------------------------------------------------
# 3. Interactive selector
# --------------------------------------------------------------------------
class CIRSelector:
    """Interactive CIR identification.

    Flow
      1. interval      drag a box around the time interval of interest
      2. structures    "Is there another structure?"  Press HCS+ / CME+ / CIR+ once per
                       structure (the number shows the count; none is fine) and press Accept
      3. for every structure, one by one: drag its time range
      4. SI, FW, BW, TE of the main CIR (point + uncertainty range each)
      5. the same SI/FW/BW/TE steps for each additional CIR; its suggestions are
         computed inside the time range you gave for it

    Point steps:  click (nearest sample is taken), then press 'Accept'. 'Accept' without
                  clicking takes the dashed automatic suggestion.
    Range steps:  drag a horizontal box in any panel, then press 'Accept'.
    Nothing is committed until 'Accept' is pressed.

    Results: .CIR (main), .CIRs (list of all CIRs), .CIR2 (second CIR or None),
             .structures ({'HCS': [(t0, t1), ...], 'CME': [...], 'CIR': [...]})
    """

    INITIAL_STEPS = [
        Step('interval', 'range', 'Drag a box to select the time interval of interest'),
        Step('structures', 'question', 'Is there <b>another structure</b>?'),
    ]

    def __init__(self, spacecraft_df, duplicates='first'):
        """`duplicates`: what to do with rows that share a timestamp -- 'first' / 'last'
        keep one of them, 'mean' averages the numeric columns. (The tool needs a unique,
        sorted time index.)"""
        if duplicates not in ('first', 'last', 'mean'):
            raise ValueError("duplicates must be 'first', 'last' or 'mean'")
        df = spacecraft_df.sort_index()
        n_dup = int(df.index.duplicated().sum())
        if n_dup:
            if duplicates == 'mean':
                df = df.groupby(level=0).mean(numeric_only=True)
            else:
                df = df[~df.index.duplicated(keep=duplicates)]
            print(f'CIRSelector: {n_dup} rows with duplicate timestamps were merged '
                  f"(duplicates='{duplicates}'); the results are based on the de-duplicated data.")
        self.full = df
        self.CIR = self.CIR2 = None
        self.CIRs = []
        self.structures = {}
        self._build_ui()
        self._restart()

    # ---------- UI ----------
    def _build_ui(self):
        self.label = widgets.HTML()
        self.btn_accept = widgets.Button(description='Accept', icon='check', button_style='success')
        # one "HCS+  2  -" group per structure type: '+' adds one, the number is the count
        self.counts = {n: 0 for n in STRUCT_ORDER}
        self.count_labels, self.groups = {}, {}
        for n in STRUCT_ORDER:
            add = widgets.Button(description=f'{n}', tooltip=f'Add one {STRUCT_LABEL[n]}',
                                 layout=widgets.Layout(width='70px'))
            add.style.button_color = STRUCT_COLOR[n]
            add.style.text_color = 'white'
            # sub = widgets.Button(description='\u2212', tooltip=f'Remove one {n}',
            #                      layout=widgets.Layout(width='32px'))
            lab = widgets.HTML('<b>0</b>', layout=widgets.Layout(width='26px'))
            add.on_click(lambda _, n=n: self._bump(n, +1))
            # sub.on_click(lambda _, n=n: self._bump(n, -1))
            self.count_labels[n] = lab
            g = widgets.HBox([add, lab], layout=widgets.Layout(align_items='center'))
            g.layout.display = 'none'
            self.groups[n] = g
        self.btn_undo = widgets.Button(description='Undo', icon='undo')
        self.btn_restart = widgets.Button(description='Restart', icon='refresh')
        self.btn_accept.on_click(lambda _: self._accept())
        self.btn_undo.on_click(lambda _: self._undo())
        self.btn_restart.on_click(lambda _: self._restart())
        self.box = widgets.VBox()

    def show(self):
        display(self.box)

    def _render(self):
        buttons = widgets.HBox([self.btn_accept, *self.groups.values(),
                                self.btn_undo, self.btn_restart])
        self.box.children = (self.label, buttons, self.fig)

    def _set_count(self, name, n):
        self.counts[name] = max(0, min(MAX_PER_STRUCT, n))
        self.count_labels[name].value = f'<b>{self.counts[name]}</b>'

    @_safe
    def _bump(self, name, delta):
        st = self._cur()
        if st is not None and st.kind == 'question':
            self._set_count(name, self.counts[name] + delta)

    # ---------- state ----------
    @_safe
    def _restart(self):
        self.df = self.full
        self.steps = list(self.INITIAL_STEPS)
        self.step = 0
        self.picks = {}
        self.pending = None
        self._sug_cache = {}
        self.CIR = self.CIR2 = None
        self.CIRs = []
        self.structures = {}
        for n in STRUCT_ORDER:
            self._set_count(n, 0)
        self._make_figure()
        self._draw()
        self._render()

    @_safe
    def _undo(self):
        if self.pending is not None and self._cur() is not None:
            self.pending = None          # first Undo just clears the unaccepted selection
            self._draw()
            return
        if self.step == 0:
            return
        self.step -= 1
        self.pending = None
        self.CIR = self.CIR2 = None
        self.CIRs = []
        self.structures = {}
        st = self.steps[self.step]
        self.picks.pop(st.key, None)
        if st.kind == 'question':
            del self.steps[self.step + 1:]       # the structure-dependent steps are rebuilt
        if self.step == 0:
            self._restart()
            return
        self._make_figure()
        self._draw()
        self._render()

    def _cur(self):
        return self.steps[self.step] if self.step < len(self.steps) else None

    def _make_figure(self):
        self.fig = go.FigureWidget(build_figure(self.df))
        for tr in self.fig.data[-N_PANELS:]:
            tr.on_click(self._on_click)
            tr.on_selection(self._on_select)

    def _snap(self, t):
        i = self.df.index.get_indexer([pd.Timestamp(t)], method='nearest')[0]
        return self.df.index[i]

    # ---------- suggestions ----------
    def _cir_df(self, cir):
        """Data used for suggestions: the whole interval for CIR 1, the user-given
        time range for the other CIR."""
        rng = self.picks.get(f'CIR_{cir - 1}') if cir >= 2 else None
        if rng:
            t0, t1 = rng
            sub = self.df.loc[t0:t1]
            if len(sub) >= 10:
                return sub
        return self.df

    def _suggestions(self, cir):
        pre = _prefix(cir)
        key = (cir, tuple(self.picks.get(pre + b) for b, *_ in BOUNDS),
               self.picks.get(f'CIR_{cir - 1}') if cir >= 2 else None,
               self.df.index[0], self.df.index[-1])
        if key not in self._sug_cache:
            self._sug_cache[key] = self._compute_suggestions(cir)
        return self._sug_cache[key]

    def _compute_suggestions(self, cir):
        pre = _prefix(cir)
        try:
            si, fw, bw, te = suggest(self._cir_df(cir),
                                     si=self.picks.get(pre + 'si'), fw=self.picks.get(pre + 'fw'),
                                     bw=self.picks.get(pre + 'bw'), te=self.picks.get(pre + 'te'))
            return {'si': si['time'], 'fw': fw['time'], 'bw': bw['time'], 'te': te['time']}
        except Exception:
            return {}

    # ---------- drawing ----------
    def _draw(self, light=False):
        st = self._cur()
        kind = st.kind if st else None
        for g in self.groups.values():
            g.layout.display = '' if kind == 'question' else 'none'
        shapes = []

        # accepted structure ranges
        for name, ranges in _struct_ranges(self.picks).items():
            for rng in ranges:
                shapes.append(_vrect(*rng, STRUCT_COLOR[name], 0.2))
        # accepted boundaries and uncertainty ranges of all CIRs
        for cir in range(1, MAX_PER_STRUCT + 2):
            pre = _prefix(cir)
            for b, _, color, _ in BOUNDS:
                if pre + b in self.picks:
                    shapes.append(_vline(self.picks[pre + b], color))
                if pre + b + '_unc' in self.picks:
                    shapes.append(_vrect(*self.picks[pre + b + '_unc'], color, 0.25))

        # not-yet-accepted selection / suggestion
        self._current_suggestion = None
        if kind == 'point':
            color = BOUND_COLOR[st.bound]
            if self.pending is not None:
                shapes.append(_vline(self.pending, color, dash='dot', width=3))
            else:
                self._current_suggestion = self._suggestions(st.cir).get(st.bound)
                if self._current_suggestion is not None:
                    shapes.append(_vline(self._current_suggestion, color, dash='dash'))
        elif kind == 'range' and self.pending is not None:
            if st.struct:
                color = STRUCT_COLOR[st.struct]
            else:
                color = BOUND_COLOR[st.bound] if st.bound else 'royalblue'
            shapes.append(_vrect(*self.pending, color, 0.35))

        with self.fig.batch_update():
            self.fig.layout.shapes = tuple(shapes)
            if not light:                              # only needed on a step change
                self.fig.layout.dragmode = 'select' if kind == 'range' else 'zoom'
                self.fig.layout.selectdirection = 'h'
                for tr in self.fig.data[-N_PANELS:]:  # clear leftover selection boxes
                    tr.selectedpoints = None

        # status text and Accept button state
        if kind is None:
            self.btn_accept.disabled = True
            return
        head = f'<b>Step {self.step + 1}/{len(self.steps)}:</b> {st.text}'
        if kind == 'question':
            self.label.value = (head + ' Press <b>HCS</b>, <b>CME</b> or <b>CIR</b> once for '
                                'each such structure, then press <b>Accept</b>.')
            self.btn_accept.disabled = False
        elif kind == 'point':
            text = head + '.'
            if self.pending is not None:
                text += (f' Selected <code>{self.pending}</code> (dotted). Press <b>Accept</b> '
                         'to confirm, or click again to change.')
            elif self._current_suggestion is not None:
                text += ' Click to choose, or press <b>Accept</b> to use the dashed suggestion.'
            else:
                text += ' Click to choose, then press <b>Accept</b>.'
            self.label.value = text
            self.btn_accept.disabled = self.pending is None and self._current_suggestion is None
        else:
            text = head + '.'
            if self.pending is not None:
                text += ' Press <b>Accept</b> to confirm, or drag again to change.'
            else:
                text += ' Drag a box, then press <b>Accept</b>.'
            self.label.value = text
            self.btn_accept.disabled = self.pending is None

    # ---------- event handlers (these only set a pending selection) ----------
    @_safe
    def _on_click(self, trace, points, state):
        st = self._cur()
        if st is None or st.kind != 'point' or not points.point_inds:
            return
        self.pending = self._snap(_to_ts(trace.x[points.point_inds[0]]))
        self._draw(light=True)

    @_safe
    def _on_select(self, trace, points, selector):
        st = self._cur()
        if st is None or st.kind != 'range':
            return
        xr = getattr(selector, 'xrange', None)
        if not xr:
            return
        t0, t1 = sorted(_to_ts(v) for v in xr)
        self.pending = (t0, t1)
        self._draw(light=True)

    # ---------- commit ----------
    @_safe
    def _accept(self):
        st = self._cur()
        if st is None:
            return

        if st.kind == 'question':
            counts = dict(self.counts)
            self.picks[st.key] = counts
            new = []
            for n in STRUCT_ORDER:
                for i in range(1, counts[n] + 1):
                    num = f' ({i}/{counts[n]})' if counts[n] > 1 else ''
                    new.append(Step(f'{n}_{i}', 'range',
                                    f'Drag the time range of the <b>{STRUCT_LABEL[n]}</b>{num}',
                                    struct=n))
            n_cirs = 1 + counts['CIR']
            for k in range(1, n_cirs + 1):
                new += _cir_steps(k, n_cirs > 1)
            self.steps = self.steps[:self.step + 1] + new
            self._advance()

        elif st.kind == 'point':
            t = self.pending if self.pending is not None else self._current_suggestion
            if t is None:
                return
            self.picks[st.key] = self._snap(t)
            self._advance()

        elif st.kind == 'range':
            if self.pending is None:
                return
            t0, t1 = self.pending
            if st.key == 'interval':
                sub = self.full.loc[t0:t1]
                if len(sub) < 10:
                    self.label.value += ' <span style="color:red">Selection too small.</span>'
                    return
                self.df = sub
                self.picks[st.key] = (t0, t1)
                self.step += 1
                self.pending = None
                self._make_figure()
                self._draw()
                self._render()
            else:
                self.picks[st.key] = (self._snap(t0), self._snap(t1))
                self._advance()

    def _advance(self):
        self.pending = None
        self.step += 1
        if self.step >= len(self.steps):
            self._finalize()
        else:
            self._draw()

    # ---------- result ----------
    def _build_cir(self, pre):
        p = self.picks
        fw, si, bw, te = p[pre + 'fw'], p[pre + 'si'], p[pre + 'bw'], p[pre + 'te']

        CIR = self.df.loc[fw - pd.Timedelta('1D'): te + pd.Timedelta('1D')].copy()
        CIR['Interface'] = 0.0
        CIR['Interface_uncertainty'] = 0.0
        for b, _, _, code in BOUNDS:
            CIR.loc[p[pre + b], 'Interface'] = code
            for t in p[pre + b + '_unc']:
                CIR.loc[t, 'Interface_uncertainty'] = code + 0.5

        CIR['Region'] = 0
        CIR.loc[fw:si, 'Region'] = 1
        CIR.loc[si:bw, 'Region'] = 2
        CIR.loc[bw:te, 'Region'] = 3

        CIR.attrs['bounds'] = {b: p[pre + b] for b, *_ in BOUNDS}   # exact boundaries
        ranges = _struct_ranges(p)
        for name in ('HCS', 'CME'):          # k inside the k-th range you gave, 0 elsewhere
            CIR[name] = 0
            for k, (t0, t1) in enumerate(ranges.get(name, []), start=1):
                CIR.loc[t0:t1, name] = k
        return CIR

    def _finalize(self):
        p = self.picks
        n_cirs = 1 + p.get('structures', {}).get('CIR', 0)
        prefixes = [_prefix(k) for k in range(1, n_cirs + 1)]

        self.structures = _struct_ranges(p)
        self.CIRs = [self._build_cir(pre) for pre in prefixes]
        self.CIR = self.CIRs[0]
        self.CIR2 = self.CIRs[1] if n_cirs > 1 else None

        for g in self.groups.values():
            g.layout.display = 'none'
        self.btn_accept.disabled = True
        self.label.value = ('<b>Done.</b> Results: <code>selector.CIR</code>'
                            + (f', <code>selector.CIRs</code> ({n_cirs} CIRs)' if n_cirs > 1 else '')
                            + ', <code>selector.structures</code>.')
        bounds = [{b: p[pre + b] for b, *_ in BOUNDS} for pre in prefixes]
        self.fig = plot_identified(self.df, bounds, self.structures)
        self._render()


# --------------------------------------------------------------------------
# 4. Plot of the final result
# --------------------------------------------------------------------------
def plot_identified(df, cir_bounds, structures=None, show=False, html_path=None):
    """`cir_bounds`: list of {'fw','si','bw','te'} timestamps, one per CIR.
    `structures`: {'HCS'|'CME'|'CIR': [(t0, t1), ...]}."""
    fig = go.FigureWidget(build_figure(df, pickers=False))

    shapes = [_vrect(*rng, STRUCT_COLOR[name], 0.25)
              for name, rngs in (structures or {}).items() for rng in rngs]
    for bd in cir_bounds:
        fw, si, bw, te = bd['fw'], bd['si'], bd['bw'], bd['te']
        shapes += [_vrect(fw, si, 'orange', 0.35), _vrect(si, bw, 'red', 0.35),
                   _vrect(bw, te, 'grey', 0.35)]
        shapes += [_vline(fw, 'red'), _vline(si, 'black'), _vline(bw, 'red'), _vline(te, 'orange')]
    fig.layout.shapes = tuple(shapes)
    fig.layout.dragmode = 'zoom'

    if html_path:
        fig.write_html(html_path)          # or fig.write_image('CIR.png') with kaleido
    if show:
        fig.show()
    return fig


def plot_identified_CIR(CIR, bounds=None, structures=None, show=False, html_path=None):
    """Plot a single CIR DataFrame (e.g. one loaded from the database)."""
    if bounds is None:
        bounds = CIR.attrs.get('bounds')          # kept by CIRSelector (not saved in parquet)
    if bounds is None:                            # otherwise recover from the Interface column
        bounds = {}
        for k, _, _, code in BOUNDS:
            hit = CIR.index[CIR['Interface'] == code]
            if len(hit) == 0:
                raise ValueError(f"boundary '{k}' (Interface == {code}) not found; pass bounds=... "
                                 "(two boundaries on the same timestamp share one Interface value)")
            bounds[k] = hit[0]
    if structures is None:  # recover from the 0/1 flag columns
        structures = {}
        for name in ('HCS', 'CME'):
            if name in CIR:
                for k in sorted(set(CIR[name].unique()) - {0}):
                    idx = CIR.index[CIR[name] == k]
                    structures.setdefault(name, []).append((idx[0], idx[-1]))
    return plot_identified(CIR, [bounds], structures, show=show, html_path=html_path)


# --------------------------------------------------------------------------
# 5. Database helpers (unchanged)
# --------------------------------------------------------------------------
from CIRID.utils import spacecraft_ID


def save_to_CIR_data_base(CIR):
    spacecraft = spacecraft_ID(CIR)
    day1 = CIR.index[0].strftime('%Y-%m-%d')
    lastday = CIR.index[-1].strftime('%Y-%m-%d')
    name = spacecraft + day1 + '---' + lastday
    CIR.to_parquet('CIR_Database/' + name + '.parquet')


def load_CIR(month, concat=False):
    from CIRID import filefinder

    root_dir = 'CIR_Database'
    files = filefinder.find_parquet_files(root_dir, month)
    if isinstance(files, str):
        files = [files]

    CIR = []
    for f in files:
        print(f)
        CIR.append(pd.read_parquet(f))

    return pd.concat(CIR) if concat else CIR