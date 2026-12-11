"""
CIR_detector_plotly.py -- interactive CIR identification in a Jupyter notebook (plotly).

Needs: pip install plotly ipywidgets anywidget pandas
Files that belong together:  CIR_plotting.py (figures), CIR_events.py (save / load / plot saved
events), CIR_detector_plotly.py (this file: the interactive tool).

    from CIR_detector_plotly import CIRSelector
    sel = CIRSelector(spacecraft_df)
    sel.show()
    # ... click / drag in the figure; at the end you are asked whether to save ...

    sel.CIR / sel.CIRs       the CIR DataFrame(s)
    sel.structures           {'HCS': [(t0, t1), ...], 'CME': [...], 'PR': [...]}
    sel.cir_ranges           time range given for each CIR (only if other structures exist)
    sel.save()               write the labelled timestamps to CIR_Database/*.json
"""
import functools
import html
import os
import re
import traceback
from collections import namedtuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display

try:                                  # inside the CIRID package
    from .CIR_plotting import (N_PANELS, BOUNDS, BOUND_COLOR, STRUCT_ORDER, STRUCT_LABEL,
                               STRUCT_COLOR, build_figure, plot_identified, plot_identified_CIR,
                               _vline, _vrect, _vbox, _to_ts, struct_shapes, whisker_shapes,
                               bound_label, B_STRUCTS)
    from .CIR_events import (save_event, save_to_CIR_data_base, load_event, load_event_data,
                             plot_event, events_to_dataframe, load_CIR, _BOUND_ORDER, _BOUND_NAMES)
except ImportError:                   # the three files in one folder
    from CIR_plotting import (N_PANELS, BOUNDS, BOUND_COLOR, STRUCT_ORDER, STRUCT_LABEL,
                              STRUCT_COLOR, build_figure, plot_identified, plot_identified_CIR,
                              _vline, _vrect, _vbox, _to_ts, struct_shapes, whisker_shapes,
                              bound_label, B_STRUCTS)
    from CIR_events import (save_event, save_to_CIR_data_base, load_event, load_event_data,
                            plot_event, events_to_dataframe, load_CIR, _BOUND_ORDER, _BOUND_NAMES)

from CIRID.utils import spacecraft_ID


# --------------------------------------------------------------------------
# 1. Automatic suggestions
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
# 2. Steps
# --------------------------------------------------------------------------
MAX_PER_STRUCT = 9

Step = namedtuple('Step', 'key kind text bound unc cir struct', defaults=(None, False, 1, None))


def _prefix(cir):
    """Key prefix of CIR number `cir` ('' for the main CIR, 'c2_', 'c3_', ... for the others)."""
    return '' if cir == 1 else f'c{cir}_'


def _struct_ranges(picks):
    """{'CIR': [...], 'HCS': [(t0, t1), ...], 'CME': [...], 'PR': [...]} from the accepted picks.
    ('CIR_0' is the range of the first CIR, 'CIR_1', 'CIR_2', ... those of the others.)"""
    out = {}
    for name in STRUCT_ORDER:
        rs = [picks[f'{name}_{i}'] for i in range(0, MAX_PER_STRUCT + 1) if f'{name}_{i}' in picks]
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
      2. structures    "Is there another structure?"  Press CIR+ / HCS+ / CME+ / PR+ once per
                       structure (the number shows the count; none is fine) and press Accept
      3. if there is any other structure: drag the time range of the first CIR, then of
         CIR 2, CIR 3, ..., then HCS 1, HCS 2, ..., CME 1, ..., PR 1, ... one by one
      4. SI, FW, BW, TE of the first CIR (point + uncertainty range each)
      5. the same SI/FW/BW/TE steps for each additional CIR; the suggestions of every CIR
         are computed inside the time range you gave for it
      6. "Save this result?"  ->  writes the labelled timestamps to a JSON file

    Point steps:  click (nearest sample is taken), then press 'Accept'. 'Accept' without
                  clicking takes the dashed automatic suggestion.
    Range steps:  drag a horizontal box in any panel, then press 'Accept'.
    Uncertainty ranges: the dashed suggestion is the previous and next data point around
                  the boundary; 'Accept' without dragging takes it.
    Nothing is committed until 'Accept' is pressed.

    Results: .CIR (first CIR), .CIRs (list of all CIRs), .CIR2 (second CIR or None),
             .structures ({'HCS': [(t0, t1), ...], 'CME': [...], 'PR': [...]}), .cir_ranges,
             .event (the record that gets saved), .event_filename
    """

    INITIAL_STEPS = [
        Step('interval', 'range', 'Drag a box to select the time interval of interest'),
        Step('structures', 'question', 'Is there <b>another structure</b>?'),
    ]

    def __init__(self, spacecraft_df, duplicates='first', save_dir='CIR_Database'):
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
        self.save_dir = save_dir
        self.CIR = self.CIR2 = None
        self.CIRs = []
        self.structures, self.cir_ranges = {}, []
        self.event = self.event_filename = None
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
            add = widgets.Button(description=f'{n}+', tooltip=f'Add one {STRUCT_LABEL[n]}',
                                 layout=widgets.Layout(width='70px'))
            add.style.button_color = STRUCT_COLOR[n]
            add.style.text_color = 'white'
            sub = widgets.Button(description='\u2212', tooltip=f'Remove one {n}',
                                 layout=widgets.Layout(width='32px'))
            lab = widgets.HTML('<b>0</b>', layout=widgets.Layout(width='26px'))
            add.on_click(lambda _, n=n: self._bump(n, +1))
            sub.on_click(lambda _, n=n: self._bump(n, -1))
            self.count_labels[n] = lab
            g = widgets.HBox([add, lab, sub], layout=widgets.Layout(align_items='center'))
            g.layout.display = 'none'
            self.groups[n] = g
        self.btn_save = widgets.Button(description='Save result', icon='save', button_style='primary')
        self.btn_nosave = widgets.Button(description="Don't save")
        self.btn_save.layout.display = self.btn_nosave.layout.display = 'none'
        self.btn_save.on_click(lambda _: self._save_clicked())
        self.btn_nosave.on_click(lambda _: self._nosave_clicked())
        self.btn_undo = widgets.Button(description='Undo', icon='undo')
        self.btn_restart = widgets.Button(description='Restart', icon='refresh')
        self.btn_accept.on_click(lambda _: self._accept())
        self.btn_undo.on_click(lambda _: self._undo())
        self.btn_restart.on_click(lambda _: self._restart())
        self.box = widgets.VBox()

    def show(self):
        display(self.box)

    def _render(self):
        row1 = widgets.HBox([self.btn_accept, *self.groups.values(), self.btn_save, self.btn_nosave])
        row2 = widgets.HBox([self.btn_undo, self.btn_restart])
        self.box.children = (self.label, row1, row2, self.fig)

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
        self.structures, self.cir_ranges = {}, []
        self.event = self.event_filename = None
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
        self.structures, self.cir_ranges = {}, []
        self.event = self.event_filename = None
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
    def _neighbour_range(self, t):
        """The data point before and the data point after `t`."""
        idx = self.df.index
        i = idx.get_indexer([pd.Timestamp(t)], method='nearest')[0]
        return idx[max(i - 1, 0)], idx[min(i + 1, len(idx) - 1)]

    def _cir_df(self, cir):
        """Data used for suggestions: the time range you gave for that CIR (if any),
        otherwise the whole interval."""
        rng = self.picks.get(f'CIR_{cir - 1}')
        if rng:
            t0, t1 = rng
            sub = self.df.loc[t0:t1]
            if len(sub) >= 10:
                return sub
        return self.df

    def _suggestions(self, cir):
        pre = _prefix(cir)
        key = (cir, tuple(self.picks.get(pre + b) for b, *_ in BOUNDS),
               self.picks.get(f'CIR_{cir - 1}'),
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
    @staticmethod
    def _range_shapes(st, rng, outline=False):
        """Shapes for a not-yet-accepted range. HCS / CME / PR: in the B panels with their
        colour; everything else (interval, CIR range, uncertainty): neutral grey."""
        if st.struct in B_STRUCTS:
            return struct_shapes(st.struct, rng, 0.35, outline)
        return [_vrect(*rng, 'gray', 0.25, outline=outline)]

    def _draw(self, light=False):
        st = self._cur()
        kind = st.kind if st else None
        self.btn_save.layout.display = self.btn_nosave.layout.display = 'none'
        for g in self.groups.values():
            g.layout.display = '' if kind == 'question' else 'none'
        shapes, annotations, on_top = [], [], []

        # accepted boundaries, their uncertainty whiskers (N panel) and labels, all CIRs
        for cir in range(1, MAX_PER_STRUCT + 2):
            pre = _prefix(cir)
            for b, _, color, _ in BOUNDS:
                if pre + b in self.picks:
                    shapes.append(_vline(self.picks[pre + b], color))
                    annotations.append(bound_label(self.picks[pre + b], b.upper() + (str(cir) if cir > 1 else '')))
                    if pre + b + '_unc' in self.picks:
                        shapes += whisker_shapes(self.df, self.picks[pre + b], self.picks[pre + b + '_unc'])
        # accepted structure ranges: CIR ranges only outlined, HCS / CME / PR in the B panels,
        # on top of everything else
        for name, ranges in _struct_ranges(self.picks).items():
            for rng in ranges:
                if name == 'CIR':
                    shapes.append(_vbox(*rng))
                else:
                    on_top += struct_shapes(name, rng)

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
        elif kind == 'range':
            if self.pending is not None:
                on_top += self._range_shapes(st, self.pending)
            elif st.unc:                       # suggestion: previous and next data point
                self._current_suggestion = self._neighbour_range(
                    self.picks[_prefix(st.cir) + st.bound])
                on_top += self._range_shapes(st, self._current_suggestion, outline=True)
        shapes += on_top

        with self.fig.batch_update():
            self.fig.layout.shapes = tuple(shapes)
            self.fig.layout.annotations = tuple(annotations)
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
            self.label.value = (head + ' Press <b>CIR+</b>, <b>HCS+</b>, <b>CME+</b> or <b>PR+</b> once for '
                                'each such structure (the number is the count, \u2212 removes '
                                'one; 0 = none), then press <b>Accept</b>.')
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
            elif self._current_suggestion is not None:
                text += (' Drag a box to choose, or press <b>Accept</b> to use the dashed '
                         'suggestion (previous and next data point).')
            else:
                text += ' Drag a box, then press <b>Accept</b>.'
            self.label.value = text
            self.btn_accept.disabled = self.pending is None and self._current_suggestion is None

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
            n_cirs = 1 + counts['CIR']
            new = []
            if sum(counts.values()) > 0:         # first the time range of the first CIR ...
                who = 'CIR 1' if n_cirs > 1 else 'CIR'
                new.append(Step('CIR_0', 'range', f'Drag the time range of the <b>{who}</b>',
                                struct='CIR'))
            for n in STRUCT_ORDER:               # ... then all other structures
                for i in range(1, counts[n] + 1):
                    if n == 'CIR':
                        what = f'CIR {i + 1}'
                    else:
                        what = STRUCT_LABEL[n] + (f' ({i}/{counts[n]})' if counts[n] > 1 else '')
                    new.append(Step(f'{n}_{i}', 'range',
                                    f'Drag the time range of the <b>{what}</b>', struct=n))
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
            rng = self.pending if self.pending is not None else self._current_suggestion
            if rng is None:
                return
            t0, t1 = rng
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
        for name in B_STRUCTS:               # k inside the k-th range you gave, 0 elsewhere
            CIR[name] = 0
            for k, (t0, t1) in enumerate(ranges.get(name, []), start=1):
                CIR.loc[t0:t1, name] = k
        return CIR

    def _finalize(self):
        p = self.picks
        counts = p.get('structures', {n: 0 for n in STRUCT_ORDER})
        n_cirs = 1 + counts['CIR']
        prefixes = [_prefix(k) for k in range(1, n_cirs + 1)]

        ranges = _struct_ranges(p)
        self.cir_ranges = [p.get(f'CIR_{k}') for k in range(n_cirs)]
        self.structures = {n: r for n, r in ranges.items() if n != 'CIR'}     # HCS / CME
        self.CIRs = [self._build_cir(pre) for pre in prefixes]
        self.CIR = self.CIRs[0]
        self.CIR2 = self.CIRs[1] if n_cirs > 1 else None
        self.event, self.event_filename = self._event_record()

        for g in self.groups.values():
            g.layout.display = 'none'
        self.btn_accept.disabled = True
        self.btn_save.layout.display = self.btn_nosave.layout.display = ''
        kind = self.event['event_type']
        others = self._tag(counts) if kind == 'complex' else ''
        self.label.value = (f'<b>Done.</b> {n_cirs} CIR(s), {kind} event'
                            + (f' (other structures: {others})' if others else '') + '. '
                            f'<b>Save this result?</b> It would be written to '
                            f'<code>{html.escape(os.path.join(self.save_dir, self.event_filename))}</code>')
        bounds = [{b: p[pre + b] for b, *_ in BOUNDS} for pre in prefixes]
        shown = {**self.structures, 'CIR': [r for r in self.cir_ranges if r]}
        unc = [{b: p[pre + b + '_unc'] for b, *_ in BOUNDS} for pre in prefixes]
        self.fig = plot_identified(self.df, bounds, shown, unc, widget=True)
        self._render()

    # ---------- saving ----------
    @staticmethod
    def _tag(counts):
        return '+'.join((str(counts[n]) if counts[n] > 1 else '') + n
                        for n in STRUCT_ORDER if counts[n])

    def _event_record(self):
        """The labelled timestamps (no data) and the file name they are saved under."""
        p = self.picks
        counts = p.get('structures', {n: 0 for n in STRUCT_ORDER})
        n_cirs = 1 + counts['CIR']
        stamps = []                                   # every timestamp of the event itself

        def ts(t, track=True):
            t = pd.Timestamp(t)
            if track:
                stamps.append(t)
            return t.isoformat()

        def rng(r, track=True):
            return {'start': ts(r[0], track), 'end': ts(r[1], track)}

        cirs = []
        for k in range(1, n_cirs + 1):
            pre = _prefix(k)
            c = {'name': f'CIR {k}'}
            if p.get(f'CIR_{k - 1}'):
                c['time_range'] = rng(p[f'CIR_{k - 1}'])
            c['boundaries'] = {}
            for b in _BOUND_ORDER:
                u0, u1 = p[pre + b + '_unc']
                c['boundaries'][_BOUND_NAMES[b]] = {'time': ts(p[pre + b]),
                                                    'uncertainty_start': ts(u0),
                                                    'uncertainty_end': ts(u1)}
            cirs.append(c)
        others = {n: [rng(r) for r in rs] for n, rs in _struct_ranges(p).items() if n != 'CIR'}

        sid = None
        if 'Spacecraft_ID' in self.df:
            try:
                sid = int(self.df['Spacecraft_ID'].iloc[0])
            except (TypeError, ValueError):
                pass
        try:
            name = str(spacecraft_ID(self.df))
        except Exception:
            name = f'SC{sid}' if sid is not None else 'unknown'

        kind = 'complex' if sum(counts.values()) else 'isolated'
        record = {'spacecraft': name, 'spacecraft_id': sid, 'event_type': kind,
                  'other_structures': {n: counts[n] for n in STRUCT_ORDER if counts[n]},
                  'interval': rng(p['interval'], track=False),
                  'CIRs': cirs}
        if others:
            record['structures'] = others

        tag = self._tag(counts)
        clean = lambda x: re.sub(r'[^\w.+\-]+', '-', x).strip('-')
        span = f"{min(stamps):%Y-%m-%d}---{max(stamps):%Y-%m-%d}"
        filename = '_'.join(x for x in (span, clean(name), kind, clean(tag)) if x) + '.json'   # date first
        return record, filename

    def save(self, folder=None):
        """Write the result to `folder` (default: save_dir) and return the path."""
        if self.event is None:
            raise RuntimeError('Nothing to save yet: finish all steps first.')
        return save_event(self.event, self.event_filename, folder or self.save_dir)

    @_safe
    def _save_clicked(self):
        path = self.save()
        self.btn_save.layout.display = self.btn_nosave.layout.display = 'none'
        self.label.value = f'<b>Saved</b> to <code>{html.escape(path)}</code>.'

    @_safe
    def _nosave_clicked(self):
        self.btn_save.layout.display = self.btn_nosave.layout.display = 'none'
        self.label.value = ('<b>Not saved.</b> You can still call <code>selector.save()</code> '
                            'later.')


