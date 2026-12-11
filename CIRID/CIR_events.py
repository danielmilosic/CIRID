"""
CIR_events.py -- saved CIR events (JSON): save, load, load the spacecraft data around them,
and plot them. No interactive widgets are needed here.

    from CIR_events import load_event, events_to_dataframe, load_event_data, plot_event

    e    = load_event('CIR_Database/STEREO-A_complex_HCS_2022-06-06---2022-06-14.json')
    data = load_event_data(e)                # spacecraft data around the event (CIRID.dataloader)
    fig  = plot_event('CIR_Database/....json')   # loads the data itself unless data=... is given
    fig.show()
    events_to_dataframe(sorted(glob.glob('CIR_Database/*.json')))   # one row per timestamp
"""
import json
import os

import pandas as pd

_BOUND_ORDER = ['fw', 'si', 'bw', 'te']
_BOUND_NAMES = {'fw': 'forward_wave', 'si': 'stream_interface', 'bw': 'back_wave',
                'te': 'trailing_edge'}



def _pretty_json(o, level=0, pad='  '):
    """JSON that is easy to read: nested levels are indented, but small flat objects
    ({"start": ..., "end": ...}) and lists of scalars stay on one line."""
    flat = lambda v: not isinstance(v, (dict, list))
    if isinstance(o, dict):
        if all(flat(v) for v in o.values()):
            return json.dumps(o, ensure_ascii=False)
        items = [f'{pad * (level + 1)}{json.dumps(k, ensure_ascii=False)}: '
                 f'{_pretty_json(v, level + 1, pad)}' for k, v in o.items()]
        return '{\n' + ',\n'.join(items) + '\n' + pad * level + '}'
    if isinstance(o, list):
        if all(flat(v) for v in o):
            return json.dumps(o, ensure_ascii=False)
        items = [pad * (level + 1) + _pretty_json(v, level + 1, pad) for v in o]
        return '[\n' + ',\n'.join(items) + '\n' + pad * level + ']'
    return json.dumps(o, ensure_ascii=False)


def save_event(record, filename, folder='CIR_Database'):
    """Write an event record as readable JSON. Never overwrites: a name that exists gets
    a _2, _3, ... suffix. Returns the path."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    base, ext = os.path.splitext(path)
    n = 2
    while os.path.exists(path):
        path = f'{base}_{n}{ext}'
        n += 1
    with open(path, 'w', encoding='utf-8') as f:
        f.write(_pretty_json(record) + '\n')
    return path


def save_to_CIR_data_base(selector, folder='CIR_Database'):
    """Save the result of a finished CIRSelector (same as selector.save(folder))."""
    return selector.save(folder)


def load_event(path):
    """Read a saved event file back as a dict (timestamps are ISO strings)."""
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def events_to_dataframe(paths):
    """Flatten saved event files into one table: one row per boundary / time range."""
    cols = ['file', 'spacecraft', 'event_type', 'structure', 'label',
            'time', 'range_start', 'range_end']
    rows = []
    for path in ([paths] if isinstance(paths, (str, os.PathLike)) else paths):
        e = load_event(path)
        base = {'file': os.path.basename(path), 'spacecraft': e['spacecraft'],
                'event_type': e['event_type']}

        def add(structure, label, time=None, start=None, end=None):
            rows.append({**base, 'structure': structure, 'label': label, 'time': time,
                         'range_start': start, 'range_end': end})

        add('event', 'interval', start=e['interval']['start'], end=e['interval']['end'])
        for c in e['CIRs']:
            if 'time_range' in c:
                add(c['name'], 'time_range', start=c['time_range']['start'], end=c['time_range']['end'])
            for label, b in c['boundaries'].items():
                add(c['name'], label, b['time'], b['uncertainty_start'], b['uncertainty_end'])
        for name, rs in e.get('structures', {}).items():
            for i, r in enumerate(rs, 1):
                add(f'{name} {i}', 'time_range', start=r['start'], end=r['end'])
    df = pd.DataFrame(rows, columns=cols)
    for c in ('time', 'range_start', 'range_end'):   # per element: ISO strings may or may not
        df[c] = pd.to_datetime([pd.Timestamp(v) if isinstance(v, str) else pd.NaT   # have fractions
                                for v in df[c]])
    return df




def _as_event(event):
    """A path to a saved file, an event dict, or a finished CIRSelector -> event dict."""
    if isinstance(event, (str, os.PathLike)):
        return load_event(event)
    if not isinstance(event, dict) and hasattr(event, 'event'):
        if event.event is None:
            raise RuntimeError('The selector has no result yet: finish all steps first.')
        return event.event
    return event


def event_span(event, padding='0D'):
    """(first, last) timestamp of the event, optionally padded on both sides.
    The 'interval' you dragged at the start is not part of it."""
    e = _as_event(event)
    stamps = []
    for c in e['CIRs']:
        if 'time_range' in c:
            stamps += [c['time_range']['start'], c['time_range']['end']]
        for b in c['boundaries'].values():
            stamps += [b['time'], b['uncertainty_start'], b['uncertainty_end']]
    for rs in e.get('structures', {}).values():
        for r in rs:
            stamps += [r['start'], r['end']]
    stamps = [pd.Timestamp(t) for t in stamps]
    pad = pd.Timedelta(padding)
    return min(stamps) - pad, max(stamps) + pad


def load_event_data(event, padding='1D', spacecraft=None, loader=None,
                    timerange_fmt='%Y-%m', duplicates='first'):
    """Load the spacecraft data around a saved event.

    event      path to the JSON file, the event dict, or a finished CIRSelector
    padding    extra time before / after the event (default 1 day)
    spacecraft name passed to the loader (default: the name stored in the file)
    loader     callable loader(spacecraft, timerange=(start, end)); default is
               CIRID.dataloader.load
    timerange_fmt  how the start / end are written for the loader (default 'YYYY-MM')

    Returns a DataFrame with a unique, sorted time index, cut to the padded event window.
    """
    e = _as_event(event)
    t0, t1 = event_span(e, padding)
    name = spacecraft or e['spacecraft']
    if loader is None:
        from CIRID import dataloader
        loader = dataloader.load

    def attempt(end):
        return loader(name, timerange=(t0.strftime(timerange_fmt), end.strftime(timerange_fmt)))

    try:
        data = attempt(t1)
    except Exception:
        data = None
    if data is None or len(data) == 0 or data.index.max() < t1 - pd.Timedelta('1h'):
        # the end of the time range may be exclusive for the loader (or the start and end
        # month are the same): ask for one month more
        more = attempt(t1 + pd.DateOffset(months=1))
        if data is None or len(more) > len(data):
            data = more
    data = data.sort_index()
    if data.index.duplicated().any():
        data = (data.groupby(level=0).mean(numeric_only=True) if duplicates == 'mean'
                else data[~data.index.duplicated(keep=duplicates)])
    data = data.loc[t0:t1]
    if len(data) == 0:
        raise ValueError(f'No {name} data found between {t0} and {t1}.')
    if data.index.max() < t1 - pd.Timedelta('1h') or data.index.min() > t0 + pd.Timedelta('1h'):
        print(f'load_event_data: the data only covers {data.index.min()} -> {data.index.max()}, '
              f'the requested window was {t0} -> {t1}.')
    return data


def plot_event(event, data=None, padding='1D', spacecraft=None, loader=None,
               show_uncertainty=True, show=False, html_path=None):
    """Plot a saved event: the spacecraft data (loaded for you unless `data` is given) with
    the CIR regions, boundaries, uncertainty ranges and the other structures.

    Returns a plotly Figure (it is displayed when it is the last line of a notebook cell)."""
    try:
        from .CIR_plotting import plot_identified
    except ImportError:
        from CIR_plotting import plot_identified

    e = _as_event(event)
    if data is None:
        data = load_event_data(e, padding=padding, spacecraft=spacecraft, loader=loader)

    T = pd.Timestamp
    bounds = [{b: T(c['boundaries'][_BOUND_NAMES[b]]['time']) for b in _BOUND_ORDER}
              for c in e['CIRs']]
    uncertainties = [{b: (T(c['boundaries'][_BOUND_NAMES[b]]['uncertainty_start']),
                          T(c['boundaries'][_BOUND_NAMES[b]]['uncertainty_end']))
                      for b in _BOUND_ORDER} for c in e['CIRs']]
    structures = {n: [(T(r['start']), T(r['end'])) for r in rs]
                  for n, rs in e.get('structures', {}).items()}
    cir_ranges = [(T(c['time_range']['start']), T(c['time_range']['end']))
                  for c in e['CIRs'] if 'time_range' in c]
    if cir_ranges:
        structures['CIR'] = cir_ranges

    others = ' + '.join((f'{v} ' if v > 1 else '') + n for n, v in e['other_structures'].items())
    title = f"{e['spacecraft']} \u00b7 {e['event_type']} event" + (f' ({others})' if others else '')
    t0, t1 = event_span(e, padding)
    return plot_identified(data.loc[t0:t1], bounds, structures,
                           uncertainties if show_uncertainty else None,
                           title=title, show=show, html_path=html_path)


# Old parquet database (kept so existing files can still be loaded)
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
