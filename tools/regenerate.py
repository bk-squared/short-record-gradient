"""Rebuild derived data and synthesis designs; render Python figures and check tables.

For source sanitation checks, supply --source-dir containing the unedited inputs
at their public relative names. These inputs are never needed to render figures.
Use --n11-source-dir for the four original coupling analysis outputs.
"""
import argparse
import csv
import io
import json
import math
import os
import subprocess
import shutil
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'


def csv_bytes(rows, fields, newline='\r\n'):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator=newline)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def project_csv(content, fields, rename=None, keep=None):
    rename = rename or {}
    output = []
    for row in csv.DictReader(io.StringIO(content.decode())):
        if keep and not keep(row):
            continue
        output.append({key: row[rename.get(key, key)] for key in fields})
    return csv_bytes(output, fields)


def drop_csv_columns(content, drop):
    lines = content.decode().splitlines(keepends=True)
    header = next(csv.reader([lines[0]]))
    indices = [i for i, name in enumerate(header) if name not in drop]
    result = []
    for line in lines:
        ending = '\r\n' if line.endswith('\r\n') else '\n' if line.endswith('\n') else ''
        raw = line[:-len(ending)] if ending else line
        fields = re.findall(r'(?:^|,)("(?:[^"]|"")*"|[^,]*)', raw)
        if len(fields) != len(header):
            raise ValueError('multiline CSV field requires an explicit transformation')
        result.append(','.join(fields[i] for i in indices) + ending)
    return ''.join(result).encode()


def drop_json_fields(content, names=(), paths=()):
    """Delete object-member spans; retain original bytes of every kept token."""
    source = content.decode()
    paths = {tuple(path) for path in paths}
    decoder = json.JSONDecoder()
    edits = []
    def whitespace(i):
        while i < len(source) and source[i].isspace():
            i += 1
        return i
    def value(i, path=()):
        i = whitespace(i)
        if source[i] == '{':
            opening = i
            i = whitespace(i + 1)
            entries = []
            while source[i] != '}':
                start = i
                name, end = decoder.raw_decode(source, i)
                colon = whitespace(end)
                end = value(colon + 1, path + (name,))
                entries.append((start, end, name in names or path + (name,) in paths))
                i = whitespace(end)
                if source[i] == ',':
                    i = whitespace(i + 1)
            closing = i
            cursor = 0
            while cursor < len(entries):
                if not entries[cursor][2]:
                    cursor += 1
                    continue
                first = cursor
                while cursor < len(entries) and entries[cursor][2]:
                    cursor += 1
                if cursor < len(entries):
                    edits.append((entries[first][0], entries[cursor][0]))
                elif first:
                    edits.append((entries[first - 1][1], entries[-1][1]))
                else:
                    edits.append((opening + 1, closing))
            return closing + 1
        if source[i] == '[':
            i = whitespace(i + 1)
            index = 0
            while source[i] != ']':
                i = whitespace(value(i, path + (index,)))
                index += 1
                if source[i] == ',':
                    i = whitespace(i + 1)
            return i + 1
        return decoder.raw_decode(source, i)[1]
    value(0)
    merged = []
    for a, b in sorted(edits):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    for a, b in reversed(merged):
        source = source[:a] + source[b:]
    json.loads(source)
    return source.encode()


PUBLIC_COMMITS = {
    'fdcbad700baeea99edefbf48a7af62006ca5c38e',
    '7ae97163611ea50390c6941cf79aea53903d9fda',
    '4c7bbf2fb07ca139ed470b1353164e48cfa6386d',
    '2000574e8785667a4ad107ad32a304a5034d872a',
}


def metadata_only(name, item):
    key = name.lower()
    if any(word in key for word in ('verdict', 'interpretation', 'conclusion')):
        return True
    if key.startswith('declaration') and isinstance(item, str):
        return True
    if 'sha256' in key or key.endswith(('_hash', '_sha')) or key == 'hash':
        return True
    if 'commit' in key:
        return isinstance(item, str) and item not in PUBLIC_COMMITS
    if key in ('inputs', 'sources') and isinstance(item, list) and all(isinstance(x, str) for x in item):
        return True
    if not isinstance(item, str):
        return False
    try:
        float(item)
        return False
    except ValueError:
        pass
    if key in ('source', 'producer', 'producer_revision', 'metadata_source', 'job', 'job_name', 'host', 'hostname', 'user', 'username'):
        return True
    if key.endswith(('_path', '_source', '_version')) or key in ('path', 'log', 'file', 'filename'):
        return True
    return Path(item).is_absolute()


def sanitize_json(content):
    paths = []
    def visit(item, path=()):
        if isinstance(item, dict):
            for name, child in item.items():
                current = path + (name,)
                if metadata_only(name, child):
                    paths.append(current)
                else:
                    visit(child, current)
        elif isinstance(item, list):
            for index, child in enumerate(item):
                visit(child, path + (index,))
    visit(json.loads(content))
    return drop_json_fields(content, paths=paths), paths


def sanitize_csv(content):
    lines = content.decode().splitlines(keepends=True)
    records = list(csv.DictReader(io.StringIO(content.decode())))
    header = next(csv.reader([lines[0]]))
    drop = {name for name in header if name in ('native_runs', 'P_a_verdict') or
            records and all(metadata_only(name, row[name]) for row in records)}
    kept = [name for name in header if name not in drop]
    edits = ['column:' + name for name in header if name in drop]
    output = []
    for number, line in enumerate(lines):
        ending = '\r\n' if line.endswith('\r\n') else '\n' if line.endswith('\n') else ''
        raw = line[:-len(ending)] if ending else line
        fields = re.findall(r'(?:^|,)("(?:[^"]|"")*"|[^,]*)', raw)
        if len(fields) != len(header):
            raise ValueError('multiline CSV needs an explicit transformation')
        values = next(csv.reader([raw]))
        new_fields = []
        for index, name in enumerate(header):
            if name not in kept:
                continue
            field = fields[index]
            if number and values[index].lstrip().startswith(('{', '[')):
                try:
                    cleaned, paths = sanitize_json(values[index].encode())
                except (ValueError, json.JSONDecodeError):
                    paths = []
                if paths:
                    text = cleaned.decode()
                    stream = io.StringIO(newline='')
                    csv.writer(stream, lineterminator='').writerow([text])
                    field = stream.getvalue()
                    edits.extend(f'row:{number + 1}:{name}:' + '/'.join(map(str, path)) for path in paths)
            new_fields.append(field)
        output.append(','.join(new_fields) + ending)
    return ''.join(output).encode(), edits



def describe_rules(content, suffix):
    """Use physical rule names while preserving all numeric tokens."""
    def canonical(name, text):
        if name in ('pair_selection', 'pair_rule') and 'pair-plus-floor' in text:
            return 'pair-plus-floor rule'
        if name == 'port_form' and 'two-sample mean' in text:
            return 'two-sample mean port voltage including zero initial sample'
        return text
    def json_fields(text):
        pattern = re.compile(r'"(pair_selection|pair_rule|port_form)"\s*:\s*("(?:[^"\\]|\\.)*")')
        def replace(match):
            old = json.loads(match.group(2))
            new = canonical(match.group(1), old)
            if new == old:
                return match.group()
            return match.group()[:match.start(2)-match.start()] + json.dumps(new)
        return pattern.sub(replace, text)
    if suffix == '.json':
        return json_fields(content.decode()).encode()
    lines = content.decode().splitlines(keepends=True)
    header = next(csv.reader([lines[0]]))
    output = [lines[0]]
    for line in lines[1:]:
        ending = '\r\n' if line.endswith('\r\n') else '\n' if line.endswith('\n') else ''
        raw = line[:-len(ending)] if ending else line
        fields = re.findall(r'(?:^|,)("(?:[^"]|"")*"|[^,]*)', raw)
        values = next(csv.reader([raw]))
        for index, (name, text) in enumerate(zip(header, values)):
            new = json_fields(text) if text.lstrip().startswith(('{', '[')) else canonical(name, text)
            if new != text:
                stream = io.StringIO(newline='')
                csv.writer(stream, lineterminator='').writerow([new])
                fields[index] = stream.getvalue()
        output.append(','.join(fields) + ending)
    return ''.join(output).encode()

def transform(content, spec):
    for old, new in spec.get('replace_strings', {}).items():
        content = content.replace(json.dumps(old)[1:-1].encode(), json.dumps(new)[1:-1].encode())
    if 'relocate_directories' in spec:
        def relocate(match):
            value = json.loads(match.group())
            if not isinstance(value, str) or not value.startswith('/'):
                return match.group()
            parts = Path(value).parts
            for name, destination in spec['relocate_directories'].items():
                if name in parts:
                    relative = Path(destination).joinpath(*parts[parts.index(name)+1:])
                    return json.dumps(relative.as_posix()).encode()
            return match.group()
        content = re.sub(rb'"(?:[^"\\]|\\.)*"', relocate, content)
    if 'drop_columns' in spec:
        content = drop_csv_columns(content, spec['drop_columns'])
    if 'keep_boards' in spec:
        lines = content.splitlines(keepends=True)
        index = next(csv.reader([lines[0].decode()])).index('board')
        content = lines[0] + b''.join(line for line in lines[1:]
                                     if next(csv.reader([line.decode()]))[index] in spec['keep_boards'])
    if 'rename_columns' in spec:
        header, separator, remainder = content.partition(b'\n')
        ending = b'\r' if header.endswith(b'\r') else b''
        fields = next(csv.reader([header.decode().rstrip('\r')]))
        stream = io.StringIO(newline='')
        csv.writer(stream, lineterminator='').writerow([spec['rename_columns'].get(k, k) for k in fields])
        content = stream.getvalue().encode() + ending + separator + remainder
    if 'drop_column_indices' in spec:
        columns = next(csv.reader(io.StringIO(content.decode())))
        content = drop_csv_columns(content, [columns[i] for i in spec['drop_column_indices']])
    if 'drop_paths' in spec:
        content = drop_json_fields(content, paths=spec['drop_paths'])
    if 'drop_fields' in spec:
        content = drop_json_fields(content, set(spec['drop_fields']))
    if 'csv_json_drop_fields' in spec:
        lines = content.decode().splitlines(keepends=True)
        header = next(csv.reader([lines[0]]))
        output = [lines[0]]
        for line in lines[1:]:
            ending = '\r\n' if line.endswith('\r\n') else '\n' if line.endswith('\n') else ''
            fields = re.findall(r'(?:^|,)("(?:[^"]|"")*"|[^,]*)', line[:-len(ending)] if ending else line)
            values = next(csv.reader([line]))
            for column, names in spec['csv_json_drop_fields'].items():
                index = header.index(column)
                cleaned = drop_json_fields(values[index].encode(), names=set(names)).decode()
                stream = io.StringIO(newline='')
                csv.writer(stream, lineterminator='').writerow([cleaned])
                fields[index] = stream.getvalue()
            output.append(','.join(fields) + ending)
        content = ''.join(output).encode()
    if spec.get('sanitize_metadata'):
        content = (sanitize_json(content) if spec['path'].endswith('.json') else sanitize_csv(content))[0]
    if spec.get('describe_rules'):
        content = describe_rules(content, Path(spec['path']).suffix)
    return content


def source_bytes(args, name):
    path = args.source_dir/name
    if path.is_file():
        return path.read_bytes()
    if args.source_map is None:
        raise FileNotFoundError(name)
    with args.source_map.open(newline='') as stream:
        mapping = {row['public_path']: row['source'] for row in csv.DictReader(stream)}
    origin = mapping[name]
    match = re.fullmatch(r'([^@]+)@([^:]+):(.+)', origin)
    if match:
        alias, commit, location = match.groups()
        repositories = dict(item.split('=', 1) for item in args.repository)
        environment = dict(os.environ, GIT_NO_LAZY_FETCH='1', GIT_TERMINAL_PROMPT='0')
        return subprocess.check_output(['git', '-C', repositories[alias], 'show', commit + ':' + location],
                                       env=environment, stderr=subprocess.PIPE)
    # An explicitly supplied private inventory may also name a local raw input.
    if Path(origin).is_file():
        return Path(origin).read_bytes()
    raise FileNotFoundError(name)

def wall_mask():
    import numpy as np
    coordinate = (np.arange(48) + .5) * .5 - 12
    disk = coordinate[:, None] ** 2 + coordinate[None, :] ** 2 <= 12 ** 2
    stream = io.BytesIO()
    np.save(stream, disk)
    return stream.getvalue()


def n11_numeric(source_dir):
    readings = json.loads((source_dir / 'readings.json').read_text())
    # These three outputs select the table's judged cells; retain their membership.
    allowed = set()
    for name, field in [('p_b.csv', 'cells'), ('p_c.csv', 'cells')]:
        for row in csv.DictReader((source_dir / name).open()):
            for item in json.loads(row[field]):
                allowed.add(item['cell'] if isinstance(item, dict) else item)
    crossings = list(csv.DictReader((source_dir / 'crossings.csv').open()))
    crossing_ends = []
    for row in crossings:
        for item in json.loads(row['endpoints']):
            crossing_ends.append({'record': row['depth'], 'channels': row['channels'], **item})
    cells = []
    for cell in readings['cells']:
        cells.append({key: cell.get(key) for key in
                      ('record', 'channels', 'steps', 'T_ns', 'frozen_error', 'pencil_error', 'e_lin')}
                     | {'table_judged': cell['cell'] in allowed})
    return json.dumps({'cells': cells, 'crossing_endpoints': crossing_ends}, indent=2,
                      allow_nan=False).encode() + b'\n'


def n11_cells(content):
    source = json.loads(content)
    fields = ['record', 'depth_mm', 'channels', 'steps', 'T_ns', 'route', 'relative_error', 'e_lin', 'table_judged']
    rows = []
    for cell in source['cells']:
        for route, key in [('frozen', 'frozen_error'), ('pencil', 'pencil_error')]:
            if cell[key] is None:
                continue
            rows.append({'record': cell['record'],
                         'depth_mm': cell['record'][1:] if cell['record'].startswith('d') else '',
                         'channels': cell['channels'], 'steps': cell['steps'], 'T_ns': cell['T_ns'],
                         'route': route, 'relative_error': cell[key],
                         'e_lin': '' if cell['e_lin'] is None else cell['e_lin'],
                         'table_judged': cell['table_judged']})
    return csv_bytes(rows, fields)



def energy_extra():
    import math
    import numpy as np
    with (DATA/'energy_stop_cavity_energy.csv').open() as stream:
        energy = list(csv.DictReader(stream))
    with (DATA/'energy_stop_cavity_s11_gradient.csv').open() as stream:
        gradients = list(csv.DictReader(stream))
    t = np.array([float(r['T_over_tau']) for r in energy])
    db = np.array([float(r['energy_db']) for r in energy])
    times = np.array([float(r['T_over_tau']) for r in gradients])
    g = np.array([float(r['gradient_relative_error']) for r in gradients])
    sdb = np.array([float(r['S11_magnitude_error_db']) for r in gradients])
    interpolate = lambda y, x: math.exp(np.interp(x, times, np.log(y)))
    out = []
    for threshold in (-30, -40, -50, -60):
        x = t[np.where((db <= threshold) & (np.arange(len(db)) > 1))[0][0]]
        out.append(dict(threshold_db=threshold, T_over_tau=x,
                        S11_magnitude_error_db=interpolate(sdb,x),
                        gradient_relative_error=interpolate(g,x),
                        estimate=(1+x)*math.exp(-x)))
    return csv_bytes(out, list(out[0]))

def derived(n11_content=None):
    scan_fields = ['solver', 'u', 'delta_over_alpha', 'J_k1.0', 'J_k1.5', 'J_k2.0', 'J_k3.0', 'J_k6.6']
    optimum_fields = ['solver', 'k', 'delta_star_over_alpha', 'delta_star_minus_delta_star_6p6',
                      're_evaluated_prediction', 'band', 'bracketed']
    out = {
        'energy_stop_cavity_extra.csv': energy_extra(),
        'two_pole_circ_scan.csv': project_csv((DATA/'sources/circ_scan.csv').read_bytes(), scan_fields),
        'two_pole_circ_optimum.csv': project_csv((DATA/'sources/circ_optimum.csv').read_bytes(), optimum_fields),
        'coupling/n11_cells.csv': n11_cells(n11_content if n11_content is not None else (DATA/'sources/n11_numeric.json').read_bytes()),
        'two_pole_circ_wall_mask.npy': wall_mask(),
    }
    rows = list(csv.DictReader((DATA/'sources/square_predictions.csv').open()))
    base = next(r for r in rows if r['arm'] == 'B')
    fields = ['arm', 'k', 'measured_shift', 're_evaluated_prediction', 'band']
    mapped = []
    for row in rows:
        if row['arm'] == 'B':
            continue
        mapped.append({'arm': row['arm'], 'k': str(float(row['arm'][1:])),
                       'measured_shift': row['measured_A_minus_B'],
                       're_evaluated_prediction': row['predicted_A_minus_B'],
                       'band': row['declared_band']})
    out['two_pole_square_loop.csv'] = csv_bytes(mapped, fields)
    with tempfile.TemporaryDirectory() as directory:
        destination = Path(directory) / 'synthesis_designs.csv'
        subprocess.run([sys.executable, str(ROOT/'sim/twopole_model/synthesis_designs.py'),
                        '--output', str(destination)], check=True, stdout=subprocess.PIPE, cwd=ROOT)
        out['twopole_model/synthesis_designs.csv'] = destination.read_bytes()
    with tempfile.TemporaryDirectory() as directory:
        destination = Path(directory) / 'errors.csv'
        subprocess.run([sys.executable, str(ROOT/'sim/coupled_resonator_filters/filter_table.py'),
                        '--output', str(destination)], check=True, stdout=subprocess.PIPE, cwd=ROOT)
        out['coupled_resonator_filters/errors.csv'] = destination.read_bytes()
    with tempfile.TemporaryDirectory() as directory:
        inputs = Path(directory) / 'd1'
        shutil.copytree(DATA/'d1_inputs', inputs)
        subprocess.run([sys.executable, str(ROOT/'sim/cavity_rfx/d1_summarize.py'),
                        '--inputs', str(inputs)], check=True, cwd=ROOT)
        out['d1_tm110_gradients.csv'] = (inputs/'gradients_and_witness.csv').read_bytes()
    return out


RECOMPUTED = ('twopole_model/synthesis_designs.csv', 'coupled_resonator_filters/errors.csv', 'd1_tm110_gradients.csv', 'energy_stop_cavity_extra.csv',
              'two_pole_circ_scan.csv', 'two_pole_circ_optimum.csv')
RECOMPUTED_TOLERANCE = 1e-6


def numeric_difference(stored, fresh):
    """Largest relative difference between two CSV tables, or None when a non-numeric cell or the shape differs."""
    tables = [list(csv.reader(io.StringIO(content.decode()))) for content in (stored, fresh)]
    if [len(row) for row in tables[0]] != [len(row) for row in tables[1]]:
        return None
    largest = 0.0
    for old, new in zip(*(sum(table, []) for table in tables)):
        if old == new:
            continue
        try:
            x, y = float(old), float(new)
        except ValueError:
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        largest = max(largest, abs(x - y) / max(abs(x), abs(y), 1e-6))
    return largest


FIGURES = (
    'fig_concept', 'fig_circ_cavity', 'fig_floor', 'fig_end_criteria',
    'fig_stops', 'fig_extrapolation', 'fig_optimum_pair', 'fig_synthesis',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--source-dir', type=Path)
    parser.add_argument('--source-map', type=Path)
    parser.add_argument('--repository', action='append', default=[], metavar='ALIAS=PATH')
    parser.add_argument('--n11-source-dir', type=Path)
    args = parser.parse_args()
    outputs = {}
    if args.n11_source_dir:
        outputs['sources/n11_numeric.json'] = n11_numeric(args.n11_source_dir)
    outputs.update(derived(outputs.get('sources/n11_numeric.json')))
    failures = 0
    for name, content in outputs.items():
        destination = DATA/name
        if args.check:
            same = destination.exists() and destination.read_bytes() == content
            note = ''
            if not same and destination.exists() and name in RECOMPUTED:
                difference = numeric_difference(destination.read_bytes(), content)
                same = difference is not None and difference <= RECOMPUTED_TOLERANCE
                note = f' (recomputed on this platform; largest relative difference {difference:.1e})' if same else ''
            print(('OK ' if same else 'MISMATCH ') + 'data/' + name + note)
            failures += not same
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            print('WROTE data/' + name)
    spec_paths = [ROOT/'tools/transformations.json', ROOT/'tools/study_projections.json']
    if any(path.exists() for path in spec_paths):
        for spec in [spec for path in spec_paths if path.exists() for spec in json.loads(path.read_text())]:
            name = spec['path']
            if args.source_dir is None:
                print('NOT CHECKED ' + name + ': original source requires --source-dir')
                continue
            try:
                content = transform(source_bytes(args, name), spec)
            except (FileNotFoundError, KeyError, subprocess.CalledProcessError) as error:
                print('NOT FOUND ' + name + ': ' + type(error).__name__)
                failures += 1
                continue
            same = (ROOT/name).read_bytes() == content
            print(('OK ' if same else 'MISMATCH ') + name)
            failures += not same
    scripts = [ROOT/'figures'/f'{name}.py' for name in FIGURES]
    scripts += sorted((ROOT / "figures/supplementary").glob("*.py"))
    scripts += sorted(path for path in (ROOT/'tables').glob('*.py') if not path.name.startswith('_'))
    for script in scripts:
        result = subprocess.run([sys.executable, str(script)], cwd=ROOT)
        failures += result.returncode != 0
        print(('OK ' if result.returncode == 0 else 'FAILED ') + str(script.relative_to(ROOT)), flush=True)
    return bool(failures)

if __name__ == '__main__':
    sys.exit(main())
