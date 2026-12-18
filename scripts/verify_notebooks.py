"""Run the companion's default reader paths, without writing executed notebooks."""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ('en', 'tr', 'de', 'ru', 'el', 'es', 'pt-br', 'fr')
CHAPTERS = range(5, 19)


def notebooks(language, chapter):
    for locale in LANGUAGES:
        if language and language != locale:
            continue
        directory = Path('notebooks') / ('' if locale == 'en' else locale)
        for number in CHAPTERS:
            if chapter is None or number == chapter:
                yield directory / f'ch{number:02}.ipynb'


def kernel_environment(home, cache):
    # No provider variables, runtime startup files, local credentials or project imports.
    env = {k: os.environ[k] for k in ('PATH', 'SYSTEMROOT', 'LANG', 'LC_ALL',
           'OMP_NUM_THREADS', 'MKL_NUM_THREADS') if k in os.environ}
    env.update(HOME=home, USERPROFILE=home, TMPDIR=home, TMP=home, TEMP=home,
               PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK='1',
               HF_HOME=cache, HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
               TIKTOKEN_CACHE_DIR=str(Path(cache) / 'tiktoken'),
               TOKENIZERS_PARALLELISM='false', MPLBACKEND='Agg')
    return env


def verify(path, cache):
    started = time.monotonic()
    digest = error = ''
    current = passed = total = 0

    def start(cell, cell_index):
        nonlocal current
        if cell.cell_type == 'code' and cell.source.strip():
            current = cell_index + 1

    def completed(cell, cell_index, execute_reply):
        nonlocal passed, current
        if execute_reply['content']['status'] == 'ok':
            passed += 1
            current = 0

    try:
        data = (ROOT / path).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        # Check IDs before nbformat can repair duplicates automatically (v4.5+).
        raw = json.loads(data)
        ids = set()
        sources = set()
        for current, cell in enumerate(raw['cells'], 1):
            if 'id' in cell:
                if cell['id'] in ids:
                    raise ValueError('duplicate cell ID')
                ids.add(cell['id'])
            elif raw['nbformat_minor'] >= 5:
                raise ValueError('missing cell ID')
            source = ''.join(cell['source']).strip()
            identity = (cell['cell_type'], source)
            if source and identity in sources:
                raise ValueError('duplicate cell')
            sources.add(identity)
            if cell.get('outputs') or cell.get('execution_count') is not None or cell.get('attachments'):
                raise ValueError('committed execution data')
            if cell['cell_type'] == 'code' and source:
                if re.search(r'^\s*[!%]pip\s+install\b', source, re.M):
                    raise ValueError('unchecked shell install')
                total += 1
        current = 0
        nbformat.validate(raw)
        book = nbformat.reads(data.decode('utf-8'), as_version=4)
        if not total:
            raise ValueError('no executable cells')
        with tempfile.TemporaryDirectory() as home:
            work = Path(home) / 'work'
            work.mkdir()
            client = NotebookClient(
                book, kernel_name='python3', timeout=600, allow_errors=False,
                force_raise_errors=True, on_cell_start=start, on_cell_executed=completed,
                resources={'metadata': {'path': str(work)}},
            )
            client.execute(env=kernel_environment(home, cache))
        if passed != total:
            raise RuntimeError('incomplete execution')
    except CellExecutionError as exc:
        error = exc.ename if re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]{0,80}', exc.ename) else 'CellExecutionError'
    except Exception as exc:
        # Report the type, never cell contents, tracebacks, request data or environment.
        error = type(exc).__name__
    return (path.as_posix(), digest, f'{time.monotonic() - started:.2f}',
            passed, total, current or '', error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--language', choices=LANGUAGES)
    parser.add_argument('--chapter', type=int, choices=CHAPTERS)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    if not args.report.is_absolute() or args.report.resolve().is_relative_to(ROOT):
        parser.error('use an absolute report path outside the checkout')
    if sys.prefix == sys.base_prefix:
        parser.error('run in a disposable virtual environment; setup cells install packages')
    failed = False
    with args.report.open('x', encoding='utf-8', newline='') as report, tempfile.TemporaryDirectory() as cache:
        writer = csv.writer(report, delimiter='\t', lineterminator='\n')
        writer.writerow(('path', 'sha256', 'seconds', 'passed', 'total', 'failed_cell', 'error'))
        report.flush()
        for path in notebooks(args.language, args.chapter):
            row = verify(path, cache)
            writer.writerow(row)
            report.flush()
            os.fsync(report.fileno())
            failed |= bool(row[-1])
            print(path, row[-1] or 'PASS', f'{row[3]}/{row[4]}', flush=True)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
