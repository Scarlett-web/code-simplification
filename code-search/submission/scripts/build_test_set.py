"""Build fixed test queries and per-query candidate indices without model inference."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def code_key(code):
    return hashlib.sha256(code.encode('utf-8')).hexdigest()


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def verify(output):
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        path = output / name
        if path.stat().st_size != expected['bytes'] or sha256(path) != expected['sha256']:
            raise ValueError(f'File integrity check failed: {name}')
    with (output / 'codes.jsonl').open(encoding='utf-8') as stream:
        codes = [json.loads(line) for line in stream]
    with (output / 'queries.jsonl').open(encoding='utf-8') as stream:
        queries = [json.loads(line) for line in stream]
    matrix = np.load(output / 'candidate_indices.npy', mmap_mode='r', allow_pickle=False)
    if matrix.dtype != np.dtype('<u4') or list(matrix.shape) != manifest['matrix']['shape']:
        raise ValueError('Invalid candidate matrix shape or dtype')
    if len(queries) != matrix.shape[0] or len(codes) != manifest['counts']['unique_codes']:
        raise ValueError('Invalid record counts')
    if len({r['id'] for r in queries}) != len(queries) or len({r['id'] for r in codes}) != len(codes):
        raise ValueError('Duplicate IDs')
    for i, code in enumerate(codes):
        if code['index'] != i or code['id'] != 'java_' + code_key(code['code']):
            raise ValueError('Code identity check failed')
    positives = defaultdict(set)
    for query in queries:
        positives[query['query']].add(query['correct_code_index'])
    for i, query in enumerate(queries):
        indices = matrix[i]
        answer = query['correct_code_index']
        if query['index'] != i or query['correct_code_id'] != codes[answer]['id']:
            raise ValueError(f'Query identity check failed: {i}')
        if int(indices.max()) >= len(codes) or len(np.unique(indices)) != matrix.shape[1]:
            raise ValueError(f'Invalid or repeated candidate: {i}')
        if indices[query['positive_position']] != answer:
            raise ValueError(f'Answer position check failed: {i}')
        if set(map(int, indices)) & positives[query['query']] != {answer}:
            raise ValueError(f'Incorrect negative candidate: {i}')
    result = {'status': 'passed', 'queries_checked': len(queries),
              'pairs_checked': int(matrix.size), 'file_hashes_checked': len(manifest['files'])}
    (output / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def build(source, output, candidates=1000, seed=42, audit_dir=None):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    if candidates < 2:
        raise ValueError('At least two candidates are required')
    codes, queries, lookup = [], [], {}
    positives = defaultdict(set)
    counts = Counter()
    with source.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            counts['source_records'] += 1
            row = json.loads(line)
            if row.get('language') != 'java':
                counts['skipped_non_java'] += 1
                continue
            tokens, description = row.get('code_tokens'), row.get('docstring_tokens')
            if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
                raise ValueError(f'Invalid code_tokens at line {line_number}')
            if not isinstance(description, list) or not all(isinstance(t, str) for t in description):
                raise ValueError(f'Invalid docstring_tokens at line {line_number}')
            code, query = ' '.join(tokens), ' '.join(description)
            if not code.strip() or not query.strip() or not row.get('code', '').strip():
                counts['skipped_empty'] += 1
                continue
            key = code_key(code)
            if key not in lookup:
                index = len(codes)
                lookup[key] = index
                codes.append({'index': index, 'id': 'java_' + key, 'code': code,
                              'original_code': row['code'], 'code_tokens': tokens,
                              'source_line': line_number, 'url': row.get('url'),
                              'repo': row.get('repo'), 'func_name': row.get('func_name')})
            else:
                counts['duplicate_code_records'] += 1
            index = lookup[key]
            queries.append({'index': len(queries), 'id': f'java_test_{line_number:08d}',
                            'query': query, 'correct_code_index': index,
                            'correct_code_id': codes[index]['id'],
                            'source_line': line_number, 'url': row.get('url')})
            positives[query].add(index)
    if not queries:
        raise ValueError('No valid Java queries')
    if any(len(codes) - len(positives[r['query']]) < candidates - 1 for r in queries):
        raise ValueError('Not enough distinct negative codes for the requested candidate count')
    audit = {}
    if audit_dir:
        for split in ['train', 'valid']:
            path = audit_dir / f'{split}.txt'
            hits = set()
            matching_pairs = set()
            query_pairs = {(q['query'], q['correct_code_index']) for q in queries}
            with path.open(encoding='utf-8') as stream:
                for line_number, line in enumerate(stream, 1):
                    parts = line.rstrip('\r\n').split('<CODESPLIT>')
                    if len(parts) != 5:
                        raise ValueError(f'Invalid {split} record {line_number}')
                    key = code_key(parts[4])
                    if key in lookup:
                        index = lookup[key]
                        hits.add(index)
                        if (parts[3], index) in query_pairs:
                            matching_pairs.add((parts[3], index))
            audit[split] = {'source_sha256': sha256(path),
                            'overlapping_unique_test_codes': len(hits),
                            'overlapping_test_queries_by_code': sum(q['correct_code_index'] in hits for q in queries),
                            'overlapping_unique_query_code_pairs': len(matching_pairs)}
    output.mkdir(parents=True, exist_ok=True)
    matrix = np.lib.format.open_memmap(output / 'candidate_indices.npy', mode='w+',
                                      dtype='<u4', shape=(len(queries), candidates))
    rng = random.Random(seed)
    population = range(len(codes))
    for i, query in enumerate(queries):
        excluded = positives[query['query']]
        negatives = [j for j in rng.sample(population, candidates - 1) if j not in excluded]
        selected = set(negatives) | excluded
        while len(negatives) < candidates - 1:
            index = rng.randrange(len(codes))
            if index not in selected:
                selected.add(index)
                negatives.append(index)
        position = rng.randrange(candidates)
        negatives.insert(position, query['correct_code_index'])
        query['positive_position'] = position
        matrix[i] = negatives
        if i % 5000 == 0:
            print(f'Candidate lists: {i + 1}/{len(queries)}', flush=True)
    matrix.flush()
    del matrix
    write_jsonl(output / 'codes.jsonl', codes)
    write_jsonl(output / 'queries.jsonl', queries)
    query_counts = Counter(q['query'] for q in queries)
    pair_counts = Counter((q['query'], q['correct_code_index']) for q in queries)
    counts.update({'queries': len(queries), 'unique_codes': len(codes),
                   'repeated_query_records': sum(n - 1 for n in query_counts.values()),
                   'duplicate_query_code_pair_records': sum(n - 1 for n in pair_counts.values()),
                   'query_texts_with_multiple_known_answers': sum(len(v) > 1 for v in positives.values())})
    manifest = {
        'schema_version': 1, 'split': 'test', 'seed': seed,
        'source': {'path': str(source.resolve()), 'sha256': sha256(source)},
        'counts': dict(counts), 'candidates_per_query': candidates,
        'total_pairs_per_model': len(queries) * candidates,
        'matrix': {'file': 'candidate_indices.npy', 'dtype': 'uint32',
                   'shape': [len(queries), candidates],
                   'meaning': 'row=query index; cell=zero-based row index in codes.jsonl'},
        'query_policy': 'Keep all valid source queries, including repeated query/code pairs; report duplicates.',
        'code_policy': 'Deduplicate exact space-joined code_tokens; first source occurrence supplies original_code.',
        'text_policy': 'Model code=space-joined code_tokens; query=space-joined docstring_tokens, matching TXT preprocessing.',
        'candidate_policy': 'Uniform sampled distinct negative code indices; exclude all known answers for identical query text; randomly insert the paired answer.',
        'simplification_contract': 'Preserve code id/index and query/candidate mapping; simplify original_code; return simplified code with the same id. Do not simplify queries.',
        'cross_split_audit': audit,
        'notes': ['No model inference or tuning is performed.',
                  'This is a documented sampled 1000-candidate protocol, not a claim of byte-identical reproduction of the reference preprocessing.',
                  'Cross-split overlaps are reported, not silently removed from the course test data.'],
        'files': {name: {'sha256': sha256(output / name), 'bytes': (output / name).stat().st_size}
                  for name in ['codes.jsonl', 'queries.jsonl', 'candidate_indices.npy']}}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(
        'E:/FilePackage/information retrieval/codesearch_data/java_test_0.jsonl/java_test_0.jsonl'))
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'outputs/test_set')
    parser.add_argument('--audit-dir', type=Path, default=Path(
        'E:/FilePackage/information retrieval/codesearch_data/train_valid/java'))
    parser.add_argument('--candidates', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--verify-only', action='store_true', help='Verify an existing dataset without rebuilding it')
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify(args.output_dir), indent=2))
        return
    started = time.perf_counter()
    manifest = build(args.source, args.output_dir, args.candidates, args.seed, args.audit_dir)
    verification = verify(args.output_dir)
    print(json.dumps({'counts': manifest['counts'], 'cross_split_audit': manifest['cross_split_audit'],
                      'total_pairs_per_model': manifest['total_pairs_per_model'],
                      'verification': verification,
                      'seconds': time.perf_counter() - started}, indent=2), flush=True)


if __name__ == '__main__':
    main()
