"""Fixed validation-pool retrieval evaluation of the trained pair classifiers."""

import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from transformers import RobertaTokenizer
from frozen_model import load_frozen


def metrics(ranks):
    return {'mrr': sum(1 / r for r in ranks) / len(ranks),
            **{f'recall@{k}': sum(r <= k for r in ranks) / len(ranks) for k in [1, 5, 10]}}


def build_pool(source, size, seed):
    rows, codes, queries = [], set(), set()
    with source.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.rstrip('\r\n').split('<CODESPLIT>')
            if len(fields) != 5:
                raise ValueError(f'Invalid record at line {line_number}')
            if fields[0] != '1':
                continue
            query, code = fields[3], fields[4]
            canonical_code, canonical_query = ' '.join(code.split()), ' '.join(query.split())
            if not canonical_code or not canonical_query or canonical_code in codes or canonical_query in queries:
                continue
            codes.add(canonical_code)
            queries.add(canonical_query)
            rows.append({'id': f'valid_{line_number}', 'line': line_number,
                         'url': fields[1], 'query': query, 'code': code})
    if len(rows) < size:
        raise ValueError('Insufficient unique positive records')
    return {'source': str(source.resolve()), 'size': size, 'seed': seed,
            'records': random.Random(seed).sample(rows, size)}


def evaluate(name, pool, args, destination):
    started = time.perf_counter()
    device = torch.device(args.device)
    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize()
    training_dir = args.checkpoints_dir / name
    training = json.loads((training_dir / 'metrics.json').read_text(encoding='utf-8'))
    max_length = training['config']['max_length']
    path = args.models_dir / f'{name}-base'
    model = load_frozen(name, training_dir / 'best_model.pt', path)
    model.to(device).eval()
    synchronize()
    tokenizer = RobertaTokenizer.from_pretrained(str(path), local_files_only=True)
    load_seconds = time.perf_counter() - started
    prep_start = time.perf_counter()
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=True)
    rows = pool['records']
    queries = [tokenizer.encode(r['query'], add_special_tokens=False,
                               truncation=True, max_length=budget // 2) for r in rows]
    codes = [tokenizer.encode(r['code'], add_special_tokens=False,
                             truncation=True, max_length=budget) for r in rows]
    batches = []
    for query in queries:
        for code in codes:
            ids = tokenizer.build_inputs_with_special_tokens(query, code[:budget - len(query)])
            batches.append({'input_ids': ids, 'attention_mask': [1] * len(ids)})
    prep_seconds = time.perf_counter() - prep_start
    scores, forward_seconds, ties, rankings = [], 0., 0, []
    with torch.inference_mode():
        warm = tokenizer.pad(batches[:args.batch_size], padding=True, return_tensors='pt')
        warm = {k: v.to(device) for k, v in warm.items()}
        synchronize()
        warm_start = time.perf_counter()
        model(**warm)
        synchronize()
        warm_seconds = time.perf_counter() - warm_start
        score_start = time.perf_counter()
        for offset in range(0, len(batches), args.batch_size):
            inputs = tokenizer.pad(batches[offset:offset + args.batch_size], padding=True, return_tensors='pt')
            inputs = {k: v.to(device) for k, v in inputs.items()}
            synchronize()
            tick = time.perf_counter()
            logits = model(**inputs)
            synchronize()
            forward_seconds += time.perf_counter() - tick
            if not torch.isfinite(logits).all():
                raise RuntimeError('Non-finite retrieval score')
            scores.extend(logits.softmax(-1)[:, 1].tolist())
            if offset == 0 or (offset // args.batch_size + 1) % 100 == 0:
                print(f'{name}: {min(offset + args.batch_size, len(batches))}/{len(batches)} pairs', flush=True)
        scoring_seconds = time.perf_counter() - score_start
    rank_start = time.perf_counter()
    for index, row in enumerate(rows):
        values = scores[index * len(rows):(index + 1) * len(rows)]
        order = sorted(range(len(rows)), key=lambda j: (-values[j], rows[j]['id']))
        rank = order.index(index) + 1
        ties += sum(value == values[index] for value in values) - 1
        rankings.append({'query_id': row['id'], 'correct_code_id': row['id'], 'rank': rank,
                         'top10': [{'code_id': rows[j]['id'], 'score': values[j]} for j in order[:10]]})
    ranking_seconds = time.perf_counter() - rank_start
    report = {'model': name, 'device': str(device), 'precision': 'float32',
              'gpu_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
              'threads': args.threads,
              'batch_size': args.batch_size, 'max_length': max_length,
              'removal_ratio': 0, 'queries': len(rows), 'candidates_per_query': len(rows),
              'pairs': len(batches), 'checkpoint': str((training_dir / 'best_model.pt').resolve()),
              'pool_sha256': hashlib.sha256(json.dumps(pool, sort_keys=True).encode()).hexdigest(),
              'metrics': metrics([r['rank'] for r in rankings]),
              'tie_rule': 'score descending, then code ID ascending', 'correct_score_ties': ties,
              'timing': {'load_seconds': load_seconds, 'preprocessing_seconds': prep_seconds,
                         'warmup_seconds': warm_seconds, 'forward_seconds': forward_seconds,
                         'scoring_seconds': scoring_seconds, 'ranking_seconds': ranking_seconds,
                         'scoring_pairs_per_second': len(batches) / scoring_seconds,
                         'scoring_seconds_per_query': scoring_seconds / len(rows),
                         'total_seconds': time.perf_counter() - started},
              'scope': 'Small validation development evaluation; not official test results.'}
    (destination / f'{name}_metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (destination / f'{name}_rankings.json').write_text(json.dumps(rankings, indent=2), encoding='utf-8')
    # Retain every pair score so ranks and metrics can be independently recomputed.
    (destination / f'{name}_scores.json').write_text(json.dumps(scores), encoding='utf-8')
    print(json.dumps(report), flush=True)
    del model
    gc.collect()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-dir', type=Path, default=Path('E:/AI_models'))
    parser.add_argument('--valid-file', type=Path, default=Path(
        'E:/FilePackage/information retrieval/codesearch_data/train_valid/java/valid.txt'))
    root = Path(__file__).parent / 'outputs'
    parser.add_argument('--checkpoints-dir', type=Path, default=root)
    parser.add_argument('--output-dir', type=Path, default=root / 'retrieval')
    parser.add_argument('--size', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--pool-file', type=Path, help='Use an existing fixed pool unchanged')
    args = parser.parse_args()
    if min(args.size, args.batch_size, args.threads) < 1:
        parser.error('size, batch-size and threads must be positive')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('Output directory is not empty; choose a new --output-dir')
    torch.set_num_threads(args.threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    pool = (json.loads(args.pool_file.read_text(encoding='utf-8')) if args.pool_file
            else build_pool(args.valid_file, args.size, args.seed))
    rows = pool['records']
    if not rows or len({r['id'] for r in rows}) != len(rows) or len({r['code'] for r in rows}) != len(rows):
        raise ValueError('Pool IDs and candidate codes must be unique')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'pool.json').write_text(json.dumps(pool, ensure_ascii=False, indent=2), encoding='utf-8')
    reports = [evaluate(name, pool, args, args.output_dir) for name in ['codebert', 'codet5']]
    (args.output_dir / 'summary.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
