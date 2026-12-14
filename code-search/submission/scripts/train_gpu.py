"""CUDA training entry point; shares the CPU baseline architecture and tokenization."""

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

from train import PairClassifier, RobertaTokenizer, sample_data, torch
from transformers import RobertaTokenizerFast
from torch.utils.data import DataLoader


def make_loader(records, tokenizer, args, shuffle):
    budget = args.max_length - tokenizer.num_special_tokens_to_add(pair=True)
    encoded = []
    for start in range(0, len(records), 1000):
        chunk = records[start:start+1000]
        queries = tokenizer([r['query'] for r in chunk], add_special_tokens=False,
                            truncation=True, max_length=budget//2)['input_ids']
        codes = tokenizer([r['code'] for r in chunk], add_special_tokens=False,
                          truncation=True, max_length=budget)['input_ids']
        for record, query, code in zip(chunk, queries, codes):
            ids = tokenizer.build_inputs_with_special_tokens(query, code[:budget-len(query)])
            encoded.append({'input_ids': ids, 'attention_mask': [1]*len(ids), 'label': record['label']})
        if start % 100000 == 0:
            print(f'Tokenized {min(start+1000,len(records))}/{len(records)}', flush=True)
    def collate(batch):
        inputs = tokenizer.pad([{k:v for k,v in r.items() if k != 'label'} for r in batch],
                               padding=True, return_tensors='pt')
        return inputs, torch.tensor([r['label'] for r in batch])
    return DataLoader(encoded, batch_size=args.batch_size, shuffle=shuffle,
                      collate_fn=collate, generator=torch.Generator().manual_seed(args.seed))


def read_all(path):
    rows = []
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            parts = line.rstrip('\r\n').split('<CODESPLIT>')
            if len(parts) != 5 or parts[0] not in ('0', '1') or not parts[3].strip() or not parts[4].strip():
                raise ValueError(f'Invalid record: {path}:{line_number}')
            rows.append(dict(line=line_number, label=int(parts[0]), query=parts[3], code=parts[4]))
    return rows


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['codebert', 'codet5'])
    parser.add_argument('--models-dir', required=True, type=Path)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--train-samples', type=int, default=0, help='0 means all records')
    parser.add_argument('--valid-samples', type=int, default=0)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--patience', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA PyTorch and GPU required')
    if min(args.batch_size, args.epochs, args.threads, args.patience) < 1 or not 8 <= args.max_length <= 512:
        parser.error('Invalid training limits')
    if any(n < 0 or (n and n % 2) for n in [args.train_samples, args.valid_samples]):
        parser.error('sample sizes must be 0 or positive even numbers')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device('cuda')
    use_bf16 = torch.cuda.is_bf16_supported()
    def amp():
        return torch.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    output = args.output_dir / args.model
    output.mkdir(parents=True, exist_ok=True)
    best_path, last_path = output / 'best_model.pt', output / 'last_model.pt'
    if (best_path.exists() or last_path.exists()) and not args.resume:
        raise FileExistsError('Existing run; use --resume or a different output directory')
    print(f'GPU: {torch.cuda.get_device_name(0)}; bf16={use_bf16}; preparing data', flush=True)
    started = time.perf_counter()
    train = (sample_data(args.data_dir / 'train.txt', args.train_samples, args.seed)
             if args.train_samples else read_all(args.data_dir / 'train.txt'))
    valid = (sample_data(args.data_dir / 'valid.txt', args.valid_samples, args.seed)
             if args.valid_samples else read_all(args.data_dir / 'valid.txt'))
    pairs = {(r['query'], r['code']) for r in train}
    before = len(valid)
    valid = [r for r in valid if (r['query'], r['code']) not in pairs]
    del pairs
    if not valid:
        raise ValueError('No validation records after removing overlapping pairs')
    save_json(output / 'sample_indices.json', {k: [{'line': r['line'], 'label': r['label']} for r in v]
              for k, v in [('train', train), ('valid', valid)]})
    report = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
              'precision': 'bf16 autocast' if use_bf16 else 'float32',
              'train_samples': len(train), 'valid_samples': len(valid),
              'removed_overlapping_validation_pairs': before - len(valid),
              'removal_ratio': 0, 'epochs': [], 'status': 'preparing'}
    save_json(output / 'metrics.json', report)
    tokenizer_path = str(args.models_dir / f'{args.model}-base')
    tokenizer = RobertaTokenizerFast.from_pretrained(tokenizer_path, local_files_only=True)
    reference = RobertaTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    for row in train[:100]:
        for key in ['query', 'code']:
            if tokenizer.encode(row[key], truncation=True, max_length=args.max_length) != reference.encode(
                    row[key], truncation=True, max_length=args.max_length):
                raise RuntimeError('Fast tokenizer does not match the baseline tokenizer')
    del reference
    print(f'Tokenizing train={len(train)}, valid={len(valid)}', flush=True)
    train_loader = make_loader(train, tokenizer, args, True)
    valid_loader = make_loader(valid, tokenizer, args, False)
    del train, valid
    model = PairClassifier(args.model, args.models_dir / f'{args.model}-base').to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best, bad_epochs, start_epoch = math.inf, 0, 0
    if args.resume:
        state = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state['state_dict'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        start_epoch, best, bad_epochs = state['epoch'], state['best'], state['bad_epochs']
        report['epochs'] = state['history']
        del state
    def evaluate():
        model.eval()
        loss_sum, correct, count = 0., 0, 0
        with torch.inference_mode(), amp():
            for inputs, labels in valid_loader:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                labels = labels.to(device)
                logits = model(**inputs)
                loss = torch.nn.functional.cross_entropy(logits.float(), labels)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite validation loss')
                loss_sum += loss.item() * len(labels)
                correct += (logits.argmax(1) == labels).sum().item()
                count += len(labels)
        return {'loss': loss_sum / count, 'accuracy': correct / count, 'samples': count}
    for epoch in range(start_epoch, args.epochs):
        model.train()
        torch.cuda.synchronize()
        tick, loss_sum, count = time.perf_counter(), 0., 0
        report['status'] = 'training'
        save_json(output / 'metrics.json', report)
        for step, (inputs, labels) in enumerate(train_loader, 1):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with amp():
                loss = torch.nn.functional.cross_entropy(model(**inputs).float(), labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            count += len(labels)
            if step == 1 or step % 100 == 0:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - tick
                print(f'{args.model} epoch={epoch+1} step={step}/{len(train_loader)} loss={loss.item():.4f} '
                      f'pairs/s={count/elapsed:.1f} eta_min={(len(train_loader)-step)*elapsed/step/60:.1f}', flush=True)
        validation = evaluate()
        record = {'epoch': epoch+1, 'train_loss': loss_sum/count, 'validation': validation,
                  'seconds': time.perf_counter()-tick}
        report['epochs'].append(record)
        print(json.dumps(record), flush=True)
        if validation['loss'] < best:
            best, bad_epochs = validation['loss'], 0
            torch.save({'state_dict': model.state_dict(), 'model': args.model,
                        'epoch': epoch+1, 'validation': validation}, best_path.with_suffix('.tmp'))
            best_path.with_suffix('.tmp').replace(best_path)
        else:
            bad_epochs += 1
        torch.save({'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'epoch': epoch+1, 'best': best, 'bad_epochs': bad_epochs, 'history': report['epochs']},
                   last_path.with_suffix('.tmp'))
        last_path.with_suffix('.tmp').replace(last_path)
        save_json(output / 'metrics.json', report)
        if bad_epochs >= args.patience:
            break
    state = torch.load(best_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state['state_dict'], strict=True)
    report['best_validation'] = evaluate()
    report['best_epoch'] = state['epoch']
    report['status'] = 'completed'
    report['total_seconds'] = time.perf_counter() - started
    save_json(output / 'metrics.json', report)
    print(f'Completed {args.model}', flush=True)


if __name__ == '__main__':
    main()
