"""Train a query/code pair classifier on the original (0% removal) Java data."""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, RobertaTokenizer, T5EncoderModel


def sample_data(path, count, seed):
    """Uniform reservoir sampling within each label, preserving equal class sizes."""
    rng = random.Random(seed)
    pools, seen = [[], []], [0, 0]
    for line_number, line in enumerate(path.open(encoding='utf-8'), 1):
        fields = line.rstrip('\r\n').split('<CODESPLIT>')
        if len(fields) != 5 or fields[0] not in ('0', '1'):
            raise ValueError(f'{path}:{line_number}: invalid five-field record')
        label = int(fields[0])
        if not fields[3].strip() or not fields[4].strip():
            raise ValueError(f'{path}:{line_number}: empty query or code')
        record = {'line': line_number, 'label': label, 'query': fields[3], 'code': fields[4]}
        seen[label] += 1
        capacity = count // 2
        if len(pools[label]) < capacity:
            pools[label].append(record)
        else:
            index = rng.randrange(seen[label])
            if index < capacity:
                pools[label][index] = record
    if any(len(pool) != count // 2 for pool in pools):
        raise ValueError(f'Not enough samples in {path}')
    records = pools[0] + pools[1]
    rng.shuffle(records)
    return records


class PairClassifier(nn.Module):
    """Jointly encode query and code; classify masked mean pooled encoder states."""

    def __init__(self, name, model_path):
        super().__init__()
        encoder_class = AutoModel if name == 'codebert' else T5EncoderModel
        self.encoder = encoder_class.from_pretrained(str(model_path), local_files_only=True)
        config = self.encoder.config
        width = config.hidden_size if name == 'codebert' else config.d_model
        self.classifier = nn.Linear(width, 2)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.classifier(pooled)


def make_loader(records, tokenizer, args, shuffle):
    # Reserve half the budget for each side before adding model-specific separators.
    budget = args.max_length - tokenizer.num_special_tokens_to_add(pair=True)
    encoded = []
    for record in records:
        query = tokenizer.encode(record['query'], add_special_tokens=False,
                                 truncation=True, max_length=budget // 2)
        code = tokenizer.encode(record['code'], add_special_tokens=False,
                                truncation=True, max_length=budget - len(query))
        ids = tokenizer.build_inputs_with_special_tokens(query, code)
        encoded.append({'input_ids': ids, 'attention_mask': [1] * len(ids), 'label': record['label']})

    def collate(batch):
        inputs = tokenizer.pad(
            [{k: v for k, v in item.items() if k != 'label'} for item in batch],
            padding=True, return_tensors='pt'
        )
        return inputs, torch.tensor([item['label'] for item in batch])

    return DataLoader(encoded, batch_size=args.batch_size, shuffle=shuffle,
                      collate_fn=collate, generator=torch.Generator().manual_seed(args.seed))


def evaluate(model, loader):
    model.eval()
    total_loss, correct, total = 0., 0, 0
    with torch.inference_mode():
        for inputs, labels in loader:
            logits = model(**inputs)
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError('Non-finite validation output')
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)
    return {'loss': total_loss / total, 'accuracy': correct / total, 'samples': total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['codebert', 'codet5'], required=True)
    parser.add_argument('--models-dir', type=Path, default=Path('E:/AI_models'))
    parser.add_argument('--data-dir', type=Path, default=Path(
        'E:/FilePackage/information retrieval/codesearch_data/train_valid/java'))
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'outputs')
    parser.add_argument('--train-samples', type=int, default=1000)
    parser.add_argument('--valid-samples', type=int, default=200)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if any(n < 1 for n in [args.epochs, args.batch_size, args.threads]):
        parser.error('epochs, batch-size and threads must be positive')
    if any(n < 2 or n % 2 for n in [args.train_samples, args.valid_samples]):
        parser.error('sample counts must be positive even numbers')
    if not 8 <= args.max_length <= 512 or not 0 < args.learning_rate < 1:
        parser.error('max-length must be 8..512 and learning-rate must be 0..1')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    started = time.perf_counter()
    output = args.output_dir / args.model
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'best_model.pt'
    if checkpoint.exists():
        raise FileExistsError(f'{checkpoint} already exists; use another --output-dir')
    train = sample_data(args.data_dir / 'train.txt', args.train_samples, args.seed)
    valid = sample_data(args.data_dir / 'valid.txt', args.valid_samples, args.seed)
    if {(r['query'], r['code']) for r in train} & {(r['query'], r['code']) for r in valid}:
        raise ValueError('Sampled train and validation pairs overlap')
    manifest = {split: [{'line': r['line'], 'label': r['label']} for r in rows]
                for split, rows in [('train', train), ('valid', valid)]}
    (output / 'sample_indices.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    model_path = args.models_dir / f'{args.model}-base'
    tokenizer = RobertaTokenizer.from_pretrained(str(model_path), local_files_only=True)
    train_loader = make_loader(train, tokenizer, args, True)
    valid_loader = make_loader(valid, tokenizer, args, False)
    model = PairClassifier(args.model, model_path)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    report = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'device': 'cpu', 'removal_ratio': 0, 'initial_validation': evaluate(model, valid_loader),
              'epochs': []}
    print(json.dumps(report['initial_validation']), flush=True)
    best_loss = math.inf
    for epoch in range(args.epochs):
        model.train()
        epoch_start, loss_sum, count = time.perf_counter(), 0., 0
        for step, (inputs, labels) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(**inputs), labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            count += len(labels)
            if step == 1 or step % 10 == 0:
                print(f'{args.model} epoch={epoch + 1} step={step}/{len(train_loader)} loss={loss.item():.4f}', flush=True)
        validation = evaluate(model, valid_loader)
        record = {'epoch': epoch + 1, 'train_loss': loss_sum / count,
                  'validation': validation, 'seconds': time.perf_counter() - epoch_start}
        report['epochs'].append(record)
        print(json.dumps(record), flush=True)
        if validation['loss'] < best_loss:
            best_loss = validation['loss']
            torch.save({'state_dict': model.state_dict(), 'model': args.model,
                        'epoch': epoch + 1, 'validation': validation}, checkpoint)
    # Restore the saved weights and compare their predictions with a fresh reload.
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()
    probe, _ = next(iter(valid_loader))
    with torch.inference_mode():
        expected = model(**probe).clone()
    del optimizer, model, saved
    import gc
    gc.collect()
    restored = PairClassifier(args.model, model_path)
    restored.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'], strict=True)
    restored.eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored(**probe), expected, rtol=0, atol=0)
    report['reload_check'] = 'passed: identical logits'
    report['best_validation'] = evaluate(restored, valid_loader)
    report['total_seconds'] = time.perf_counter() - started
    (output / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Completed {args.model}: {output}', flush=True)


if __name__ == '__main__':
    main()
