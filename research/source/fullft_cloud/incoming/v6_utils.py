"""Full V3 LoRA experiment. --stage prepare never loads model weights or trains.

One source row is one training example, including the longest paragraphs. Only
assistant tokens receive loss. Checkpointed output-head chunks bound vocabulary
logit memory without shortening context or dropping answer tokens.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import sys
import time

VERSION = 'neijing-full-v1'
SOURCE_FILES = {
    'train.jsonl': 'train_all_context.jsonl',
    'train_provenance.jsonl': 'train_all_context_provenance.jsonl',
    'validation.jsonl': 'validation_all_context.jsonl',
    'validation_provenance.jsonl': 'validation_all_context_provenance.jsonl',
    'term_test.jsonl': 'evaluation/terms_not_found_in_added_passages.jsonl',
    'passages.jsonl': 'evaluation/neijing_passages_test.jsonl',
    'passage_test_provenance.jsonl': 'neijing/test_records.jsonl',
    'dataset_statistics.json': 'statistics.json',
    'dataset_checks.json': 'checks.json',
    'chapter_split_manifest.json': 'chapter_split_manifest.json',
}


def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def readjl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]


def savej(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(p)


def savejl(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def token_ids(value):
    if isinstance(value, Mapping):
        value = value['input_ids']
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if value and isinstance(value[0], list):
        assert len(value) == 1
        value = value[0]
    assert value and all(isinstance(n, int) for n in value), 'Expected a nonempty list of token IDs'
    return value


def user_text(row):
    return row['instruction'] + '\n\n' + row['input']


def encode_row(tokenizer, row, sample_id):
    prompt = token_ids(tokenizer.apply_chat_template(
        [{'role': 'user', 'content': user_text(row)}], tokenize=True,
        add_generation_prompt=True, truncation=False))
    whole = token_ids(tokenizer.apply_chat_template(
        [{'role': 'user', 'content': user_text(row)},
         {'role': 'assistant', 'content': row['output']}],
        tokenize=True, add_generation_prompt=False, truncation=False))
    assert whole[:len(prompt)] == prompt, f'Assistant prefix mismatch: {sample_id}'
    assert len(whole) > len(prompt)
    return {'sample_id': sample_id, 'ids': whole, 'prompt_length': len(prompt),
            'target_tokens': len(whole) - len(prompt)}


def prepare(args):
    """Freeze all approved samples and tokenize on CPU; never load base weights."""
    from transformers import AutoTokenizer
    data = args.root / 'data'
    data.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((args.dataset / 'manifest.json').read_text(encoding='utf-8'))
    published = {r['file'].replace('\\', '/'): r['sha256'] for r in source_manifest['files']}
    for dest, origin in SOURCE_FILES.items():
        src = args.dataset / origin
        assert sha(src) == published[origin], f'Dataset was changed after preparation: {origin}'
        dst = data / dest
        if dst.exists():
            assert sha(dst) == sha(src), f'Frozen snapshot differs: {dst}. Choose a new experiment root.'
        else:
            shutil.copy2(src, dst)
    checks = json.loads((data / 'dataset_checks.json').read_text(encoding='utf-8'))
    assert all(checks.values()), checks
    frozen = {name: {'source': str(args.dataset / src), 'sha256': sha(data / name)}
              for name, src in SOURCE_FILES.items()}
    model_manifest = args.model_path.parent / 'model_download_manifest.json'
    model_info = json.loads(model_manifest.read_text(encoding='utf-8'))
    for name, details in model_info['files'].items():
        assert sha(args.model_path / name) == details['sha256'], f'Base model hash mismatch: {name}'
    snapshot = {'files': frozen, 'model_id': model_info['model_id'], 'revision': model_info['revision'],
                'model_files': {n: d['sha256'] for n, d in model_info['files'].items()},
                'reference_status': 'published_translation_OCR_pending_full_human_proofreading',
                'training_and_validation_not_sampled': True, 'test_used_for_training': False}
    mp = data / 'manifest.json'
    if mp.exists():
        assert json.loads(mp.read_text(encoding='utf-8')) == snapshot, 'Snapshot manifest changed'
    else:
        savej(mp, snapshot)
    shutil.copy2(model_manifest, args.root / 'model_download_manifest.json')
    train, val, terms, passages = [readjl(data / (n + '.jsonl'))
                                   for n in ['train', 'validation', 'term_test', 'passages']]
    train_meta, val_meta = [readjl(data / (n + '_provenance.jsonl')) for n in ['train', 'validation']]
    assert len(train) == len(train_meta) == 16515
    assert len(val) == len(val_meta) == 1893
    assert len(terms) == 1452 and len(passages) == 182
    ids = [{m['sample_id'] for m in ms} for ms in [train_meta, val_meta]]
    test_ids = {r['sample_id'] for r in terms + passages}
    assert len(ids[0]) == len(train) and len(ids[1]) == len(val)
    assert not (ids[0] & ids[1] or ids[0] & test_ids or ids[1] & test_ids)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = {}; audit = []
    for split, rs, ms in [('train', train, train_meta), ('validation', val, val_meta)]:
        encoded[split] = []
        for row, meta in zip(rs, ms):
            e = encode_row(tokenizer, row, meta['sample_id'])
            assert len(e['ids']) <= args.max_length, f"Sample {e['sample_id']} has {len(e['ids'])} tokens; increase --max-length. Nothing was truncated."
            e['material_type'] = meta['material_type']
            encoded[split].append(e)
            audit.append({'split': split, 'sample_id': e['sample_id'], 'material_type': e['material_type'],
                          'chat_tokens': len(e['ids']), 'prompt_tokens': e['prompt_length'], 'target_tokens': e['target_tokens']})
    savejl(args.root / 'logs/token_lengths.jsonl', audit)
    test_lengths = {}
    for name, rs, maximum in [('terms', terms, args.term_max_new_tokens), ('passages', passages, args.passage_max_new_tokens)]:
        maximum_reference = max(len(tokenizer.encode(r['output'], add_special_tokens=False)) for r in rs)
        assert maximum >= maximum_reference, f'{name} generation budget is smaller than its longest reference'
        test_lengths[name] = {'max_reference_tokens': maximum_reference, 'generation_max_new_tokens': maximum}
    savej(args.root / 'logs/test_length_budgets.json', test_lengths)
    expected = math.ceil(len(train) / args.accumulation) * args.epochs
    plan = {'version': VERSION, 'runner_sha256': sha(Path(__file__)), 'seed': args.seed, 'epochs': args.epochs,
            'train_examples': len(train), 'validation_examples': len(val),
            'train_by_material': dict(Counter(x['material_type'] for x in train_meta)),
            'validation_by_material': dict(Counter(x['material_type'] for x in val_meta)),
            'term_test_conditions': len(terms), 'passage_test_examples': len(passages), 'test_length_budgets': test_lengths,
            'max_actual_train_tokens': max(len(x['ids']) for x in encoded['train']),
            'max_actual_validation_tokens': max(len(x['ids']) for x in encoded['validation']),
            'max_sequence_length_guard': args.max_length, 'micro_batch': 1,
            'gradient_accumulation': args.accumulation, 'optimizer_steps': expected,
            'lora_rank': args.rank, 'lora_alpha': 2 * args.rank, 'lora_dropout': 0.05,
            'lora_target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
            'learning_rate': args.learning_rate, 'optimizer': 'AdamW', 'weight_decay': 0.0,
            'warmup_steps': min(100, max(1, expected // 20)), 'max_grad_norm': 1.0,
            'dtype': 'bfloat16', 'base_quantized': False, 'attention': 'sdpa',
            'gradient_checkpointing': True, 'loss_head_chunk_tokens': args.loss_chunk_size,
            'loss': 'mean assistant-token cross entropy per example; checkpointed output head chunks',
            'all_examples_retained': True, 'truncation': False,
            'generation': {'do_sample': False, 'num_beams': 1, 'repetition_penalty': 1.05,
                           'term_max_new_tokens': args.term_max_new_tokens,
                           'passage_max_new_tokens': args.passage_max_new_tokens},
            'checkpoint_selection': 'fixed final epoch; no test-score based selection',
            'data_manifest_sha256': sha(mp), 'model_path': str(args.model_path),
            'training_environment': str(Path(sys.executable).resolve())}
    fingerprint = digest(plan)
    plan['fingerprint'] = fingerprint
    config_path = args.root / 'run_config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text(encoding='utf-8')) == plan, 'Run configuration changed. Use a new --root.'
    else:
        savej(config_path, plan)
    summary = {'train_retained': len(train), 'validation_retained': len(val),
               'excluded_or_truncated': 0, 'max_train_tokens': plan['max_actual_train_tokens'],
               'max_validation_tokens': plan['max_actual_validation_tokens'],
               'assistant_only_loss': True, 'cpu_tokenization_only': True}
    savej(args.root / 'logs/tokenization.json', summary)
    log('Full-data preparation: ' + json.dumps(summary))
    return plan, tokenizer, encoded, terms, passages


def body_and_head(model):
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    assert hasattr(base, 'model') and hasattr(base, 'get_output_embeddings')
    return base.model, base.get_output_embeddings()


def assistant_loss(model, example, device, chunk_size):
    """Equivalent to masked causal CE; context and all answer tokens are intact."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    ids = torch.tensor([example['ids']], dtype=torch.long, device=device)
    body, head = body_and_head(model)
    output = body(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    p = example['prompt_length']
    hidden = output.last_hidden_state[0, p - 1:-1]
    labels = ids[0, p:]
    assert len(labels) == example['target_tokens'] == hidden.shape[0]
    def chunk_nll(h, y):
        return F.cross_entropy(head(h).float(), y, reduction='sum')
    loss = None
    for begin in range(0, len(labels), chunk_size):
        h, y = hidden[begin:begin + chunk_size], labels[begin:begin + chunk_size]
        value = checkpoint(chunk_nll, h, y, use_reentrant=False) if torch.is_grad_enabled() else chunk_nll(h, y)
        loss = value if loss is None else loss + value
    return loss / len(labels)


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16,
                device_map={'': 'cuda:0'}, attn_implementation='sdpa',
                local_files_only=True, trust_remote_code=False)


def evaluate_loss(model, encoded_val, root, tag, fingerprint, chunk_size, adapter_hash=None):
    import torch
    path = root / 'results' / (tag + '_validation_loss.json')
    key = {'fingerprint': fingerprint, 'adapter_sha256': adapter_hash}
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        assert old['identity'] == key, 'Cached validation loss belongs to another run'
        return old
    model.eval(); model.config.use_cache = False
    total = defaultdict(float); tokens = Counter(); counts = Counter(); start = time.monotonic()
    with torch.no_grad():
        for i, e in enumerate(encoded_val, 1):
            value = float(assistant_loss(model, e, 'cuda:0', chunk_size))
            assert math.isfinite(value), f'Nonfinite validation loss {e["sample_id"]}'
            typ = e['material_type']; n = e['target_tokens']
            total[typ] += value * n; tokens[typ] += n; counts[typ] += 1
            if i % 100 == 0 or i == len(encoded_val):
                log(f'{tag} validation {i}/{len(encoded_val)}')
    result = {'identity': key, 'examples': len(encoded_val), 'target_tokens': sum(tokens.values()),
              'target_token_weighted_loss': sum(total.values()) / sum(tokens.values()),
              'by_material': {k: {'n': counts[k], 'target_tokens': tokens[k], 'loss': total[k] / tokens[k]} for k in counts},
              'seconds': time.monotonic() - start}
    savej(path, result); return result


def epoch_batches(n, accumulation, seed, epoch):
    order = list(range(n)); random.Random(seed + epoch).shuffle(order)
    return [order[i:i + accumulation] for i in range(0, n, accumulation)]


def train(model, encoded_train, tokenizer, args, config):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    summary_path = args.root / 'results/training_summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        assert summary['fingerprint'] == config['fingerprint']
        assert sha(args.root / 'adapter/adapter_model.safetensors') == summary['adapter_sha256']
        log('Completed adapter found; all training examples were already processed.'); return
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.rank * 2,
                            target_modules=config['lora_target_modules'], lora_dropout=0.05,
                            bias='none', task_type=TaskType.CAUSAL_LM))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads(); model.config.use_cache = False; model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0)
    batch_plan = [(epoch, inds) for epoch in range(args.epochs)
                  for inds in epoch_batches(len(encoded_train), args.accumulation, args.seed, epoch)]
    assert len(batch_plan) == config['optimizer_steps']
    ckpt = args.root / 'checkpoints/latest.pt'
    completed = 0; processed = 0; elapsed_before = 0; first_loss = None; mean_loss = None
    if ckpt.exists():
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
        assert state['fingerprint'] == config['fingerprint'], 'Checkpoint configuration mismatch'
        set_peft_model_state_dict(model, state['adapter'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['python_rng'])
        completed = state['completed_steps']; processed = state['processed_examples']
        elapsed_before = state['elapsed_seconds']; first_loss = state['first_loss']; mean_loss = state['last_loss']
        assert 0 <= completed <= len(batch_plan)
        assert processed == sum(len(inds) for _, inds in batch_plan[:completed])
        del state
        log(f'Resume training at optimizer step {completed}; processed micro-batches {processed}')
    start = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    def save_checkpoint(step):
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        value = {'fingerprint': config['fingerprint'], 'completed_steps': step,
                 'processed_examples': processed, 'elapsed_seconds': elapsed_before + time.monotonic() - start,
                 'first_loss': first_loss, 'last_loss': mean_loss,
                 'adapter': {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()},
                 'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all(), 'python_rng': random.getstate()}
        tmp = ckpt.with_suffix('.pt.tmp'); torch.save(value, tmp); tmp.replace(ckpt)
    # A resume can rewind to the most recent saved update; keep one authoritative row per step.
    logfile = args.root / 'logs/training.jsonl'
    if logfile.exists():
        old = read_progress(logfile)
        savejl(logfile, [r for r in old if r['step'] <= completed])
    log(f'Train {len(encoded_train)} complete examples x {args.epochs} epoch(s); {len(batch_plan)} updates')
    with logfile.open('a', encoding='utf-8') as handle:
        for bi in range(completed, len(batch_plan)):
            epoch, inds = batch_plan[bi]; step = bi + 1
            optimizer.zero_grad(set_to_none=True)
            warmup = config['warmup_steps']
            scale = step / warmup if step <= warmup else max(0.1, (len(batch_plan) - step + 1) / max(1, len(batch_plan) - warmup))
            for group in optimizer.param_groups: group['lr'] = args.learning_rate * scale
            losses = []
            for index in inds:
                loss = assistant_loss(model, encoded_train[index], 'cuda:0', args.loss_chunk_size)
                value = float(loss.detach()); assert math.isfinite(value), f'Nonfinite loss at step {step}'
                (loss / len(inds)).backward(); losses.append(value); processed += 1
                del loss
            grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            assert math.isfinite(grad), 'Nonfinite gradient norm'
            optimizer.step(); mean_loss = sum(losses) / len(losses)
            if first_loss is None: first_loss = mean_loss
            record = {'step': step, 'epoch': epoch + 1, 'loss': mean_loss, 'gradient_norm': grad,
                      'learning_rate': optimizer.param_groups[0]['lr'], 'processed_examples': processed,
                      'elapsed_seconds': elapsed_before + time.monotonic() - start,
                      'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                      'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20}
            handle.write(json.dumps(record) + '\n'); handle.flush()
            if step == 1 or step % 10 == 0 or step == len(batch_plan): log('Training ' + json.dumps(record))
            if step % args.save_every == 0 or step == len(batch_plan): save_checkpoint(step)
    assert processed == len(encoded_train) * args.epochs
    changed = any(float(p.detach().abs().max()) > 0 for n, p in model.named_parameters() if 'lora_B' in n)
    assert changed, 'Adapter matrices did not update'
    model.save_pretrained(args.root / 'adapter', safe_serialization=True)
    tokenizer.save_pretrained(args.root / 'adapter')
    summary = {'fingerprint': config['fingerprint'], 'epochs': args.epochs,
               'optimizer_steps': len(batch_plan), 'micro_batches': processed,
               'all_training_examples_processed_each_epoch': True, 'excluded_or_truncated': 0,
               'first_step_loss': first_loss, 'last_step_loss': mean_loss,
               'seconds': elapsed_before + time.monotonic() - start,
               'trainable_parameters': sum(p.numel() for p in params), 'nonzero_lora_B_verified': changed,
               'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
               'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
               'memory_peak_scope': 'current process segment if resumed',
               'adapter_sha256': sha(args.root / 'adapter/adapter_model.safetensors')}
    savej(summary_path, summary)
    log('Full-data adapter exported; evaluation will reload the saved adapter.')


def read_progress(path):
    """Recover only an interrupted last JSONL line, keeping a byte-for-byte backup."""
    path = Path(path)
    if not path.exists(): return []
    raw = path.read_bytes(); lines = raw.splitlines(); rows = []
    for i, line in enumerate(lines):
        try: rows.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if i != len(lines) - 1: raise
            backup = path.with_name(path.name + '.interrupted_' + str(time.time_ns()))
            backup.write_bytes(raw); savejl(path, rows)
            log(f'Recovered interrupted last line; original saved to {backup.name}')
    if raw and not raw.endswith(b'\n') and len(rows) == len(lines):
        with path.open('ab') as f: f.write(b'\n')
    return rows


def generate(model, tokenizer, rows, name, tag, args, config, adapter_hash=None):
    import torch
    maximum = args.term_max_new_tokens if name == 'terms' else args.passage_max_new_tokens
    key = digest({'run': config['fingerprint'], 'tag': tag, 'adapter': adapter_hash, 'set': name})
    path = args.root / 'results' / f'{tag}_{name}.jsonl'
    existing = read_progress(path)
    assert len(existing) <= len(rows)
    for i, r in enumerate(existing):
        assert r['identity'] == key and r['sample_id'] == rows[i]['sample_id']
        assert r['input'] == rows[i]['input'] and r['reference'] == rows[i]['output'] and r['instruction'] == rows[i]['instruction']
    if len(existing) == len(rows): log(f'Reuse {path.name}: {len(rows)} items'); return
    model.eval(); model.config.use_cache = True
    model.gradient_checkpointing_disable()
    torch.cuda.reset_peak_memory_stats()
    log(f'Generate {tag}/{name}: {len(rows)} total, resume at {len(existing)}')
    eos = tokenizer.eos_token_id
    with path.open('a', encoding='utf-8') as handle, torch.inference_mode():
        for i in range(len(existing), len(rows)):
            row = rows[i]
            prompt = token_ids(tokenizer.apply_chat_template(
                [{'role': 'user', 'content': user_text(row)}], tokenize=True,
                add_generation_prompt=True, truncation=False))
            ids = torch.tensor([prompt], dtype=torch.long, device='cuda:0')
            torch.cuda.synchronize(); start = time.monotonic()
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=maximum,
                     do_sample=False, num_beams=1, repetition_penalty=1.05, use_cache=True,
                     pad_token_id=tokenizer.pad_token_id, eos_token_id=eos, logits_to_keep=1)
            torch.cuda.synchronize(); elapsed = time.monotonic() - start
            generated = output[0, len(prompt):].tolist()
            record = {'identity': key, 'index': i, 'sample_id': row['sample_id'],
                      'group_id': row['group_id'], 'material_type': row['material_type'],
                      'input': row['input'], 'reference': row['output'], 'instruction': row['instruction'],
                      'standard': row.get('standard'), 'prediction': tokenizer.decode(generated, skip_special_tokens=True),
                      'input_tokens': len(prompt), 'generated_tokens': len(generated), 'seconds': elapsed,
                      'max_new_tokens': maximum, 'hit_length_limit': len(generated) >= maximum and eos not in generated,
                      'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                      'reference_status': 'published_translation_OCR_pending_human_review' if name == 'passages' else 'frozen_standard_condition'}
            handle.write(json.dumps(record, ensure_ascii=False) + '\n'); handle.flush()
            if i == 0 or (i + 1) % 20 == 0 or i + 1 == len(rows):
                log(f'{tag}/{name} {i+1}/{len(rows)}; {len(generated)} tokens, {elapsed:.1f}s')
            del ids, output


def score_results(root):
    from sacrebleu.metrics import BLEU, CHRF, TER
    canonical = lambda s: re.sub(r'\s+', ' ', s).strip()
    termkey = lambda s: re.sub(r'[^a-z0-9\u3400-\u9fff]', '', s.casefold())
    config = json.loads((root / 'run_config.json').read_text(encoding='utf-8'))
    adapter_hash = sha(root / 'adapter/adapter_model.safetensors')
    summary = {}; comparisons = []
    passage_meta = {r['record_id']: r for r in readjl(root / 'data/passage_test_provenance.jsonl')}
    for name in ['terms', 'passages']:
        expected = readjl(root / 'data' / ('term_test.jsonl' if name == 'terms' else 'passages.jsonl'))
        pairs = {}
        for tag in ['base', 'finetuned']:
            rows = readjl(root / 'results' / f'{tag}_{name}.jsonl')
            assert len(rows) == len(expected), f'Incomplete {tag}/{name}; finish evaluation first'
            key = digest({'run': config['fingerprint'], 'tag': tag, 'adapter': adapter_hash if tag == 'finetuned' else None, 'set': name})
            assert all(r['identity'] == key and r['sample_id'] == e['sample_id'] and r['input'] == e['input'] and r['reference'] == e['output'] and r['instruction'] == e['instruction'] for r, e in zip(rows, expected))
            hyps = [canonical(r['prediction']) for r in rows]; refs = [canonical(r['reference']) for r in rows]
            definitions = {'BLEU': BLEU(tokenize='13a'), 'chrF++': CHRF(word_order=2), 'TER': TER(),
                           'BLEU_lowercase': BLEU(tokenize='13a', lowercase=True),
                           'chrF++_lowercase': CHRF(word_order=2, lowercase=True)}
            scores = {}
            for label, metric in definitions.items():
                value = metric.corpus_score(hyps, [refs])
                scores[label] = {'score': value.score, 'signature': str(metric.get_signature())}
            elapsed = sum(r['seconds'] for r in rows)
            scores.update({'n': len(rows), 'empty_outputs': sum(not h for h in hyps),
                           'length_limited': sum(r['hit_length_limit'] for r in rows),
                           'inference_seconds': elapsed,
                           'generation_tokens_per_second': sum(r['generated_tokens'] for r in rows) / max(elapsed, 1e-9)})
            if name == 'terms':
                scores['unique_concept_groups'] = len({r['group_id'] for r in rows})
                scores['single_reference_normalized_exact_match_percent'] = sum(termkey(h) == termkey(r) for h, r in zip(hyps, refs)) / len(rows) * 100
            summary[f'{tag}_{name}'] = scores; pairs[tag] = rows
        for a, b in zip(pairs['base'], pairs['finetuned']):
            meta = passage_meta.get(a['sample_id'], {})
            comparisons.append({'set': name, 'sample_id': a['sample_id'], 'group_id': a['group_id'],
                                'standard': a.get('standard'), 'book': meta.get('book_title', ''),
                                'source_pdf_pages': json.dumps(meta.get('source_pdf_locations', []), ensure_ascii=False),
                                'target_pdf_pages': json.dumps(meta.get('target_pdf_locations', []), ensure_ascii=False),
                                'source_zh': a['input'], 'reference_en': a['reference'],
                                'base_prediction': a['prediction'], 'finetuned_prediction': b['prediction'],
                                'base_length_limited': a['hit_length_limit'], 'finetuned_length_limited': b['hit_length_limit'],
                                'reference_status': a['reference_status'], 'expert_review': '', 'notes': ''})
    savej(root / 'results/metrics.json', summary)
    with (root / 'results/paired_translations.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0])); writer.writeheader(); writer.writerows(comparisons)
    log('Metrics saved separately for terms and passages.')


def make_report(root):
    scores = json.loads((root / 'results/metrics.json').read_text(encoding='utf-8'))
    config = json.loads((root / 'run_config.json').read_text(encoding='utf-8'))
    training = json.loads((root / 'results/training_summary.json').read_text(encoding='utf-8'))
    before, after = [json.loads((root / 'results' / (tag + '_validation_loss.json')).read_text(encoding='utf-8')) for tag in ['base', 'finetuned']]
    table = ['| 材料 | 模型 | 数量 | BLEU ↑ | chrF++ ↑ | TER ↓ | 触及生成上限 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for name, label in [('terms', '留出术语测试条件'), ('passages', '内经跨篇留出语段')]:
        for tag, model in [('base', '原始Hy-MT2'), ('finetuned', '术语+内经LoRA')]:
            s = scores[f'{tag}_{name}']
            table.append(f"| {label} | {model} | {s['n']} | {s['BLEU']['score']:.2f} | {s['chrF++']['score']:.2f} | {s['TER']['score']:.2f} | {s['length_limited']} |")
    lines = ['# Hy-MT2：全部术语与《黄帝内经》数据训练及评分', '',
             f"全部训练 {config['train_examples']} 条（术语15069、内经1446），全部验证 {config['validation_examples']} 条（术语1712、内经181）。包含超过1024 tokens的长段，未抽样、未截断。", '',
             f"训练 {training['epochs']} 轮、{training['optimizer_steps']} 次更新、{training['micro_batches']} 个微批次，训练耗时 {training['seconds']/60:.2f} 分钟。LoRA训练全部数据，不是更新基座全部参数。", '',
             f"最长训练上下文 {config['max_actual_train_tokens']} tokens，最长验证 {config['max_actual_validation_tokens']} tokens。只对答案计算损失，输出层按{config['loss_head_chunk_tokens']}个位置分块并使用梯度检查点；完整原文上下文和答案仍参与计算。", '',
             f"验证集答案token加权损失：{before['target_token_weighted_loss']:.4f} → {after['target_token_weighted_loss']:.4f}。按材料的验证损失见对应JSON。", '',
             *table, '',
             '分数来自同一冻结测试集和提示词；微调结果通过重新加载已导出的适配器生成。固定最终轮次，不按测试成绩挑选检查点。', '',
             'BLEU、chrF++越高表示与参考译文的表层相似度越高，TER越低越好。大小写敏感与忽略大小写的完整结果和签名均在metrics.json。术语精确匹配只是单参考字符串匹配，不是专家术语准确率。', '',
             '测试语段来自出版译本的OCR，未经完整人工校勘；结果作为流程实验，不能替代专业语义与文化准确性评价。术语测试含曾用过的历史条件，不能称为全新盲测。只衡量同一译者体系内的跨篇泛化。', '',
             '此处测试集和生成设置已不同于旧64术语/54文段试验，不能直接用两轮数字推断增益。推理时间也不是受控效率研究。若触及生成上限，逐项查看译文完整性。', '',
             '文件：adapter/适配器；checkpoints/latest.pt训练断点；results/paired_translations.csv译文与页码；results/metrics.json分数；logs/training.jsonl训练日志；data/manifest.json固定来源与权重哈希。', '',
             '重新执行相同启动命令可继续未完成的阶段。训练从最近保存的优化器更新继续，生成从已完成条目继续。检查点之前尚未保存的少量更新会重算。', '']
    (root / '全量内经训练与评分报告.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path); p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--model-path', required=True, type=Path)
    p.add_argument('--stage', choices=['all', 'prepare', 'train', 'evaluate', 'score', 'report'], default='all')
    p.add_argument('--seed', type=int, default=20261024); p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--rank', type=int, default=8); p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--max-length', type=int, default=8192); p.add_argument('--loss-chunk-size', type=int, default=128)
    p.add_argument('--learning-rate', type=float, default=1e-4); p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--term-max-new-tokens', type=int, default=128)
    p.add_argument('--passage-max-new-tokens', type=int, default=1024)
    args = p.parse_args()
    assert min(args.epochs, args.rank, args.accumulation, args.max_length, args.loss_chunk_size, args.save_every, args.term_max_new_tokens, args.passage_max_new_tokens) > 0
    sys.stdout.reconfigure(encoding='utf-8'); sys.stderr.reconfigure(encoding='utf-8')
    args.root = args.root.resolve(); args.dataset = args.dataset.resolve(); args.model_path = args.model_path.resolve()
    for folder in ['data', 'logs', 'results']: (args.root / folder).mkdir(parents=True, exist_ok=True)
    os.environ.update({'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_DISABLE_TELEMETRY': '1',
                       'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
    if args.stage == 'report': make_report(args.root); return
    if args.stage == 'score': score_results(args.root); make_report(args.root); return
    config, tokenizer, encoded, terms, passages = prepare(args)
    if args.stage == 'prepare':
        log('Preparation complete. No model weights loaded; training and generation have NOT started.'); return
    import torch
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError('This experiment needs a CUDA GPU.')
    if not torch.cuda.is_bf16_supported(): raise RuntimeError('This runner requires BF16 support.')
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    savej(args.root / 'environment.json', {'python': sys.version, 'platform': platform.platform(),
          'gpu': torch.cuda.get_device_name(0), 'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory,
          'torch_cuda': torch.version.cuda, 'packages': {m: importlib.metadata.version(m) for m in
          ['torch', 'transformers', 'peft', 'accelerate', 'safetensors', 'sacrebleu']}})
    model = None
    if args.stage in ['all', 'train'] and not (args.root / 'results/training_summary.json').exists():
        log('Load original base model for full-data training.')
        model = load_model(args)
        evaluate_loss(model, encoded['validation'], args.root, 'base', config['fingerprint'], args.loss_chunk_size)
        train(model, encoded['train'], tokenizer, args, config)
        del model; model = None; gc.collect(); torch.cuda.empty_cache()
    if args.stage == 'train':
        summary = json.loads((args.root / 'results/training_summary.json').read_text(encoding='utf-8'))
        assert summary['fingerprint'] == config['fingerprint']
        assert sha(args.root / 'adapter/adapter_model.safetensors') == summary['adapter_sha256']
        log('Training stage complete. Run --stage evaluate for full evaluation.'); return
    from peft import PeftModel
    training = json.loads((args.root / 'results/training_summary.json').read_text(encoding='utf-8'))
    assert training['fingerprint'] == config['fingerprint']
    adapter_hash = sha(args.root / 'adapter/adapter_model.safetensors')
    assert adapter_hash == training['adapter_sha256']
    log('Evaluate original base model on every frozen test condition.')
    model = load_model(args)
    evaluate_loss(model, encoded['validation'], args.root, 'base', config['fingerprint'], args.loss_chunk_size)
    generate(model, tokenizer, terms, 'terms', 'base', args, config)
    generate(model, tokenizer, passages, 'passages', 'base', args, config)
    model = PeftModel.from_pretrained(model, args.root / 'adapter', is_trainable=False)
    evaluate_loss(model, encoded['validation'], args.root, 'finetuned', config['fingerprint'], args.loss_chunk_size, adapter_hash)
    generate(model, tokenizer, terms, 'terms', 'finetuned', args, config, adapter_hash)
    generate(model, tokenizer, passages, 'passages', 'finetuned', args, config, adapter_hash)
    del model; gc.collect(); torch.cuda.empty_cache()
    score_results(args.root); make_report(args.root)
    log('All stages completed: full-data LoRA, full validation, full frozen test generation, scoring, report.')


if __name__ == '__main__':
    main()
