"""Full-parameter Hy-MT2 v6 adaptation with resumable AdamW training."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import v6_utils as u
import v6_training_helpers as h


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def status(root, stage, **fields):
    u.savej(root / 'status.json', {'stage': stage, 'pid': os.getpid(),
            'updated': datetime.now(timezone.utc).isoformat(timespec='seconds'), **fields})


def prepare(root):
    inp = root / 'incoming'
    manifest = read(inp / 'manifest.json')
    for name, digest in manifest['input_sha256'].items():
        check(u.sha(inp / name) == digest, f'Transferred content differs: {name}')
    cfg = read(inp / 'reference_run.json')
    for name, digest in cfg['base_model_files'].items():
        check(u.sha(root / 'model' / name) == digest, f'Base model file differs: {name}')
    encoded = u.readjl(inp / 'train_encoded.jsonl')
    batches = [r['indices'] for r in u.readjl(inp / 'batch_plan.jsonl')]
    validation = u.readjl(inp / 'passages_300.jsonl') + u.readjl(inp / 'terms_32.jsonl')
    check(len(batches) == cfg['optimizer_steps'] == 3280, 'Unexpected number of optimizer updates')
    check(len(encoded) == cfg['train_examples'] == 26238, 'Unexpected training dataset size')
    check(sorted(i for batch in batches for i in batch) == list(range(len(encoded))), 'Expected one exposure of each training sample')
    check(max(len(e['ids']) for e in encoded) == cfg['longest_train_tokens'] == 4779, 'Unexpected maximum train length')
    check(Counter(r['material_type'] for r in validation) == {'classical_passage': 300, 'term': 32}, 'Unexpected fixed validation counts')
    check(all(r['split'] == 'validation' for r in validation), 'Unexpected validation split')
    check(not ({r['sample_id'] for r in validation} & {r['sample_id'] for r in encoded}), 'Train/validation overlap')
    protocol = {'data_sha256': u.sha(inp / 'manifest.json'), 'script_sha256': u.sha(Path(__file__)),
                'base_revision': cfg['base_revision'], 'train_rows': len(encoded), 'updates': len(batches),
                'task_objective': cfg['task_objective'], 'optimizer': 'fused AdamW with FP32 model and moments',
                'compute_dtype': 'BF16 autocast', 'learning_rate': cfg['learning_rate'],
                'training_sequence_max': 4779, 'loss_head_chunk_tokens': cfg['loss_head_chunk_tokens'],
                'test_used': False, 'torch': str(torch.__version__)}
    protocol['fingerprint'] = u.digest(protocol)
    path = root / 'protocol.json'
    if path.exists():
        check(read(path) == protocol, 'Protocol changed')
    else:
        u.savej(path, protocol)
    return cfg, protocol, encoded, batches, validation


def tokenizer(path):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_training(root, cfg):
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    model = AutoModelForCausalLM.from_pretrained(root / 'model', dtype=torch.float32, device_map={'': 'cuda:0'},
                    attn_implementation='sdpa', local_files_only=True, trust_remote_code=False)
    params = list(model.parameters())
    check(sum(p.numel() for p in params if p.requires_grad) == 1791080448, 'All 1,791,080,448 parameters must be trainable')
    check(model.get_input_embeddings().weight is model.get_output_embeddings().weight, 'Expected tied input/output weights')
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'], fused=True)
    return model, params, optimizer


def update(model, params, optimizer, rows, cfg):
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for e in rows:
        seed = h.row_seed(cfg['seed'], e['sample_id'])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        weight = cfg['task_weights'][e['material_type']]
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, cache_enabled=False):
            loss = u.assistant_loss(model, e, 'cuda:0', cfg['loss_head_chunk_tokens'])
        v = float(loss.detach())
        check(math.isfinite(v), f"Nonfinite loss for {e['sample_id']}")
        (loss * weight / len(rows)).backward()
        losses.append((v, v * weight))
    norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['max_grad_norm'], foreach=False))
    check(math.isfinite(norm), 'Nonfinite gradient norm')
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return {'mean_CE': sum(v for v, _ in losses) / len(rows),
            'weighted_CE': sum(w for _, w in losses) / len(rows), 'gradient_norm': norm}


def peak():
    return {'peak_allocated_mib': round(torch.cuda.max_memory_allocated() / 2**20, 1),
            'peak_reserved_mib': round(torch.cuda.max_memory_reserved() / 2**20, 1)}


def preflight(root, cfg, protocol, encoded, batches):
    path = root / 'results/preflight.json'
    if path.exists():
        check(read(path)['fingerprint'] == protocol['fingerprint'], 'Preflight protocol differs')
        return
    status(root, 'preflight_loading')
    model, params, optimizer = load_training(root, cfg)
    update(model, params, optimizer, [encoded[batches[0][0]]], cfg)
    check(len(optimizer.state) == len(params), 'Optimizer did not allocate state for all parameters')
    longest = max(encoded, key=lambda e: len(e['ids']))
    # A second microbatch in this update sees the accumulated gradients and existing AdamW states.
    torch.cuda.reset_peak_memory_stats()
    status(root, 'preflight_longest', sequence_tokens=len(longest['ids']))
    start = time.monotonic()
    metrics = update(model, params, optimizer, [encoded[batches[0][1]], longest], cfg)
    u.savej(path, {'fingerprint': protocol['fingerprint'], 'gpu': torch.cuda.get_device_name(),
            'physical_memory_mib': round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1),
            'sequence_tokens': len(longest['ids']), 'weights_updated_for_preflight_only': True,
            'seconds': time.monotonic() - start, **metrics, **peak()})
    del model, params, optimizer
    gc.collect()
    torch.cuda.empty_cache()


def save_checkpoint(root, model, optimizer, protocol, step, samples, seconds):
    latest = root / 'latest.pt'
    tmp = root / 'latest.inprogress.pt'
    # FP32 weights and AdamW's two FP32 moments; check headroom before replacing the last checkpoint.
    need = 1791080448 * 12 + 256 * 2**20
    check(shutil.disk_usage(root).free >= need, 'Insufficient disk to save a resumable checkpoint')
    torch.save({'fingerprint': protocol['fingerprint'], 'step': step, 'samples': samples, 'seconds': seconds,
                'weights': model.state_dict(), 'optimizer': optimizer.state_dict()}, tmp)
    tmp.replace(latest)


def export(root, model, tok, step):
    dest = root / f'model_step_{step:04d}'
    if (dest / 'COMPLETE').exists():
        return
    states = {}
    converted = {}
    for key, p in model.state_dict().items():
        pointer = p.data_ptr()
        if pointer not in converted:
            converted[pointer] = p.to(device='cpu', dtype=torch.bfloat16 if p.is_floating_point() else p.dtype)
        states[key] = converted[pointer]
    model.save_pretrained(dest, state_dict=states, safe_serialization=True, max_shard_size='5GB')
    tok.save_pretrained(dest)
    (dest / 'COMPLETE').touch()


def train(root, cfg, protocol, encoded, batches):
    report = root / 'results/training_summary.json'
    if report.exists():
        check(read(report)['fingerprint'] == protocol['fingerprint'], 'Training summary protocol differs')
        return True
    status(root, 'loading_for_training', total_steps=len(batches))
    model, params, optimizer = load_training(root, cfg)
    tok = tokenizer(root / 'model')
    check(all(e['ids'][-1] == tok.eos_token_id for e in encoded), 'Unexpected answer boundary')
    start_step, samples, seconds = 0, 0, 0.
    latest = root / 'latest.pt'
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True, mmap=True)
        check(saved['fingerprint'] == protocol['fingerprint'], 'Resume checkpoint protocol differs')
        model.load_state_dict(saved['weights'])
        optimizer.load_state_dict(saved['optimizer'])
        start_step, samples, seconds = saved['step'], saved['samples'], saved['seconds']
        del saved
        check(samples == sum(map(len, batches[:start_step])), 'Resume sample count differs')
    log = root / 'logs/training.jsonl'
    if log.exists():
        u.savejl(log, [r for r in u.read_progress(log) if r['step'] <= start_step])
    if start_step == 400:
        export(root, model, tok, 400)
    torch.cuda.reset_peak_memory_stats()
    with log.open('a', encoding='utf-8', buffering=1) as f:
        for i in range(start_step, len(batches)):
            step = i + 1
            warmup = cfg['warmup_steps']
            scale = step / warmup if step <= warmup else max(.1, (len(batches)-step+1) / (len(batches)-warmup))
            for group in optimizer.param_groups:
                group['lr'] = cfg['learning_rate'] * scale
            started = time.monotonic()
            metrics = update(model, params, optimizer, [encoded[j] for j in batches[i]], cfg)
            seconds += time.monotonic() - started
            samples += len(batches[i])
            record = {'step': step, 'processed_examples': samples, 'learning_rate': optimizer.param_groups[0]['lr'],
                      'training_seconds': seconds, **metrics, **peak()}
            f.write(json.dumps(record) + '\n')
            status(root, 'training', completed_steps=step, total_steps=len(batches), processed_examples=samples,
                   total_examples=len(encoded), training_seconds=round(seconds, 1), **peak())
            if step == 1 or step % 20 == 0:
                u.log(json.dumps(record))
            pause = (root / 'pause.request').exists()
            if step in (5, len(batches)) or step % 400 == 0 or pause:
                status(root, 'saving', completed_steps=step, total_steps=len(batches), processed_examples=samples)
                save_checkpoint(root, model, optimizer, protocol, step, samples, seconds)
            if step == 400:
                export(root, model, tok, 400)
            if pause:
                status(root, 'paused', completed_steps=step, total_steps=len(batches), processed_examples=samples)
                return False
    check(samples == len(encoded), 'Full training sample count differs')
    export(root, model, tok, len(batches))
    u.savej(report, {'fingerprint': protocol['fingerprint'], 'optimizer_steps': len(batches),
                     'processed_examples': samples, 'training_seconds': seconds, **peak(), 'test_used': False})
    return True


def evaluate(root, cfg, protocol, validation, step):
    pred_path = root / f'results/fullft_{step:04d}.jsonl'
    score_path = root / f'results/fullft_{step:04d}.metrics.json'
    if score_path.exists():
        cached = read(score_path)
        check(cached['predictions_sha256'] == u.sha(pred_path), 'Validation file differs')
        return cached
    existing = u.read_progress(pred_path)
    check([p['sample_id'] for p in existing] == [r['sample_id'] for r in validation[:len(existing)]], 'Evaluation order differs')
    path = root / f'model_step_{step:04d}'
    check((path / 'COMPLETE').exists(), 'Model export is incomplete')
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
             attn_implementation='sdpa', local_files_only=True, trust_remote_code=False).eval()
    tok = tokenizer(path)
    with torch.inference_mode(), pred_path.open('a', encoding='utf-8', buffering=1) as f:
        for row in validation[len(existing):]:
            passage = row['material_type'] == 'classical_passage'
            cap = cfg['validation_passage_max_new_tokens'] if passage else cfg['term_max_new_tokens']
            ids = tok.apply_chat_template([{'role': 'user', 'content': u.user_text(row)}], tokenize=True,
                      add_generation_prompt=True, truncation=False)
            prompt = torch.tensor([u.token_ids(ids)], device='cuda:0')
            sequence = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                       max_new_tokens=cap, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                       logits_to_keep=1, use_cache=True, **cfg['generation'])
            tokens = sequence[0, prompt.shape[1]:].tolist()
            prediction = tok.decode(tokens, skip_special_tokens=True)
            rec = {'sample_id': row['sample_id'], 'source_collection': row['source_collection'],
                   'material_type': row['material_type'], 'reference': row['output'], 'prediction': prediction,
                   'hit_length_limit': len(tokens) >= cap and tok.eos_token_id not in tokens,
                   'repeat': h.repeat_detail(prediction)}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            existing.append(rec)
            status(root, 'validation', checkpoint_step=step, completed=len(existing), total=len(validation))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    status(root, 'scoring', checkpoint_step=step, completed=len(existing), total=len(validation))
    metrics = {**h.score_grouped(existing), 'fingerprint': protocol['fingerprint'],
               'predictions_sha256': u.sha(pred_path)}
    u.savej(score_path, metrics)
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    root = args.root.resolve()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    try:
        status(root, 'verifying_inputs')
        cfg, protocol, encoded, batches, validation = prepare(root)
        check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 CUDA is required')
        torch.set_num_threads(8)
        torch.backends.cuda.matmul.allow_tf32 = cfg['TF32']
        preflight(root, cfg, protocol, encoded, batches)
        if not train(root, cfg, protocol, encoded, batches):
            return
        comparison = {'Base': read(root / 'incoming/base.metrics.json'),
                      'LoRA 10% step 400': read(root / 'incoming/s10_0400.metrics.json'),
                      'LoRA 10% step 3280': read(root / 'incoming/s10_3280.metrics.json'),
                      'LoRA 50% step 400': read(root / 'incoming/s50_0400.metrics.json')}
        for step in [400, len(batches)]:
            comparison[f'Full FT step {step}'] = evaluate(root, cfg, protocol, validation, step)
        u.savej(root / 'results/comparison.json', {'fingerprint': protocol['fingerprint'], 'validation_only': True,
                 'test_used': False, 'metrics': comparison})
        title = '|Model|Passages|BLEU ↑|chrF++ ↑|Macro chrF++ ↑|TER ↓|Hit limit|Severe repetition|'
        lines = ['# Hy-MT2 v6 full-parameter fine-tuning', '', title, '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name, score in comparison.items():
            p = score['classical_passage']
            lines.append(f"|{name}|{p['n']}|{p['BLEU']['score']:.2f}|{p['chrF++']['score']:.2f}|"
                         f"{score['classical_source_macro_chrF']:.2f}|{p['TER']['score']:.2f}|{p['caps']}|{p['severe_repetition_risks']}|")
        (root / 'results/report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        status(root, 'complete', completed_steps=len(batches), processed_examples=len(encoded), validation_passages=300, test_used=False)
    except BaseException as exc:
        status(root, 'failed', error=str(exc), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
