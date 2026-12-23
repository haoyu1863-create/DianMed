"""Reproduce full-parameter v6 training with matched task-loss weights."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "incoming"))
import v6_utils as u

PASSAGE = "classical_passage"
TERM = "term"
ARMS = (10, 30, 50, 70)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_inputs():
    manifest = read(HERE / "incoming/manifest.json")
    assert manifest["test_used"] is False
    for name, digest in manifest["input_sha256"].items():
        if u.sha(HERE / "incoming" / name) != digest:
            raise ValueError(f"Input SHA-256 mismatch: {name}")
    cfg = read(HERE / "incoming/reference_run.json")
    train = u.readjl(HERE / "incoming/train_encoded.jsonl")
    batch_plan = [row["indices"] for row in u.readjl(HERE / "incoming/batch_plan.jsonl")]
    dev = u.readjl(HERE / "incoming/passages_300.jsonl") + u.readjl(HERE / "incoming/terms_32.jsonl")
    assert len(batch_plan) == cfg["optimizer_steps"] == 3280
    assert len(train) == cfg["train_examples"] == 26238
    assert len({r["sample_id"] for r in train}) == len(train)
    assert sorted(x for batch in batch_plan for x in batch) == list(range(len(train)))
    assert max(len(e["ids"]) for e in train) == cfg["longest_train_tokens"] == 4779
    assert Counter(e["material_type"] for e in dev) == {PASSAGE: 300, TERM: 32}
    assert not {e["sample_id"] for e in train} & {e["sample_id"] for e in dev}
    assert all(e["split"] == "validation" and e["group_id"] for e in dev)
    assert all(0 < e["prompt_length"] < len(e["ids"]) and e["ids"][-1] == 120020 for e in train)
    return cfg, train, batch_plan, dev


def arm_config(base, percent):
    goal = percent / 100
    task_target = {TERM: 1.0 - goal, PASSAGE: goal}
    weights = {k: proportion * base["train_examples"] / base["train_by_material"][k]
               for k, proportion in task_target.items()}
    return {**base, "task_objective": task_target, "task_weights": weights}


def plan(base, train, batches, args):
    selected = [train[i] for batch in batches[:args.steps] for i in batch]
    counts = dict(Counter(row["material_type"] for row in selected))
    arms = {}
    for a in args.passage_weights:
        weights = arm_config(base, a)["task_weights"]
        nominal_window = {key: counts.get(key, 0) * weight for key, weight in weights.items()}
        arms[str(a)] = {"per_example_weights": weights,
                        "nominal_window_passage_fraction": nominal_window[PASSAGE] / sum(nominal_window.values())}
    return {
        "target_steps": args.steps,
        "schedule_horizon": len(batches),
        "seed": base["seed"],
        "examples_per_arm": len(selected),
        "examples_by_task": counts,
        "longest_example_in_plan": max(len(row["ids"]) for row in selected),
        "initial_weight_sha256": base["base_model_files"]["model.safetensors"],
        "input_manifest": u.sha(HERE / "incoming/manifest.json"),
        "validation": {PASSAGE: 300, TERM: 32},
        "arm_percent_passage": arms,
        "test_used": False,
    }


def verify_model(base, root, download):
    if download:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=base["model_id"], revision=base["base_revision"],
                          local_dir=root, allow_patterns=list(base["base_model_files"]))
    for filename, digest in base["base_model_files"].items():
        p = root / filename
        if not p.is_file() or u.sha(p) != digest:
            raise ValueError(f"Missing or mismatched pinned model file: {filename}. Use --download-model to stage the official revision.")


def state_metadata(root, plan_data, cfg, torch):
    protocol = {**plan_data, "task_objective": cfg["task_objective"], "task_weights": cfg["task_weights"],
                "base_revision": cfg["base_revision"], "torch_version": str(torch.__version__),
                "gpu": torch.cuda.get_device_name(0), "runner_sha256": u.sha(Path(__file__)),
                "kernel_sha256": u.sha(HERE / "run_fullft.py")}
    protocol["fingerprint"] = u.digest(protocol)
    path = root / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError(f"Existing run has a different protocol: {root}")
    if not path.exists():
        u.savej(path, protocol)
    return protocol


def check_room(torch, mode):
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA and BF16 are required for the original full-parameter optimizer.")
    actual = min(torch.cuda.mem_get_info()[0], torch.cuda.get_device_properties(0).total_memory) / 2**30
    needed = 33 if mode in ("preflight", "train", "all") else 6
    if actual < needed:
        raise RuntimeError(f"{actual:.1f} GiB CUDA memory free. This stage requires at least {needed} GiB free.")


def preflight(r, torch, out, cfg, train, batches):
    model, params, optimizer = r.load_training(HERE, cfg)
    first, second = (train[i] for i in batches[0][:2])
    r.update(model, params, optimizer, [first], cfg)
    if len(optimizer.state) != len(params):
        raise RuntimeError("The optimizer did not update every model parameter tensor.")
    longest = max(train, key=lambda e: len(e["ids"]))
    torch.cuda.reset_peak_memory_stats()
    stats = r.update(model, params, optimizer, [second, longest], cfg)
    u.savej(out / "preflight.json", {
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "longest_train_tokens": len(longest["ids"]),
        "optimizer_parameter_tensors": len(optimizer.state), "discarded_updates": 2, **stats, **r.peak(),
    })


def train_arm(r, torch, arm, cfg, protocol, train, batches, args):
    final = arm / f"model_step_{args.steps:04d}" / "COMPLETE"
    if final.exists():
        return
    occupied = (arm / "latest.pt").stat().st_size if (arm / "latest.pt").exists() else 0
    if args.save_every and shutil.disk_usage(arm).free + occupied < 49 * 2**30:
        raise RuntimeError("Insufficient free space for a safe resumable AdamW checkpoint.")
    r.status(arm, "loading", total_steps=args.steps)
    model, params, optimizer = r.load_training(HERE, cfg)
    tok = r.tokenizer(HERE / "model")
    assert tok.eos_token_id == 120020 and all(p.requires_grad for p in params)
    start, samples, elapsed = 0, 0, 0.0
    latest = arm / "latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        assert saved["fingerprint"] == protocol["fingerprint"], "Resume protocol mismatch"
        model.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        start, samples, elapsed = saved["step"], saved["samples"], saved["seconds"]
        assert samples == sum(len(b) for b in batches[:start])
        del saved
    log = arm / "training.jsonl"
    if log.exists():
        u.savejl(log, (row for row in u.read_progress(log) if row["step"] <= start))
    pause_request = arm / "pause.request"
    torch.cuda.reset_peak_memory_stats()
    with log.open("a", encoding="utf-8", buffering=1) as output:
        for step in range(start + 1, args.steps + 1):
            warmup = cfg["warmup_steps"]
            scale = (step / warmup if step <= warmup else
                     max(.1, (len(batches) - step + 1) / (len(batches) - warmup)))
            lr = cfg["learning_rate"] * scale
            for group in optimizer.param_groups:
                group["lr"] = lr
            indices = batches[step - 1]
            tick = time.monotonic()
            metrics = r.update(model, params, optimizer, [train[i] for i in indices], cfg)
            elapsed += time.monotonic() - tick
            samples += len(indices)
            record = {"step": step, "examples": samples, "lr": lr, "seconds": elapsed, **metrics, **r.peak()}
            output.write(json.dumps(record) + "\n")
            r.status(arm, "training", total_steps=args.steps, **record)
            if step == 1 or step % 20 == 0 or step == args.steps:
                u.log(f"{arm.name} {record}")
            if (args.save_every and step % args.save_every == 0) or pause_request.exists():
                r.save_checkpoint(arm, model, optimizer, protocol, step, samples, elapsed)
            if pause_request.exists():
                r.status(arm, "paused", total_steps=args.steps, **record)
                return
    r.export(arm, model, tok, args.steps)
    if latest.exists() and not args.keep_resume:
        latest.unlink()
    r.status(arm, "trained", total_steps=args.steps, optimizer_steps=args.steps, examples=samples,
             seconds=elapsed, **r.peak(), test_used=False)


def paired_intervals(dev, predictions, seed=20261207):
    """Cluster bootstrap chrF++ differences versus the 10% passage objective."""
    from collections import defaultdict
    import numpy as np
    from sacrebleu.metrics import CHRF

    if "10" not in predictions:
        return {}
    output = {}
    for task in (TERM, PASSAGE):
        rows = [r for r in dev if r["material_type"] == task]
        by_group = defaultdict(list)
        for i, row in enumerate(rows):
            by_group[row["group_id"]].append(i)
        groups = list(by_group.values())
        rng = np.random.default_rng(seed)
        draw = rng.integers(0, len(groups), size=(3000, len(groups)))
        reference = [" ".join(r["output"].split()) for r in rows]
        metric = CHRF(word_order=2)
        points, samples = {}, {}
        for arm, items in predictions.items():
            translation = [" ".join(items[row["sample_id"]].split()) for row in rows]
            stats = np.asarray(metric._extract_corpus_statistics(translation, [reference]), dtype=np.int64)
            points[arm] = metric._compute_score_from_stats(stats.sum(axis=0).tolist()).score
            collapsed = np.asarray([stats[g].sum(axis=0) for g in groups])
            samples[arm] = np.asarray([metric._compute_score_from_stats(s.tolist()).score
                                       for s in collapsed[draw].sum(axis=1)])
        output[task] = {"groups": len(groups), "replicates": 3000, "seed": seed, "contrasts": {}}
        for arm in predictions:
            if arm != "10":
                low, high = np.quantile(samples[arm] - samples["10"], [.025, .975])
                output[task]["contrasts"][f"{arm}-10"] = {"delta": points[arm] - points["10"],
                                                          "low": float(low), "high": float(high)}
    return output


def run(args):
    cfg, train, batches, dev = verify_inputs()
    if not 1 <= args.steps <= len(batches):
        raise ValueError("Steps must be within the original 3,280-update training plan.")
    if len(set(args.passage_weights)) != len(args.passage_weights):
        raise ValueError("An ablation arm appears more than once.")
    frozen = plan(cfg, train, batches, args)
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / "ablation_plan.json"
    if plan_path.exists() and read(plan_path) != frozen:
        raise ValueError(f"Output already contains a different plan: {plan_path}")
    u.savej(plan_path, frozen)
    u.log(str(frozen))
    if args.stage == "prepare":
        if args.download_model:
            verify_model(cfg, HERE / "model", True)
        return
    import gc
    import torch
    import run_fullft as r
    check_room(torch, args.stage)
    if args.stage != "evaluate":
        verify_model(cfg, HERE / "model", args.download_model)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = cfg["TF32"]
    if args.stage in ("preflight", "all"):
        preflight(r, torch, args.out, arm_config(cfg, args.passage_weights[0]), train, batches)
        gc.collect()
        torch.cuda.empty_cache()
        if args.stage == "preflight":
            return
    comparisons = {}
    predictions = {}
    for a in args.passage_weights:
        arm = args.out / f"passage_{a:02}"
        (arm / "results").mkdir(parents=True, exist_ok=True)
        settings = arm_config(cfg, a)
        protocol = state_metadata(arm, frozen, settings, torch)
        try:
            if args.stage in ("train", "all"):
                train_arm(r, torch, arm, settings, protocol, train, batches, args)
                gc.collect()
                torch.cuda.empty_cache()
                if (arm / "pause.request").exists():
                    return
            if args.stage in ("evaluate", "all"):
                comparisons[str(a)] = r.evaluate(arm, settings, protocol, dev, args.steps)
                records = u.read_progress(arm / f"results/fullft_{args.steps:04d}.jsonl")
                if [record["sample_id"] for record in records] != [row["sample_id"] for row in dev]:
                    raise ValueError("Validation predictions do not cover the frozen panel in order")
                predictions[str(a)] = {record["sample_id"]: record["prediction"] for record in records}
                r.status(arm, "complete", validation_examples=len(dev), test_used=False)
        except Exception as error:
            r.status(arm, "failed", error=str(error))
            raise
    if comparisons:
        u.savej(args.out / "comparison.json", {"plan": frozen, "scores": comparisons,
                                               "paired_chrf_intervals": paired_intervals(dev, predictions)})
        for arm, values in comparisons.items():
            p, t = values[PASSAGE], values[TERM]
            u.log(f"passage weight {arm}%: passages chrF++ {p['chrF++']['score']:.2f}, TER {p['TER']['score']:.2f}; "
                  f"terms chrF++ {t['chrF++']['score']:.2f}, TER {t['TER']['score']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "runs/task_weight_400")
    parser.add_argument("--stage", choices=("prepare", "preflight", "train", "evaluate", "all"), default="all")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--passage-weights", type=int, nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--keep-resume", action="store_true")
    parser.add_argument("--download-model", action="store_true")
    arguments = parser.parse_args()
    if arguments.save_every < 0:
        parser.error("--save-every must be nonnegative")
    run(arguments)
