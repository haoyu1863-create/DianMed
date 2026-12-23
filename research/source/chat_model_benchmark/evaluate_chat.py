"""Prepare prompts, collect chat replies, and score paired TCM translations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import sys


HERE = Path(__file__).resolve().parent
PROJECT = Path("D:/中国传统文化与中医")
DEFAULT_DATASET = PROJECT / "datasets/processed/tcm_v6_simplified_20261117"
DEFAULT_MODEL = PROJECT / "experiments/hy_mt2_fullft_v6_followup"
SEED = 20261121
PASSAGES = {
    "bencao_ii": 5, "bencao_iii": 10, "bencao_iv": 10, "bencao_v": 10,
    "bencao_viii": 11, "bencao_ix": 11, "nanjing": 5,
    "neijing_lingshu": 15, "neijing_suwen": 15, "shanghan": 8,
}
STANDARDS = ("PMPH", "WFCMS", "WHO2007", "WHO2022")
KINDS = ("classical_passage", "term")
LIMITS = {"classical_passage": 2304, "term": 128}
DECODE = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.05}
PROMPT = """请完成以下中医英译任务。每条单独处理，按该条 instruction 翻译 source。
只使用题目给出的内容和你已有的知识。请勿调用搜索、词典、翻译工具或其他外部工具。
保持原文信息完整，译文中不要附加解释、分析、注脚、参考文献或原文复述。
最终答复只返回一个 JSON 数组，按输入顺序为每条返回一个对象。
每个对象必须恰好有 "id" 和 "translation" 两个字段。id 原样保留，translation 是英文译文字符串。
如果确实不能作答，translation 写为 ""，同时仍保留该 id。不要跳过任何一项。
不要输出 Markdown、代码围栏或 JSON 数组之外的文字。需要换行时在 JSON 字符串内使用转义。

待翻译条目：
"""


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_lines(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def unique_rows(rows, field):
    index = {row[field]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Value repeated in {field}")
    return index


def dataset_rows(dataset, split):
    source_manifest = dataset / "manifest.json"
    recorded = {entry["file"]: entry["sha256"] for entry in read_json(source_manifest)["files"]}
    name = f"{split}_provenance.jsonl"
    if digest_file(dataset / name) != recorded[name]:
        raise ValueError(f"{name} differs from the v6 dataset manifest")
    rows = read_lines(dataset / name)
    if any(row["split"] != split or row["material_type"] not in KINDS for row in rows):
        raise ValueError(f"Unexpected split or task in {name}")
    unique_rows(rows, "sample_id")
    return rows, recorded[name], digest_file(source_manifest)


def check_heldout(dataset, rows):
    held_ids = {row["sample_id"] for row in rows}
    held_groups = {row["group_id"] for row in rows}
    for split in ("train", "validation"):
        others, _, _ = dataset_rows(dataset, split)
        if any(row["sample_id"] in held_ids or row["group_id"] in held_groups for row in others):
            raise ValueError(f"Test data overlaps {split} by ID or group")


def choose_diverse(pool, count, rng, groups):
    choices = sorted(pool, key=lambda row: row["sample_id"])
    rng.shuffle(choices)
    picked, extras = [], []
    for row in choices:
        if len(picked) == count:
            break
        group = row["group_id"]
        if group in groups:
            extras.append(row)
        else:
            picked.append(row)
            groups.add(group)
    picked.extend(extras[:count - len(picked)])
    if len(picked) != count:
        raise ValueError("Insufficient samples in a predefined stratum")
    return picked


def choose_rows(rows, profile):
    if profile == "full":
        return sorted(rows, key=lambda row: (row["material_type"], row["sample_id"]))
    rng = random.Random(SEED)
    pools = defaultdict(list)
    for row in rows:
        if row["material_type"] == "classical_passage":
            pools[row["source_collection"]].append(row)
        elif row.get("term_seen_in_training_passage") is False:
            pools[row["standard"]].append(row)
    sources = PASSAGES if profile == "chat" else {
        "neijing_suwen": 1, "neijing_lingshu": 1, "shanghan": 1,
    }
    passages, terms = [], []
    groups = set()
    for source, count in sorted(sources.items()):
        ordered = sorted(pools[source], key=lambda row: (len(row["input"]), row["sample_id"]))
        # Stratify source lengths within each collection. Prefer different groups.
        edges = (0, len(ordered) // 3, 2 * len(ordered) // 3, len(ordered))
        for index in range(3):
            k = count // 3 + (index < count % 3)
            if k:
                passages.extend(choose_diverse(ordered[edges[index]:edges[index + 1]], k, rng, groups))
    groups = set()
    for standard in STANDARDS:
        terms.extend(choose_diverse(pools[standard], 8 if profile == "chat" else 1, rng, groups))
    rng.shuffle(passages)
    rng.shuffle(terms)
    return passages + terms


def make_batches(items, one_per_chat):
    current, size, material = [], 0, None
    for item in items:
        kind = item["material_type"]
        max_items = 1 if one_per_chat else (4 if kind == "classical_passage" else 8)
        length = len(item["source"])
        if current and (kind != material or len(current) >= max_items or size + length > 900):
            yield current
            current, size = [], 0
        current.append(item)
        material = kind
        size += length
    if current:
        yield current


def prompt_text(items):
    public = [{key: row[key] for key in ("id", "instruction", "source")} for row in items]
    return PROMPT + json_text(public)


def fingerprint(data):
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return digest_bytes(encoded.encode("utf-8"))


def prepare(args):
    split = "validation" if args.profile == "pilot" else "test"
    dataset = args.dataset.resolve()
    rows, sha, source_manifest = dataset_rows(dataset, split)
    if split == "test":
        check_heldout(dataset, rows)
    selected = choose_rows(rows, args.profile)
    items = [
        {"id": f"Q{n:04d}", "sample_id": row["sample_id"], "material_type": row["material_type"],
         "instruction": row["instruction"], "source": row["input"]}
        for n, row in enumerate(selected, 1)
    ]
    files = {}
    batches = {}
    for n, batch in enumerate(make_batches(items, args.one_per_chat), 1):
        batch_id = f"B{n:04d}"
        prompt = prompt_text(batch)
        files[batch_id] = prompt
        batches[batch_id] = {"ids": [row["id"] for row in batch], "sha256": digest_bytes(prompt.encode("utf-8"))}
    cohort = {
        "dataset": str(dataset), "source_manifest_sha256": source_manifest, "source_split_sha256": sha,
        "split": split, "profile": args.profile, "seed": SEED, "one_per_chat": args.one_per_chat,
        "items": {row["id"]: row["sample_id"] for row in items}, "batches": batches,
        "counts": dict(Counter(row["material_type"] for row in selected)),
        "passage_sources": dict(Counter(row["source_collection"] for row in selected if row["material_type"] == KINDS[0])),
        "term_standards": dict(Counter(row["standard"] for row in selected if row["material_type"] == "term")),
    }
    cohort["pack_id"] = fingerprint(cohort)
    manifest = args.pack / "manifest.json"
    if manifest.exists() and read_json(manifest) != cohort:
        raise ValueError("That pack already contains a different frozen evaluation. Use a new path.")
    for batch_id, content in files.items():
        path = args.pack / "prompts" / f"{batch_id}.txt"
        if not path.exists():
            atomic_write(path, content)
        elif digest_file(path) != batches[batch_id]["sha256"]:
            raise ValueError(f"Prompt content changed in {path}")
    atomic_write(manifest, json_text(cohort))
    print(json.dumps({"pack": str(args.pack.resolve()), "split": split, "counts": cohort["counts"],
                      "batches": len(batches), "pack_id": cohort["pack_id"]}, ensure_ascii=False))


def read_cohort(pack):
    cohort = read_json(pack / "manifest.json")
    payload = {key: value for key, value in cohort.items() if key != "pack_id"}
    if fingerprint(payload) != cohort["pack_id"]:
        raise ValueError("Evaluation manifest fingerprint changed")
    batch_ids = [qid for batch in cohort["batches"].values() for qid in batch["ids"]]
    if batch_ids != list(cohort["items"]):
        raise ValueError("Evaluation batches and ordered IDs differ")
    for batch, info in cohort["batches"].items():
        path = pack / "prompts" / f"{batch}.txt"
        if digest_file(path) != info["sha256"]:
            raise ValueError(f"Original prompt changed in {path}")
    return cohort


def get_rows(cohort, override=None):
    dataset = override or Path(cohort["dataset"])
    rows, sha, manifest = dataset_rows(dataset, cohort["split"])
    if sha != cohort["source_split_sha256"] or manifest != cohort["source_manifest_sha256"]:
        raise ValueError("Reference dataset differs from the frozen evaluation")
    index = unique_rows(rows, "sample_id")
    return {qid: index[source_id] for qid, source_id in cohort["items"].items()}


def no_duplicate_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object field")
    return result


def parse_reply(raw, ids, batch):
    body = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?[^\S\n]*\n(.*)\n```", body, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        body = fenced.group(1)
    try:
        data = json.loads(body, object_pairs_hook=no_duplicate_keys)
    except ValueError as exc:
        raise ValueError(f"{batch}: expected a complete JSON array ({exc})") from exc
    if not isinstance(data, list):
        raise ValueError(f"{batch}: JSON must be an array")
    result = {}
    for row in data:
        if (not isinstance(row, dict) or set(row) != {"id", "translation"}
                or not isinstance(row["id"], str) or not isinstance(row["translation"], str)):
            raise ValueError(f"{batch}: each entry needs string fields id and translation")
        if row["id"] in result:
            raise ValueError(f"{batch}: repeated ID {row['id']}")
        result[row["id"]] = row["translation"]
    if set(result) != set(ids):
        raise ValueError(f"{batch}: missing IDs {sorted(set(ids) - set(result))}, "
                         f"unexpected IDs {sorted(set(result) - set(ids))}")
    return [{"id": qid, "prediction": result[qid], "hit_length_limit": None} for qid in ids]


def model_tag(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,49}", name):
        raise argparse.ArgumentTypeError("Model tag must contain lowercase ASCII letters, digits, _ or -")
    if re.fullmatch(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])", name):
        raise argparse.ArgumentTypeError("Model tag is a reserved Windows filename")
    return name


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def write_run(folder, identity, predictions):
    payload = jsonl(predictions)
    path = folder / "predictions.jsonl"
    info = {**identity, "predictions_sha256": digest_bytes(payload.encode("utf-8"))}
    if (folder / "run.json").exists():
        old = read_json(folder / "run.json")
        if {key: value for key, value in old.items() if key != "registered_at"} != info:
            raise ValueError(f"Run {folder.name} already exists with different outputs or metadata. Use a new tag.")
    atomic_write(path, payload)
    atomic_write(folder / "run.json", json_text({**info, "registered_at": now()}))


def collect_batched(cohort, folder):
    predictions, hashes, errors = [], {}, []
    for batch, info in cohort["batches"].items():
        file = folder / f"{batch}.txt"
        try:
            predictions.extend(parse_reply(file.read_text(encoding="utf-8-sig"), info["ids"], batch))
            hashes[batch] = digest_file(file)
        except FileNotFoundError:
            errors.append(f"{batch}: missing {file}")
        except (ValueError, UnicodeError) as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError(f"{len(errors)} reply batches need attention:\n" + "\n".join(errors))
    return predictions, {"reply_sha256_by_batch": hashes}


def collect(args):
    cohort = read_cohort(args.pack)
    if args.reply_file is None:
        folder = args.replies or args.pack / "replies" / args.model
        predictions, hashes = collect_batched(cohort, folder)
    else:
        raw = args.reply_file.read_text(encoding="utf-8-sig")
        predictions = parse_reply(raw, cohort["items"], args.reply_file.name)
        hashes = {"reply_sha256": digest_file(args.reply_file)}
    identity = {"pack_id": cohort["pack_id"], "method": "manual_chat", "model": args.model,
                "model_label": args.model_label, "mode": args.mode, "chat_date": args.chat_date,
                **hashes}
    write_run(args.pack / "runs" / args.model, identity, predictions)
    print(f"{args.model}: registered {len(predictions)} predictions")


def load_archive_module(model_root):
    path = model_root / "reproducibility" / "infer.py"
    spec = importlib.util.spec_from_file_location("archived_hy_mt_inference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def infer_one(model, tokenizer, row, qid, device):
    import torch

    messages = [{"role": "user", "content": row["instruction"] + "\n\n" + row["input"]}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(device)
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    limit = LIMITS[row["material_type"]]
    with torch.inference_mode():
        output = model.generate(**prompt, **DECODE, max_new_tokens=limit, use_cache=True,
                                eos_token_id=eos, pad_token_id=pad, logits_to_keep=1)
    tail = output[0, prompt["input_ids"].shape[1]:].tolist()
    return {"id": qid, "prediction": tokenizer.decode(tail, skip_special_tokens=True),
            "hit_length_limit": len(tail) >= limit and eos not in tail, "generated_tokens": len(tail)}


def check_predictions(rows, ids):
    if [row["id"] for row in rows] != list(ids):
        raise ValueError("Prediction IDs are missing, repeated, or out of manifest order")
    if any(not isinstance(row["prediction"], str) for row in rows):
        raise ValueError("Prediction text must be a string")


def translate_local(args):
    import torch

    cohort = read_cohort(args.pack)
    rows = get_rows(cohort, args.dataset)
    model_root = args.model_root.resolve()
    saved = read_json(model_root / "candidates.json")
    candidate = saved["candidates"][args.candidate]
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    identity = {"pack_id": cohort["pack_id"], "method": "local_single_item", "model": args.model,
                "model_label": f"Hy-MT2-1.8B / {args.candidate}", "candidate": args.candidate,
                "base_sha256": saved["base_weights_sha256"], "adapter_sha256": candidate.get("weights_sha256"),
                "device": device, "torch_version": str(torch.__version__), "decode": DECODE, "limits": LIMITS}
    folder = args.pack / "runs" / args.model
    progress = folder / "progress"
    identity_file = progress / "identity.json"
    if (folder / "run.json").exists() and not identity_file.exists():
        raise ValueError(f"{args.model} already belongs to a different run")
    if identity_file.exists() and read_json(identity_file) != identity:
        raise ValueError("Local run configuration changed. Use a new model tag.")
    atomic_write(identity_file, json_text(identity))
    model = tokenizer = None
    predictions = []
    for n, (batch, info) in enumerate(cohort["batches"].items(), 1):
        path = progress / f"{batch}.json"
        if path.exists():
            chunk = read_json(path)
        else:
            if model is None:
                loader = load_archive_module(model_root)
                model, tokenizer = loader.load_candidate(model_root, args.candidate, device)
            chunk = [infer_one(model, tokenizer, rows[qid], qid, device) for qid in info["ids"]]
            atomic_write(path, json_text(chunk))
            print(f"{args.model} {n}/{len(cohort['batches'])}: {batch}", flush=True)
        check_predictions(chunk, info["ids"])
        predictions.extend(chunk)
    write_run(folder, identity, predictions)
    print(f"{args.model}: registered {len(predictions)} predictions")


def local_metrics(model_root):
    helpers = model_root / "reproducibility" / "incoming"
    sys.path.insert(0, str(helpers))
    from v6_training_helpers import repeat_detail, score_rows
    return repeat_detail, score_rows


def score_scope(rows, score_rows):
    result = score_rows([{**row, "hit_length_limit": bool(row["hit_length_limit"])} for row in rows])
    if any(row["hit_length_limit"] is None for row in rows):
        result["caps"] = None
    result["loop_flags"] = sum(
        row["repeat"]["severe_repetition_risk"] or (
            row["repeat"]["maximum_8gram_count"] >= 16 and row["repeat"]["excess_8gram_fraction"] >= .75)
        for row in rows
    )
    return result


def render_summary(report):
    text = [
        f"# 古籍中译英对照 · {report['split']} / {report['profile']}",
        "", f"评测包 SHA-256 指纹为 `{report['pack_id']}`。",
        "循环为基于重复阈值的自动标记。聊天端的生成上限记为未知。语段与术语分开计算语料级指标。",
        "",
        "| 模型记录 | 材料 | n | BLEU ↑ | chrF++ ↑ | TER ↓ | 空译文 | 循环标记 | 触顶 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, run in report["models"].items():
        for kind, metrics in run["scores"].items():
            name = run["model_label"].replace("|", "\\|").replace("\n", " ")
            values = [f"{metrics[m]['score']:.2f}" for m in ("BLEU", "chrF++", "TER")]
            caps = "未知" if metrics["caps"] is None else str(metrics["caps"])
            cells = [f"{name} (`{tag}`)", "语段" if kind == KINDS[0] else "术语", str(metrics["n"]),
                     *values, str(metrics["empty"]), str(metrics["loop_flags"]), caps]
            text.append("| " + " | ".join(cells) + " |")
    return "\n".join(text) + "\n"


def score(args):
    cohort = read_cohort(args.pack)
    rows = get_rows(cohort, args.dataset)
    repeat_detail, score_rows = local_metrics(args.model_root)
    aligned = {qid: {"id": qid, "sample_id": row["sample_id"], "material_type": row["material_type"],
                     "source_collection": row["source_collection"], "source": row["input"],
                     "reference": row["output"], "predictions": {}}
               for qid, row in rows.items()}
    report = {"pack_id": cohort["pack_id"], "split": cohort["split"], "profile": cohort["profile"], "models": {}}
    requested = {}
    for tag in dict.fromkeys(args.models):
        folder = args.pack / "runs" / tag
        info = read_json(folder / "run.json")
        file = folder / "predictions.jsonl"
        if info["pack_id"] != cohort["pack_id"] or info["model"] != tag or digest_file(file) != info["predictions_sha256"]:
            raise ValueError(f"Predictions for {tag} differ from the registered run or evaluation pack")
        predictions = read_lines(file)
        check_predictions(predictions, rows)
        requested[tag] = (info, predictions)
    for tag, (info, predictions) in requested.items():
        contexts = defaultdict(list)
        for prediction in predictions:
            pair = aligned[prediction["id"]]
            detail = repeat_detail(prediction["prediction"])
            aligned_prediction = {**prediction, "repeat": detail}
            pair["predictions"][tag] = aligned_prediction
            contexts[pair["material_type"]].append({**aligned_prediction, "reference": pair["reference"]})
        report["models"][tag] = {**info, "scores": {kind: score_scope(contexts[kind], score_rows) for kind in KINDS}}
        print(f"{tag}: scored {len(predictions)} predictions", flush=True)
    output = args.output or args.pack / "scores"
    atomic_write(output / "metrics.json", json_text(report))
    atomic_write(output / "comparison.md", render_summary(report))
    atomic_write(output / "aligned_translations.local.jsonl", jsonl(aligned.values()))
    print(str((output / "comparison.md").resolve()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--profile", choices=("chat", "pilot", "full"), default="chat")
    p.add_argument("--one-per-chat", action="store_true")
    p.set_defaults(action=prepare)
    c = sub.add_parser("collect")
    c.add_argument("--model", type=model_tag, required=True)
    c.add_argument("--model-label", required=True)
    c.add_argument("--mode", required=True, help="The conversation mode as shown in the UI")
    c.add_argument("--chat-date", required=True, help="The date the replies were generated")
    reply_source = c.add_mutually_exclusive_group()
    reply_source.add_argument("--replies", type=Path, help="Batch reply directory. Default: PACK/replies/MODEL")
    reply_source.add_argument("--reply-file", type=Path, help="One UTF-8 JSON reply for the complete pack")
    c.set_defaults(action=collect)
    t = sub.add_parser("translate-local")
    t.add_argument("--model", type=model_tag, default="hy_mt2_focused")
    t.add_argument("--candidate", default="focused")
    t.add_argument("--device")
    t.set_defaults(action=translate_local)
    s = sub.add_parser("score")
    s.add_argument("--models", type=model_tag, nargs="+", required=True)
    s.add_argument("--output", type=Path, help="Comparison output directory. Default: PACK/scores")
    s.set_defaults(action=score)
    for cmd in (p, c, t, s):
        cmd.add_argument("--pack", type=Path, required=True)
    for cmd in (t, s):
        cmd.add_argument("--dataset", type=Path, help="Relocated copy of the same dataset")
        cmd.add_argument("--model-root", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        args.action(args)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
