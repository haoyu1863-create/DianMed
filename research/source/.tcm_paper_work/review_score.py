"""Freeze an expanded terminology panel and score paired held-out predictions."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
import random
import sys
import unicodedata

import numpy as np
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF, TER

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "chat_model_benchmark"))
import evaluate_chat as bench

SEED = 20261207
CHECKPOINTS = ("base", "fullft", "focused")
BOOTSTRAPS = 3000


def expanded(output):
    pack = bench.HERE / "test_chat"
    cohort = bench.read_cohort(pack)
    excluded = {r["group_id"] for r in bench.get_rows(cohort).values()}
    records, split_hash, _ = bench.dataset_rows(bench.DEFAULT_DATASET, "test")
    pools = defaultdict(list)
    for row in records:
        if (row["material_type"] == "term" and row["term_seen_in_training_passage"] is False
                and row["group_id"] not in excluded):
            pools[row["standard"]].append(row)
    rng = random.Random(SEED)
    samples = []
    used = set(excluded)
    for standard in sorted(bench.STANDARDS, key=lambda key: (len(pools[key]), key)):
        eligible = sorted(pools[standard], key=lambda row: row["sample_id"])
        rng.shuffle(eligible)
        allocated = 0
        for row in eligible:
            if row["group_id"] in used:
                continue
            samples.append(row)
            used.add(row["group_id"])
            allocated += 1
            if allocated == 64:
                break
        if allocated != 64:
            raise ValueError(f"Only {allocated} disjoint groups for {standard}")
    rng.shuffle(samples)
    bench.check_heldout(bench.DEFAULT_DATASET, samples)
    panel = {"name": "terms256", "seed": SEED, "split_sha256": split_hash,
             "from_already_held_out_split": True, "one_condition_per_group": True,
             "excludes_test132_groups": True, "count_by_standard": dict(Counter(r["standard"] for r in samples)),
             "items": {f"T{i:04d}": r["sample_id"] for i, r in enumerate(samples, 1)}}
    path = output / "terms256.json"
    if path.exists() and bench.read_json(path) != panel:
        raise ValueError("Expanded panel has already been frozen")
    bench.atomic_write(path, bench.json_text(panel))
    print(panel["count_by_standard"], flush=True)


def protocol_metric():
    return {"BLEU": BLEU(tokenize="13a", smooth_method="exp"),
            "chrF++": CHRF(char_order=6, word_order=2, beta=2),
            "TER": TER()}


def normalized_space(text):
    return " ".join(text.split())


def ter_segment(pair):
    hypothesis, reference = pair
    return TER()._extract_corpus_statistics([hypothesis], [[reference]])[0]


def per_segment_stats(rows, predictions, ids):
    references = [normalized_space(rows[q]["output"]) for q in ids]
    hypotheses = {model: [normalized_space(data[key]["prediction"]) for key in ids]
                  for model, data in predictions.items()}
    metrics = protocol_metric()
    result = {
        name: (
            metric,
            {model: np.asarray(metric._extract_corpus_statistics(output, [references]), dtype=np.int64)
             for model, output in hypotheses.items()},
        ) for name, metric in metrics.items() if name != "TER"
    }
    pairs = [(hyp, ref) for output in hypotheses.values() for hyp, ref in zip(output, references, strict=True)]
    if rows[ids[0]]["material_type"] == "classical_passage" and len(ids) >= 30:
        with ProcessPoolExecutor(max_workers=8) as workers:
            values = list(workers.map(ter_segment, pairs, chunksize=2))
    else:
        values = [ter_segment(pair) for pair in pairs]
    result["TER"] = (metrics["TER"], {model: np.asarray(values[i * len(ids):(i + 1) * len(ids)], dtype=np.int64)
                                     for i, model in enumerate(hypotheses)})
    return result


def scores(rows, predictions, ids, stats=None, indexes=None):
    references = [normalized_space(rows[q]["output"]) for q in ids]
    stats = stats if stats is not None else per_segment_stats(rows, predictions, ids)
    if indexes is None:
        indexes = list(range(len(ids)))
    result = {
        model: {
            **{name: metric._compute_score_from_stats(values[model][indexes].sum(axis=0).tolist()).score
               for name, (metric, values) in stats.items()},
            "n": len(ids), "groups": len({rows[q]["group_id"] for q in ids}),
            "caps": sum(bool(data[q]["hit_length_limit"]) for q in ids),
        } for model, data in predictions.items()
    }
    if rows[ids[0]]["material_type"] == "term":
        def normalize(text):
            return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        for model, data in predictions.items():
            result[model]["exact_normalized"] = sum(normalize(data[key]["prediction"]) == normalize(ref)
                                                    for key, ref in zip(ids, references, strict=True))
    return result


def bootstrap(rows, predictions, ids, stats=None):
    groups = defaultdict(list)
    for i, key in enumerate(ids):
        groups[rows[key]["group_id"]].append(i)
    clusters = list(groups.values())
    rng = np.random.default_rng(SEED)
    samples = rng.integers(0, len(clusters), size=(BOOTSTRAPS, len(clusters)))
    result = defaultdict(dict)
    stats = stats if stats is not None else per_segment_stats(rows, predictions, ids)
    for name, (metric, values) in stats.items():
        boot = {}
        point = {}
        for model, segments in values.items():
            totals = np.asarray([segments[indices].sum(axis=0) for indices in clusters])
            point[model] = metric._compute_score_from_stats(segments.sum(axis=0).tolist()).score
            boot[model] = np.asarray([
                metric._compute_score_from_stats(v.tolist()).score for v in totals[samples].sum(axis=1)])
        for base, target in itertools.combinations(predictions, 2):
            differences = boot[target] - boot[base]
            result[f"{target}-{base}"][name] = {
                "delta": point[target] - point[base],
                "low": float(np.quantile(differences, 0.025)), "high": float(np.quantile(differences, 0.975)),
            }
    return result


def analyze(output, section):
    archive = bench.HERE / "test_chat"
    if section == "test132":
        rows = bench.get_rows(bench.read_cohort(archive))
    else:
        panel = bench.read_json(output / f"{section}.json")
        records, sha, _ = bench.dataset_rows(bench.DEFAULT_DATASET, "test")
        if panel["split_sha256"] != sha:
            raise ValueError("Wrong underlying test split")
        index = bench.unique_rows(records, "sample_id")
        rows = {key: index[sid] for key, sid in panel["items"].items()}
    predictions = {}
    for name in CHECKPOINTS:
        values = bench.read_lines(output / section / name / "predictions.jsonl")
        bench.check_predictions(values, rows)
        predictions[name] = bench.unique_rows(values, "id")
    results = {"bootstrap_seed": SEED, "replicates": BOOTSTRAPS, "sacrebleu_version": sacrebleu.__version__}
    for task in ("classical_passage", "term"):
        ids = [key for key in rows if rows[key]["material_type"] == task]
        if not ids:
            continue
        print(f"Scoring {section}/{task} ({len(ids)} items)", flush=True)
        stats = per_segment_stats(rows, predictions, ids)
        part = {"scores": scores(rows, predictions, ids, stats), "paired_intervals": bootstrap(rows, predictions, ids, stats)}
        strata = defaultdict(list)
        for key in ids:
            strata[rows[key]["source_collection"] if task == "classical_passage" else rows[key]["standard"]].append(key)
        positions = {key: i for i, key in enumerate(ids)}
        part["strata"] = {label: scores(rows, predictions, keys, stats, [positions[key] for key in keys])
                          for label, keys in sorted(strata.items())}
        results[task] = part
    if section == "test132":
        previous = bench.unique_rows(bench.read_lines(archive / "runs/hy_mt2_focused/predictions.jsonl"), "id")
        results["focused_rerun"] = {
            "total": len(rows),
            "exact_prediction_matches": sum(predictions["focused"][qid]["prediction"] == previous[qid]["prediction"]
                                            for qid in rows),
            "matches_by_task": {task: sum(
                predictions["focused"][qid]["prediction"] == previous[qid]["prediction"]
                for qid in rows if rows[qid]["material_type"] == task) for task in bench.KINDS},
            "archived_scores": {task: scores(rows, {"archived": previous},
                                                 [q for q in rows if rows[q]["material_type"] == task])["archived"]
                                for task in bench.KINDS},
        }
        exact_path = output.parent / "test132" / "base" / "predictions.jsonl"
        if exact_path.is_file():
            exact = bench.read_lines(exact_path)
            results["base_single_item_spot_check"] = {
                "n": len(exact),
                "exact_prediction_matches": sum(
                    row["prediction"] == predictions["base"][row["id"]]["prediction"] for row in exact),
            }
    bench.atomic_write(output / f"{section}-statistics.json", bench.json_text(results))
    for task in bench.KINDS:
        if task in results:
            print(section, task, results[task]["scores"], flush=True)


def compare_editions(output):
    section = "suwen_yang19"
    panel = bench.read_json(output / f"{section}.json")
    references = bench.read_json(output.parent / "yang_edition" / "verified_refs.local.json")
    records, sha, _ = bench.dataset_rows(bench.DEFAULT_DATASET, "test")
    if sha != panel["split_sha256"] or set(references) != set(panel["items"]):
        raise ValueError("Edition panel and checked references differ")
    index = bench.unique_rows(records, "sample_id")
    rows = {key: index[sid] for key, sid in panel["items"].items()}
    other_rows = {key: {**row, "output": references[key]} for key, row in rows.items()}
    predictions = {}
    for model in CHECKPOINTS:
        data = bench.read_lines(output / section / model / "predictions.jsonl")
        bench.check_predictions(data, rows)
        predictions[model] = bench.unique_rows(data, "id")
    results = {"chapters": panel["chapters"], "n": len(rows),
               "Li_2005": scores(rows, predictions, list(rows)),
               "Yang_2015": scores(other_rows, predictions, list(rows)),
               "note": "The same hypotheses were scored separately against each edition. Descriptive pilot."}
    bench.atomic_write(output / f"{section}-statistics.json", bench.json_text(results))
    print(bench.json_text(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--section", choices=("test132", "terms256", "suwen_yang19"))
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        expanded(args.output)
    if args.section == "suwen_yang19":
        compare_editions(args.output)
    elif args.section:
        analyze(args.output, args.section)


if __name__ == "__main__":
    main()
