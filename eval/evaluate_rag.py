"""Benchmark the current in-memory retriever on Cranfield, without LLM calls.

Run python eval/evaluate_rag.py [--archive cran.tar.gz] [--output results.json].
Without --archive the public corpus is downloaded into memory.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import platform
import random
import re
import statistics
import sys
import tarfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.hybrid_rag import HybridRAG

URL = "https://ir.dcs.gla.ac.uk/resources/test_collections/cran/cran.tar.gz"
SHA256 = "8c48a8412e4a7e6e0dd5af99c959f8d75fdf88135602adc1a56aa22770652d64"
K = 3  # The CrewAI retrieval tool uses this cutoff.


def records(text):
    for block in re.split(r"(?m)^\.I +", text)[1:]:
        number, body = block.split("\n", 1)
        fields = re.split(r"(?m)^\.([TABW]) *\n", body)
        yield int(number), dict(zip(fields[1::2], fields[2::2]))


def load_cranfield(path):
    if path:
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected Cranfield archive. Check the source and checksum.")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return stream.read().decode("ascii").replace("\r\n", "\n")

        docs = list(records(read("cran.all.1400")))
        # Cranfield judgments use sequential positions, not the .I query numbers.
        queries = [" ".join(row["W"].split()) for _, row in records(read("cran.qry"))]
        relevant = defaultdict(set)
        for line in read("cranqrel").splitlines():
            qid, doc_id, grade = map(int, line.split())
            if grade > 0:  # Grades 1-4 count, -1 is excluded.
                relevant[qid].add(doc_id)
    if len(docs) != 1400 or len(queries) != 225 or set(relevant) != set(range(1, 226)):
        raise ValueError("Incomplete document, query or relevance data")
    papers = [{"title": fields["T"].strip(), "abstract": fields["W"].strip()}
              for _, fields in docs]
    return papers, [doc_id for doc_id, _ in docs], queries, relevant


def benchmark(path, repeats):
    papers, doc_ids, queries, relevant = load_cranfield(path)
    engine = HybridRAG(collection_name="cranfield")
    engine.ingest_papers(papers)
    ids = engine.bm25_ids
    doc_map = dict(zip(ids, doc_ids))
    if len(doc_map) != len(papers) or len(set(doc_ids)) != len(papers):
        raise ValueError("Index lost or merged documents")

    # Direct baselines avoid zero-weight candidates leaking into search results.
    rankings = {"tfidf": [], "bm25": [], "hybrid": []}
    for query in queries:
        hits = engine.vector_store.query(query, top_k=K)
        rankings["tfidf"].append([doc_map[key] for key, _ in hits])
        scores = engine.bm25_index.get_scores(query.lower().split())
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        rankings["bm25"].append([doc_ids[i] for i in order[:K] if scores[i] > 0])

    # Measure only production search, excluding ingestion, formatting and LLM work.
    for query in queries[:10]:
        engine.search(query, top_k=K)
    rng = random.Random(42)
    timings = []
    for run in range(repeats):
        order = list(range(len(queries)))
        rng.shuffle(order)
        results = [None] * len(queries)
        for i in order:
            start = perf_counter_ns()
            hits = engine.search(queries[i], top_k=K)
            timings.append((perf_counter_ns() - start) / 1e6)
            results[i] = [doc_map[hit["id"]] for hit in hits]
        if run and results != rankings["hybrid"]:
            raise RuntimeError("Rankings changed between repeated runs")
        rankings["hybrid"] = results

    metrics = {}
    for strategy, runs in rankings.items():
        ranks = []
        recalls = []
        for qid, retrieved in enumerate(runs, 1):
            gold = relevant[qid]
            ranks.append(next((i for i, doc in enumerate(retrieved, 1) if doc in gold), 0))
            recalls.append(len(gold.intersection(retrieved)) / len(gold))
        metrics[strategy] = {
            "hits_at_1": ranks.count(1),
            "hits_at_3": sum(rank > 0 for rank in ranks),
            "mrr_at_3": statistics.mean(1 / rank if rank else 0 for rank in ranks),
            "mean_recall_at_3": statistics.mean(recalls),
        }
    return {
        "dataset": "Cranfield", "documents": len(papers), "queries": len(queries),
        "relevant_grades": [1, 2, 3, 4], "metrics": metrics,
        "hybrid_search_ms": {
            "samples": len(timings), "median": statistics.median(timings),
            "p95": statistics.quantiles(timings, n=100, method="inclusive")[94],
            "mean": statistics.mean(timings)
        },
        "environment": {"python": platform.python_version(), "os": platform.system(),
                        "numpy": version("numpy"), "rank_bm25": version("rank-bm25")},
        "rankings_by_query_position": rankings,
        "hybrid_timings_ms": timings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local copy of cran.tar.gz")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Write rankings and timings as JSON")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = benchmark(args.archive, args.repeats)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("rankings_by_query_position", "hybrid_timings_ms")}, indent=2))
