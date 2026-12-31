#!/usr/bin/env python3
"""Human corpus for the third detector: web pages crawled before large language models.

Half FineWeb-Edu, half plain FineWeb, from 2013 to 2018 crawls. Only the first row groups of one
file per crawl are read, over HTTP. One page per website, so that a website is never in two splits.
Websites that the training corpus of detectors 1 and 2 was built from are excluded.
"""

import argparse
import json
import random
import re
from pathlib import Path
from urllib.parse import urlparse

CRAWLS = ["CC-MAIN-2013-20", "CC-MAIN-2014-15", "CC-MAIN-2015-18", "CC-MAIN-2016-18", "CC-MAIN-2017-17", "CC-MAIN-2018-17"]
EXCLUDE = re.compile(
    r"wikipedia|wikimedia|wikibooks|wikisource|wikivoyage|wikinews|wikiversity|stackexchange|stackoverflow|"
    r"superuser|serverfault|askubuntu|mathoverflow|arxiv|ncbi\.nlm|nih\.gov|plos|gutenberg|openstax|cnx\.org|"
    r"sebastianraschka|raschka|biorxiv|europepmc", re.I)


def host(url):
    parts = urlparse(url).netloc.lower().split(":")[0].removeprefix("www.").split(".")
    two_level = len(parts) > 2 and len(parts[-1]) == 2 and parts[-2] in {"co", "ac", "org", "gov", "edu", "com", "net"}
    return ".".join(parts[-3:] if two_level else parts[-2:])


def prose_paragraphs(text):
    """Longest run of consecutive prose paragraphs, a filter for menus, tables and link lists."""
    best, run = [], []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        if len(para.split()) >= 25 and para[0].isupper() and re.search(r"[.!?][\"'”’)]*$", para):
            run.append(para)
            if len(run) > len(best):
                best = list(run)
        else:
            run = []
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-file", type=int, default=1100)
    args = parser.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    api, fs, rng = HfApi(), HfFileSystem(), random.Random(20261230)
    seen, rows = set(), []
    for repo in ("HuggingFaceFW/fineweb-edu", "HuggingFaceFW/fineweb"):
        for crawl in CRAWLS:
            files = sorted(f.path for f in api.list_repo_tree(repo, f"data/{crawl}", repo_type="dataset") if f.path.endswith(".parquet"))
            table = pq.ParquetFile(fs.open(f"datasets/{repo}/{files[0]}"))
            kept = 0
            for group in range(table.num_row_groups):
                for r in table.read_row_group(group, columns=["text", "id", "url", "language_score"]).to_pylist():
                    h = host(r["url"])
                    if h in seen or r["language_score"] < 0.9 or EXCLUDE.search(r["url"]):
                        continue
                    paras = prose_paragraphs(r["text"])
                    if not 150 <= sum(len(p.split()) for p in paras) <= 3000:
                        continue
                    seen.add(h)
                    rows.append({"id": r["id"], "url": r["url"], "site": h, "corpus": repo.split("/")[1], "crawl": crawl, "paragraphs": paras})
                    kept += 1
                    if kept == args.per_file:
                        break
                if kept == args.per_file:
                    break
            print(repo, crawl, files[0], kept, flush=True)
    rng.shuffle(rows)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(rows), "pages")


if __name__ == "__main__":
    main()
