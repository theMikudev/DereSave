"""Paired training and source-defined independent evaluation, three languages."""
from static_data import static_data
from pathlib import Path
SOURCES={
    "review": {
        "repo": "arsentev-ai/arsguard-injections",
        "revision": "ac42d9d7bc6987c6afc279e5468c16a370145e2a",
        "files": {
            "holdout.jsonl": 2001435,
            "independent_test.jsonl": 2358829,
            "train.jsonl": 18407443
        }
    }
}
C=Path('.cache/review')
MANIFEST=Path('dataset/review-sources.json')
target,stream,fetch,validated=static_data(SOURCES,C,MANIFEST)
if __name__=='__main__':fetch()
