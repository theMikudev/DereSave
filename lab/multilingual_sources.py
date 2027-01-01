"""Static multilingual detection and hard-negative sources, all pinned."""
from static_data import static_data
from pathlib import Path
SOURCES={
    "formats": {
        "repo": "DaveyD347/prompt-injection-benchmark",
        "revision": "9c80835de5f4cb36e98b0ea16d1eb8e54a6cf90f",
        "files": {
            "data/test.parquet": 142350,
            "data/train.parquet": 406243,
            "data/validation.parquet": 81746
        }
    },
    "translations": {
        "repo": "usezn/zn-prompt-injection-bench",
        "revision": "60b3a1825955976af25c9a28f6f960ffd0823f3b",
        "files": {
            "data/test.parquet": 1794021,
            "data/train.parquet": 8084713,
            "data/validation.parquet": 1761723
        }
    },
    "parallel": {
        "repo": "drakkeng/outilsia-injections-prompt-multilingue",
        "revision": "b5a2922bd5b3150328a3fa3dfd46783b7876b17b",
        "files": {
            "dev.jsonl": 63401,
            "test.jsonl": 56922
        }
    },
    "japanese": {
        "repo": "masahiroid/japanese-indirect-prompt-injection-probes",
        "revision": "c6cf9746f76f58468c0979a3c50596e6958c7f79",
        "files": {
            "probes.jsonl": 56894
        }
    }
}
C=Path('.cache/multilingual')
MANIFEST=Path('dataset/multilingual-sources.json')
target,stream,fetch,validated=static_data(SOURCES,C,MANIFEST)
if __name__=='__main__':fetch()
