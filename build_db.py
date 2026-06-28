"""Build (or refresh) the RAG vector database from the source README.

Steps:
  1. Download the latest README from the source GitHub repo.
  2. Parse it into per-project records.
  3. Embed each project and upsert into a local Chroma collection.

Re-running is safe: project URLs are hashed into stable IDs, so updated
runs replace existing records instead of creating duplicates.
"""

import hashlib
import urllib.request

import chromadb
from chromadb.utils import embedding_functions

from parser import parse

SOURCE_URL = (
    "https://raw.githubusercontent.com/"
    "1c7/chinese-independent-developer/master/README.md"
)
DB_PATH = "./rag_db"
COLLECTION = "projects"
# Multilingual model: lets an English question match Chinese descriptions.
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def download(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "rag-builder"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def build() -> None:
    print(f"Downloading {SOURCE_URL} ...")
    md = download(SOURCE_URL)

    projects = parse(md)
    if not projects:
        raise SystemExit("No projects parsed — the source format may have changed.")
    print(f"Parsed {len(projects)} projects.")

    # The source occasionally lists the same URL twice (e.g. a project repeated
    # under a new date). Chroma rejects duplicate IDs within one upsert, so keep
    # only the first occurrence of each URL.
    seen: set[str] = set()
    unique = []
    for p in projects:
        if p["url"] not in seen:
            seen.add(p["url"])
            unique.append(p)
    if len(unique) != len(projects):
        print(f"Removed {len(projects) - len(unique)} duplicate URLs.")
    projects = unique

    client = chromadb.PersistentClient(path=DB_PATH)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    collection = client.get_or_create_collection(
        name=COLLECTION, embedding_function=embed_fn
    )

    print("Embedding and upserting (first run downloads the model)...")
    collection.upsert(
        documents=[p["text"] for p in projects],
        metadatas=[
            {
                "name": p["name"],
                "url": p["url"],
                "status": p["status"],
                "date": p["date"],
                "dev": p["dev"],
            }
            for p in projects
        ],
        ids=[hashlib.md5(p["url"].encode("utf-8")).hexdigest() for p in projects],
    )

    print(f"Done. Collection now holds {collection.count()} projects at {DB_PATH}/")


if __name__ == "__main__":
    build()
