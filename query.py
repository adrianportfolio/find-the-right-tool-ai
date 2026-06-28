"""Query the RAG database from the command line.

Usage:
    python query.py "a tool to make workout pictures into a gif"
    python query.py "Chinese flashcard app" --n 5

Pass --llm to have an LLM phrase an answer from the retrieved projects
(requires ANTHROPIC_API_KEY in your environment).
"""

import argparse
import os

import chromadb
from chromadb.utils import embedding_functions

DB_PATH = "./rag_db"
COLLECTION = "projects"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    return client.get_collection(name=COLLECTION, embedding_function=embed_fn)


def search(question: str, n: int = 3):
    col = get_collection()
    res = col.query(query_texts=[question], n_results=n)
    return list(zip(res["documents"][0], res["metadatas"][0]))


def answer_with_llm(question: str, hits) -> str:
    """Optional: ask Claude to phrase an answer from the retrieved projects."""
    import anthropic  # imported lazily so the basic path needs no SDK

    context = "\n".join(
        f"- {m['name']} ({m['url']}, status: {m['status']}): {doc}"
        for doc, m in hits
    )
    prompt = (
        "Based only on these projects, answer the user's question. "
        "Recommend the best match and include its link. If none fit, say so.\n\n"
        f"Projects:\n{context}\n\nQuestion: {question}"
    )
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text


def main():
    ap = argparse.ArgumentParser(description="Search the indie-developer RAG DB.")
    ap.add_argument("question", help="What you're looking for")
    ap.add_argument("--n", type=int, default=3, help="Number of results (default 3)")
    ap.add_argument("--llm", action="store_true", help="Phrase an answer via Claude")
    args = ap.parse_args()

    hits = search(args.question, args.n)

    print(f"\nTop {len(hits)} matches for: {args.question!r}\n")
    for doc, m in hits:
        print(f"  {m['name']}  ->  {m['url']}  ({m['status']})")
        print(f"     {doc}")
        print(f"     added: {m['date']} | dev: {m['dev']}\n")

    if args.llm:
        print("--- LLM answer ---")
        print(answer_with_llm(args.question, hits))


if __name__ == "__main__":
    main()
