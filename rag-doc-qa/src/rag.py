"""Step 2: retrieve relevant chunks -> build prompt -> generate answer with a local LLM."""
import re
import chromadb
import ollama
from sentence_transformers import SentenceTransformer
from src import config

SYSTEM_PROMPT = (
    "You are a document assistant. Answer ONLY using the CONTEXT provided. "
    "If the answer is not in the context, reply exactly: "
    "\"I couldn't find this in the documents.\" "
    "Be concise. Mention the source file name for each fact, like [file.pdf]."
)


class RAG:
    def __init__(self):
        self.embedder = SentenceTransformer(config.EMBED_MODEL)
        client = chromadb.PersistentClient(path=str(config.DB_DIR))
        self.col = client.get_collection(config.COLLECTION)

    def retrieve(self, question, k=config.TOP_K):
        q_emb = self.embedder.encode([question], normalize_embeddings=True).tolist()
        res = self.col.query(query_embeddings=q_emb, n_results=k)
        hits = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
                "score": round(1 - dist, 3),
            })
        return hits

    @staticmethod
    def build_prompt(question, hits):
        context = "\n\n".join(f'[{h["source"]}, p.{h["page"]}]\n{h["text"]}' for h in hits)
        return f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"

    def answer(self, question, k=config.TOP_K):
        hits = self.retrieve(question, k)
        if not hits or hits[0]["score"] < config.MIN_SCORE:
            return {"answer": "I couldn't find this in the documents.", "sources": hits}
        resp = ollama.chat(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.build_prompt(question, hits)},
            ],
            options={"temperature": config.TEMPERATURE},
        )
        return {"answer": resp["message"]["content"].strip(), "sources": hits}

    def list_sources(self):
        """{filename: number_of_chunks}"""
        metas = self.col.get(include=["metadatas"])["metadatas"]
        counts = {}
        for m in metas:
            counts[m["source"]] = counts.get(m["source"], 0) + 1
        return counts

    def answer_stream(self, question, k=config.TOP_K):
        """Returns (hits, text_generator) so the UI can stream the answer."""
        hits = self.retrieve(question, k)
        if not hits or hits[0]["score"] < config.MIN_SCORE:
            return hits, iter(["I couldn't find this in the documents."])
        stream = ollama.chat(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.build_prompt(question, hits)},
            ],
            options={"temperature": config.TEMPERATURE, "num_ctx": 4096},
            stream=True,
        )
        return hits, (c["message"]["content"] for c in stream)

    def summarize_stream(self, source, max_chunks=8):
        """Summarize one document using chunks sampled evenly from start to end."""
        data = self.col.get(where={"source": source}, include=["documents"])

        def order(chunk_id):
            p, c = re.findall(r"-p(\d+)-c(\d+)$", chunk_id)[0]
            return int(p), int(c)

        pairs = sorted(zip(data["ids"], data["documents"]), key=lambda x: order(x[0]))
        texts = [t for _, t in pairs]
        if len(texts) > max_chunks:
            step = len(texts) / max_chunks
            texts = [texts[int(i * step)] for i in range(max_chunks)]

        prompt = (
            f"Summarize the document '{source}' using ONLY the excerpts below.\n"
            "Give: one sentence on what it is about, then 5 short bullet points "
            "of the key facts.\n\nEXCERPTS:\n" + "\n---\n".join(texts)
        )
        stream = ollama.chat(
            model=config.LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2, "num_ctx": 4096},
            stream=True,
        )
        return (c["message"]["content"] for c in stream)


if __name__ == "__main__":  # quick CLI test
    rag = RAG()
    while True:
        q = input("\nAsk (or 'quit'): ").strip()
        if q.lower() in {"quit", "exit", ""}:
            break
        out = rag.answer(q)
        print("\n" + out["answer"])
        for s in out["sources"]:
            print(f'  - {s["source"]} p.{s["page"]} (score {s["score"]})')