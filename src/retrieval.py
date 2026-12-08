import gc
import time

import bm25s
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def index(self, passage_texts):
        tokens = bm25s.tokenize(passage_texts, stopwords="en", show_progress=False)
        self.retriever = bm25s.BM25(k1=self.k1, b=self.b)
        self.retriever.index(tokens, show_progress=False)
        self.n = len(passage_texts)

    def search(self, question, top_n):
        tokens = bm25s.tokenize([question], stopwords="en", show_progress=False)
        idx, scores = self.retriever.retrieve(tokens, k=min(top_n, self.n), show_progress=False)
        return idx[0].tolist(), scores[0].tolist()

    def save(self, path):
        self.retriever.save(path)


class Contriever:
    def __init__(self, model_name="facebook/contriever", device="cuda", batch_size=64):
        self.model_name, self.device, self.batch_size = model_name, device, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()

    @torch.no_grad()
    def encode(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(texts[i:i + self.batch_size], padding=True, truncation=True,
                                 return_tensors="pt").to(self.device)
            hidden = self.model(**enc)[0]
            mask = enc["attention_mask"][..., None].bool()
            emb = hidden.masked_fill(~mask, 0.0).sum(dim=1) / mask.sum(dim=1)
            emb = emb / torch.linalg.norm(emb, dim=1, keepdim=True)
            out.append(emb.float().cpu().numpy())
        return np.concatenate(out)

    def index(self, passage_texts):
        self.passage_vectors = self.encode(passage_texts)

    def search(self, question, top_n):
        q = self.encode([question])[0]
        scores = self.passage_vectors @ q
        order = np.argsort(-scores)[:top_n]
        return order.tolist(), scores[order].tolist()

    def unload(self):
        del self.model
        free_gpu()


def rrf(rankings, k=60):
    score = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking, start=1):
            score[pid] = score.get(pid, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda pid: -score[pid])


class Reranker:
    def __init__(self, model_name, device="cuda", batch_size=50, max_length=512, fp16=True):
        from sentence_transformers import CrossEncoder
        self.model_name = model_name
        kwargs = {"torch_dtype": torch.float16} if fp16 else {}
        self.model = CrossEncoder(model_name, device=device, max_length=max_length, model_kwargs=kwargs)
        self.batch_size = batch_size

    def rerank(self, question, candidate_ids, passage_texts_by_id):
        pairs = [(question, passage_texts_by_id[pid]) for pid in candidate_ids]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))
        return [candidate_ids[i] for i in order], [float(scores[i]) for i in order]

    def unload(self):
        del self.model
        free_gpu()


def timed(fn, *args, **kwargs):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn(*args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - t
