# modular_ir.py
import os
import numpy as np
import csv
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sentence_transformers import SentenceTransformer

# === DATA LOADING ===
def load_texts(path):
    texts, ids = [], []
    for file in sorted(os.listdir(path), key=lambda x: int(x.split('.')[0])):
        with open(os.path.join(path, file), 'r', encoding='utf-8') as f:
            texts.append(f.read())
            ids.append(file.split('.')[0])
    return texts, ids

def load_relevances(path):
    rel_dict = {}
    for file in sorted(os.listdir(path), key=lambda x: int(x.split('.')[0])):
        qid = file.split('.')[0]
        with open(os.path.join(path, file), 'r') as f:
            rel_dict[qid] = set(line.strip() for line in f if line.strip())
    return rel_dict

# === REPRESENTATION FUNCTIONS ===
def get_vectorizer(name, corpus):
    if name == 'binary':
        vec = CountVectorizer(binary=True)
        return vec.fit_transform(corpus), vec
    elif name == 'tf':
        vec = CountVectorizer()
        return vec.fit_transform(corpus), vec
    elif name == 'tfidf':
        vec = TfidfVectorizer()
        return vec.fit_transform(corpus), vec
    elif name == 'embed':
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(corpus, convert_to_tensor=False)
        return np.array(embeddings), model
    else:
        raise ValueError("Unknown vectorizer type")

# === SIMILARITY FUNCTION ===
def compute_similarity(query_vec, doc_matrix, method):
    if method == 'cosine':
        return cosine_similarity(query_vec, doc_matrix)[0]
    elif method == 'euclidean':
        dists = euclidean_distances(query_vec, doc_matrix)[0]
        return 1 / (1 + dists)  # Convert to similarity
    else:
        raise ValueError("Unknown similarity metric")

# === EVALUATION ===
def evaluate_top_k(query_ids, queries, relevant_dict, doc_matrix, doc_ids, vec_model, rep, sim_method, k, result_writer):
    total_prec, total_rec, total_f1, total_mrr = 0, 0, 0, 0
    num_queries = len(queries)

    for i, query in enumerate(queries):
        qid = query_ids[i]
        if rep == 'embed':
            query_vec = np.array([vec_model.encode(query)])
        else:
            query_vec = vec_model.transform([query])

        sim_scores = compute_similarity(query_vec, doc_matrix, method=sim_method)
        top_k_idx = np.argsort(sim_scores)[-k:][::-1]
        retrieved_ids = [doc_ids[idx] for idx in top_k_idx]

        relevant_ids = relevant_dict.get(qid, set())
        retrieved_relevant = [doc_id for doc_id in retrieved_ids if doc_id in relevant_ids]

        prec = len(retrieved_relevant) / k
        rec = len(retrieved_relevant) / len(relevant_ids) if relevant_ids else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        mrr = 0
        for rank, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_ids:
                mrr = 1 / (rank + 1)
                break

        total_prec += prec
        total_rec += rec
        total_f1 += f1
        total_mrr += mrr

    avg_prec = total_prec / num_queries
    avg_rec = total_rec / num_queries
    avg_f1 = total_f1 / num_queries
    avg_mrr = total_mrr / num_queries

    print(f"\n=== Evaluation for {rep.upper()} + {sim_method.upper()} @k={k} ===")
    print(f"Precision@{k}: {avg_prec:.4f}")
    print(f"Recall@{k}:    {avg_rec:.4f}")
    print(f"F1@{k}:        {avg_f1:.4f}")
    print(f"MRR@{k}:       {avg_mrr:.4f}")

    result_writer.writerow([rep, sim_method, k, avg_prec, avg_rec, avg_f1, avg_mrr])

# === MAIN ===
doc_path = 'cranfield/d'
query_path = 'cranfield/q'
relevance_path = 'cranfield/r'

# Load data
docs, doc_ids = load_texts(doc_path)
queries, query_ids = load_texts(query_path)
relevance_dict = load_relevances(relevance_path)

# Configurations
reps = ['binary', 'tf', 'tfidf', 'embed']
sims = ['cosine', 'euclidean']
k_values = [1, 3, 5]

# Create results folder if not exists
os.makedirs('../results', exist_ok=True)
with open('../results/evaluation_results.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['Representation', 'Similarity', 'K', 'Precision@K', 'Recall@K', 'F1@K', 'MRR@K'])

    for rep in reps:
        doc_matrix, vec_model = get_vectorizer(rep, docs)
        for sim in sims:
            for k in k_values:
                evaluate_top_k(query_ids, queries, relevance_dict, doc_matrix, doc_ids, vec_model, rep, sim, k, writer)
    print("Evaluation results saved to '../results/evaluation_results.csv'")