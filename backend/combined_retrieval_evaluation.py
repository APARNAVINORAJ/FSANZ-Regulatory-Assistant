import os
import re
import json
import math
import statistics
from typing import List, Dict, Any, Callable

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from bert_score import score as bertscore_score
from rank_bm25 import BM25Okapi

load_dotenv(dotenv_path="../.env")


# =========================================================
# CONFIG
# =========================================================
PINECONE_INDEX_NAME = "fsanz-index"
TOP_K = 5
CHUNKS_PATH = "../data/processed/chunks.json"
OUTPUT_PATH = os.path.join("evaluation_outputs", "retrieval_evaluation_results_with_bm25.json")


# =========================================================
# QUERY SETS
# =========================================================
ALL_KEYWORD_QUERIES = [
    {
        "id": "Q1",
        "question": "Can I add potassium sorbate to a fruit juice product?",
        "keywords": ["potassium sorbate", "sorbate", "preservative"]
    },
    {
        "id": "Q2",
        "question": "Which ingredients need allergy warnings on a food label?",
        "keywords": ["allergen", "allergens", "declare", "label"]
    },
    {
        "id": "Q3",
        "question": "What nutrition details need to be shown on a bottled drink?",
        "keywords": ["nutrition information panel", "nutrition", "beverages"]
    },
    {
        "id": "Q4",
        "question": "How much sulphur dioxide is allowed in wine?",
        "keywords": ["sulfur dioxide", "sulphur dioxide", "wine", "maximum"]
    },
    {
        "id": "Q5",
        "question": "What warnings are needed on energy drinks?",
        "keywords": ["warning", "caffeine", "statement"]
    },
    {
        "id": "Q6",
        "question": "Can drinks contain preservatives under the Food Standards Code?",
        "keywords": ["preservative", "beverage", "permitted"]
    },
    {
        "id": "Q7",
        "question": "What information does a packaged food label need?",
        "keywords": ["labelling", "label", "packaged food"]
    },
    {
        "id": "Q8",
        "question": "Do I need to show the percentage of key ingredients on the label?",
        "keywords": ["percentage", "ingredient", "label"]
    },
    {
        "id": "Q9",
        "question": "What must be included on food packaging before selling a product?",
        "keywords": ["food packaging", "label", "information"]
    },
    {
        "id": "Q10",
        "question": "What label rules apply to drink products?",
        "keywords": ["labelling", "beverage", "label"]
    }, 
    
    {
        "id": "Q11",
        "question": "What allergy information should appear on a packaged food label?",
        "keywords": ["allergen", "declaration", "label"]
    },
    {
        "id": "Q12",
        "question": "Do food labels need a best before date or use by date?",
        "keywords": ["date marking", "best before", "use by"]
    },
    {
        "id": "Q13",
        "question": "When does a product need storage instructions on the label?",
        "keywords": ["storage", "instructions", "label"]
    },
    {
        "id": "Q14",
        "question": "What details about the supplier need to be shown on a food label?",
        "keywords": ["supplier", "name", "address"]
    },
    {
        "id": "Q15",
        "question": "Does packaged food need a lot identification number?",
        "keywords": ["lot identification", "lot", "label"]
    },
    {
        "id": "Q16",
        "question": "What rules apply to food made with genetically modified ingredients?",
        "keywords": ["genetically modified", "GM", "label"]
    },
    {
        "id": "Q17",
        "question": "What information is required for country of origin labelling?",
        "keywords": ["country of origin", "origin", "label"]
    },
    {
        "id": "Q18",
        "question": "Can a food label make a low fat claim?",
        "keywords": ["low fat", "nutrition claim", "claim"]
    },
    {
        "id": "Q19",
        "question": "What conditions apply to no added sugar claims?",
        "keywords": ["no added sugar", "nutrition claim", "sugar"]
    },
    {
        "id": "Q20",
        "question": "When can a food product claim to be a good source of protein?",
        "keywords": ["good source", "protein", "claim"]
    },
    {
        "id": "Q21",
        "question": "What nutrition information is required when a claim is made?",
        "keywords": ["nutrition information", "claim", "panel"]
    },
    {
        "id": "Q22",
        "question": "Are food colours allowed in confectionery?",
        "keywords": ["colour", "confectionery", "additive"]
    },
    {
        "id": "Q23",
        "question": "Can citric acid be added to food products?",
        "keywords": ["citric acid", "food additive", "permitted"]
    },
    {
        "id": "Q24",
        "question": "Are processing aids controlled by FSANZ?",
        "keywords": ["processing aid", "Standard 1.3.3", "permitted"]
    },
    {
        "id": "Q25",
        "question": "What rules apply to preservatives in fruit drinks?",
        "keywords": ["preservatives", "fruit drink", "beverage"]
    },
    {
        "id": "Q26",
        "question": "Can sodium benzoate be used as a preservative in drinks?",
        "keywords": ["sodium benzoate", "preservative", "beverage"]
    },
    {
        "id": "Q27",
        "question": "What limits apply to sulphites in packaged food?",
        "keywords": ["sulphites", "sulphur dioxide", "limit"]
    },
    {
        "id": "Q28",
        "question": "What warning labels are needed for foods with caffeine?",
        "keywords": ["caffeine", "warning", "advisory statement"]
    },
    {
        "id": "Q29",
        "question": "What requirements apply to formulated caffeinated beverages?",
        "keywords": ["formulated caffeinated beverage", "caffeine", "Schedule 28"]
    },
    {
        "id": "Q30",
        "question": "What information must be shown for alcohol content?",
        "keywords": ["alcohol content", "alcohol", "label"]
    },
    {
        "id": "Q31",
        "question": "Do alcoholic drinks need standard drink information?",
        "keywords": ["standard drink", "alcohol", "label"]
    },
    {
        "id": "Q32",
        "question": "What pregnancy warning is required on alcoholic beverages?",
        "keywords": ["pregnancy warning", "alcoholic beverage", "label"]
    },
    {
        "id": "Q33",
        "question": "What standards apply to wine products?",
        "keywords": ["wine", "Standard 2.7.4", "Standard 4.5.1"]
    },
    {
        "id": "Q34",
        "question": "Can a drink be labelled as low alcohol?",
        "keywords": ["low alcohol", "alcohol", "claim"]
    },
    {
        "id": "Q35",
        "question": "What rules apply to imported packaged food?",
        "keywords": ["imported food", "labelling", "Australia"]
    },
    {
        "id": "Q36",
        "question": "What microbiological requirements apply to food?",
        "keywords": ["microbiological", "limits", "food"]
    },
    {
        "id": "Q37",
        "question": "What contaminant limits apply under FSANZ?",
        "keywords": ["contaminant", "limits", "Schedule 19"]
    },
    {
        "id": "Q38",
        "question": "What information is needed for food sold to caterers?",
        "keywords": ["caterers", "food for sale", "label"]
    },
    {
        "id": "Q39",
        "question": "What labelling rules apply to small food packages?",
        "keywords": ["small package", "label", "nutrition information"]
    },
    {
        "id": "Q40",
        "question": "Do ingredients have to be listed in order by amount?",
        "keywords": ["ingredients", "descending order", "ingoing weight"]
    },
    {
        "id": "Q41",
        "question": "How should compound ingredients be shown in an ingredient list?",
        "keywords": ["compound ingredient", "ingredient list", "label"]
    },
    {
        "id": "Q42",
        "question": "When must allergens be declared separately from the ingredient list?",
        "keywords": ["allergen", "declaration", "ingredient list"]
    },
    {
        "id": "Q43",
        "question": "What information must appear in a nutrition information panel?",
        "keywords": ["nutrition information panel", "energy", "sodium"]
    },
    {
        "id": "Q44",
        "question": "What nutrition values must be shown per 100 mL for drinks?",
        "keywords": ["per 100 ml", "nutrition information", "beverage"]
    },
    {
        "id": "Q45",
        "question": "Are herbal tea and coffee required to have a nutrition panel?",
        "keywords": ["tea", "coffee", "nutrition information panel"]
    },
    {
        "id": "Q46",
        "question": "What claims are not allowed on some food products?",
        "keywords": ["prohibited", "health claim", "nutrition claim"]
    },
    {
        "id": "Q47",
        "question": "What rules apply to health claims on food labels?",
        "keywords": ["health claims", "Standard 1.2.7", "label"]
    },
    {
        "id": "Q48",
        "question": "When is percentage labelling needed for characterising ingredients?",
        "keywords": ["percentage labelling", "characterising ingredient", "label"]
    },
    {
        "id": "Q49",
        "question": "What labelling is required for irradiated food?",
        "keywords": ["irradiated food", "label", "declaration"]
    },
    {
        "id": "Q50",
        "question": "What information is required for foods for special medical purposes?",
        "keywords": ["special medical purposes", "labelling", "Standard 2.9.5"]
    },
    {
        "id": "Q51",
        "question": "Is 200 mg/kg potassium sorbate acceptable in a beverage?",
        "keywords": ["potassium sorbate", "permitted", "beverages", "mg/kg"]
    },
    {
        "id": "Q52",
        "question": "Would 500 mg/kg sulphur dioxide be too high for wine?",
        "keywords": ["sulphur dioxide", "wine", "maximum", "mg/kg"]
    },
    {
        "id": "Q53",
        "question": "How much sodium benzoate can be used in drinks?",
        "keywords": ["sodium benzoate", "permitted", "level", "beverage"]
    },
    {
        "id": "Q54",
        "question": "Can a product list potassium sorbate without showing the amount?",
        "keywords": ["preservative", "potassium sorbate", "amount", "permitted"]
    },
    {
        "id": "Q55",
        "question": "Is 320 mg/L caffeine allowed in a formulated caffeinated drink?",
        "keywords": ["caffeine", "formulated", "beverages", "mg/l"]
    },
    {
        "id": "Q56",
        "question": "What is the highest caffeine level allowed in these drinks?",
        "keywords": ["caffeine", "maximum", "level", "beverages"]
    },
    {
        "id": "Q57",
        "question": "Can citric acid be used as an additive in beverage products?",
        "keywords": ["citric acid", "additive", "permitted", "beverages"]
    },
    {
        "id": "Q58",
        "question": "What rules apply when using preservatives in fruit juice?",
        "keywords": ["preservatives", "fruit juice", "conditions", "use"]
    },
    {
        "id": "Q59",
        "question": "Are there limits for sulphites in food or drink products?",
        "keywords": ["sulphites", "limits", "food", "beverages"]
    },
    {
        "id": "Q60",
        "question": "Which FSANZ rules control additives used in drinks?",
        "keywords": ["FSANZ", "additives", "beverages", "standards"]
    }
]


# =========================================================
# METRICS
# =========================================================
def dcg(relevance_scores: List[int]) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevance_scores))


def ndcg_at_k(relevance_scores: List[int], k: int) -> float:
    actual = relevance_scores[:k]
    ideal = sorted(actual, reverse=True)

    actual_dcg = dcg(actual)
    ideal_dcg = dcg(ideal)

    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def precision_at_k(relevance_scores: List[int], k: int) -> float:
    actual = relevance_scores[:k]
    return sum(actual) / k if k > 0 else 0.0


def recall_at_k(relevance_scores: List[int], k: int) -> float:
    actual = relevance_scores[:k]
    return 1.0 if any(actual) else 0.0


def hit_at_k(relevance_scores: List[int], k: int) -> float:
    actual = relevance_scores[:k]
    return 1.0 if any(actual) else 0.0


def compute_bertscore(candidate_text: str, reference_text: str) -> Dict[str, float]:
    try:
        P, R, F1 = bertscore_score(
            [candidate_text],
            [reference_text],
            lang="en",
            verbose=False
        )
        return {
            "bertscore_precision": round(float(P[0]), 4),
            "bertscore_recall": round(float(R[0]), 4),
            "bertscore_f1": round(float(F1[0]), 4)
        }
    except Exception as e:
        return {
            "bertscore_precision": None,
            "bertscore_recall": None,
            "bertscore_f1": None,
            "bertscore_error": str(e)
        }


# =========================================================
# SEMANTIC RETRIEVAL: MINILM + PINECONE
# =========================================================
_model = None
_index = None


def get_model():
    global _model
    if _model is None:
        print("Loading embedding model...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def get_index():
    global _index
    if _index is None:
        print("Connecting to Pinecone index...")
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        _index = pc.Index(PINECONE_INDEX_NAME)
    return _index


def query_semantic_pinecone(question: str, top_k: int = 5) -> List[Dict[str, Any]]:
    model = get_model()
    index = get_index()

    question_vector = model.encode(question).tolist()

    results = index.query(
        vector=question_vector,
        top_k=top_k,
        include_metadata=True
    )

    return results["matches"]


# =========================================================
# BM25 BASELINE RETRIEVAL
# =========================================================
_bm25 = None
_bm25_chunks = None


def tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


def load_chunks_for_bm25(file_path: str = CHUNKS_PATH) -> List[Dict[str, Any]]:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(base_dir, file_path)

    print(f"Loading BM25 chunks from: {full_path}")

    with open(full_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_bm25():
    global _bm25, _bm25_chunks

    if _bm25 is None:
        print("Building BM25 baseline index...")
        _bm25_chunks = load_chunks_for_bm25()
        tokenized_corpus = [tokenize(chunk["text"]) for chunk in _bm25_chunks]
        _bm25 = BM25Okapi(tokenized_corpus)

    return _bm25, _bm25_chunks


def query_bm25(question: str, top_k: int = 5) -> List[Dict[str, Any]]:
    bm25, chunks = get_bm25()

    tokenized_query = tokenize(question)
    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    results = []

    for idx in ranked_indices:
        chunk = chunks[idx]
        results.append({
            "id": f"bm25-chunk-{idx}",
            "score": float(scores[idx]),
            "metadata": {
                "text": chunk["text"],
                "page": chunk["page"],
                "source": chunk.get("source", "FSANZ Food Standards Code")
            }
        })

    return results


# =========================================================
# KEYWORD RELEVANCE EVALUATION
# =========================================================
def evaluate_keyword_retrieval(
    test_queries: List[Dict[str, Any]],
    top_k: int = 5,
    group_name: str = "all",
    retrieval_fn: Callable[[str, int], List[Dict[str, Any]]] = query_semantic_pinecone,
    method_name: str = "semantic_pinecone"
) -> Dict[str, Any]:

    per_query_results = []
    precision_scores = []
    recall_scores = []
    ndcg_scores = []

    for item in test_queries:
        question = item["question"]
        keywords = [kw.lower() for kw in item["keywords"]]

        matches = retrieval_fn(question, top_k)

        relevance_scores = []
        retrieved_pages = []
        top_results = []

        for rank, match in enumerate(matches, start=1):
            text = match["metadata"].get("text", "")
            text_lower = text.lower()
            page = match["metadata"].get("page", "")
            score = match.get("score", None)

            matched_keywords = [kw for kw in keywords if kw in text_lower]
            relevance = 1 if matched_keywords else 0

            relevance_scores.append(relevance)
            retrieved_pages.append(page)

            top_results.append({
                "rank": rank,
                "page": page,
                "score": score,
                "matched_keywords": matched_keywords,
                "preview": text_lower[:300]
            })

        p_at_5 = precision_at_k(relevance_scores, top_k)
        r_at_5 = recall_at_k(relevance_scores, top_k)
        n_at_5 = ndcg_at_k(relevance_scores, top_k)

        precision_scores.append(p_at_5)
        recall_scores.append(r_at_5)
        ndcg_scores.append(n_at_5)

        per_query_results.append({
            "id": item["id"],
            "question": question,
            "keywords": keywords,
            "retrieved_pages": retrieved_pages,
            "relevance_scores": relevance_scores,
            "precision_at_5": round(p_at_5, 4),
            "recall_at_5": round(r_at_5, 4),
            "ndcg_at_5": round(n_at_5, 4),
            "top_results": top_results
        })

    return {
        "method": method_name,
        "group_name": group_name,
        "num_queries": len(test_queries),
        "top_k": top_k,
        "avg_precision_at_5": round(statistics.mean(precision_scores), 4),
        "avg_recall_at_5": round(statistics.mean(recall_scores), 4),
        "avg_ndcg_at_5": round(statistics.mean(ndcg_scores), 4),
        "per_query_results": per_query_results
    }




# =========================================================
# SAVE + PRINT
# =========================================================
def save_results(output_path: str, results: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def print_keyword_summary(results: Dict[str, Any]) -> None:
    print(f"\n=== Keyword-Based Relevance Evaluation: {results['method']} | {results['group_name']} ===")
    print(f"Number of queries   : {results['num_queries']}")
    print(f"Top-k               : {results['top_k']}")
    print(f"Average Precision@5 : {results['avg_precision_at_5']}")
    print(f"Average Recall@5    : {results['avg_recall_at_5']}")
    print(f"Average NDCG@5      : {results['avg_ndcg_at_5']}")


def print_comparison_table(bm25_results: Dict[str, Any], semantic_results: Dict[str, Any]) -> None:
    print("\n=== Baseline vs Proposed Retrieval Comparison ===")
    print("Method                    Precision@5   Recall@5   NDCG@5")
    print("----------------------------------------------------------")
    print(
        f"BM25 Baseline             "
        f"{bm25_results['avg_precision_at_5']:<13} "
        f"{bm25_results['avg_recall_at_5']:<9} "
        f"{bm25_results['avg_ndcg_at_5']}"
    )
    print(
        f"Semantic Pinecone         "
        f"{semantic_results['avg_precision_at_5']:<13} "
        f"{semantic_results['avg_recall_at_5']:<9} "
        f"{semantic_results['avg_ndcg_at_5']}"
    )


# =========================================================
# MAIN
# =========================================================
def main():
    print("=== Retrieval Evaluation Started ===")
    print(f"Using Pinecone index: {PINECONE_INDEX_NAME}")

    # Proposed method: MiniLM embeddings + Pinecone vector search
    semantic_combined_results = evaluate_keyword_retrieval(
        ALL_KEYWORD_QUERIES,
        top_k=TOP_K,
        group_name="all_queries_combined",
        retrieval_fn=query_semantic_pinecone,
        method_name="semantic_pinecone"
    )

    # Baseline method: BM25 keyword retrieval
    bm25_combined_results = evaluate_keyword_retrieval(
        ALL_KEYWORD_QUERIES,
        top_k=TOP_K,
        group_name="all_queries_combined",
        retrieval_fn=query_bm25,
        method_name="bm25_baseline"
    )

    
    final_results = {
        "top_k": TOP_K,
        "baseline_method": "BM25 keyword retrieval",
        "proposed_method": "MiniLM embeddings + Pinecone semantic vector search",
        "keyword_relevance_evaluation": {
            "bm25_baseline": bm25_combined_results,
            "semantic_pinecone": semantic_combined_results
        }
    }

    save_results(OUTPUT_PATH, final_results)

    print("\n=== Retrieval Evaluation Completed ===")

    print_keyword_summary(bm25_combined_results)
    print_keyword_summary(semantic_combined_results)

    print_comparison_table(bm25_combined_results, semantic_combined_results)

    print(f"\nDetailed results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()