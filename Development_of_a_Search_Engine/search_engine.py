import argparse
import json
import time
from pathlib import Path

import joblib
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from whoosh import index
from whoosh.qparser import QueryParser


DEFAULT_TOP_N = 10


def load_documents(documents_path: Path):
    documents = []
    business_id_to_doc = {}

    with documents_path.open("r", encoding="utf-8") as infile:
        for line in infile:
            if not line.strip():
                continue
            document = json.loads(line)
            documents.append(document)
            business_id_to_doc[document["business_id"]] = document

    return documents, business_id_to_doc


def open_whoosh_index(index_dir: Path):
    if not index.exists_in(index_dir):
        raise FileNotFoundError(f"Whoosh index not found in: {index_dir}")
    return index.open_dir(index_dir)


def load_tfidf_cache(cache_dir: Path):
    vectorizer_path = cache_dir / "review_vectorizer.joblib"
    matrix_path = cache_dir / "review_tfidf_matrix.npz"
    mapping_path = cache_dir / "review_row_mapping.json"

    if not vectorizer_path.exists():
        raise FileNotFoundError(f"TF-IDF vectorizer cache not found: {vectorizer_path}")
    if not matrix_path.exists():
        raise FileNotFoundError(f"TF-IDF matrix cache not found: {matrix_path}")
    if not mapping_path.exists():
        raise FileNotFoundError(f"TF-IDF row mapping cache not found: {mapping_path}")

    vectorizer = joblib.load(vectorizer_path)
    matrix = sparse.load_npz(matrix_path)
    row_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    return vectorizer, matrix, row_mapping


def format_keyword_results(results):
    formatted = []
    for rank, hit in enumerate(results, start=1):
        formatted.append(
            {
                "rank": rank,
                "score": round(float(hit.score), 4),
                "docID": hit["doc_num"],
                "business_id": hit["business_id"],
                "name": hit["name"],
                "city": hit["city"],
                "state": hit["state"],
                "categories": hit["categories"],
                "snippet": hit.get("review_snippet", ""),
            }
        )
    return formatted


def search_by_keywords(ix, query_text: str, top_n: int):
    with ix.searcher() as searcher:
        parser = QueryParser("name", ix.schema)
        query = parser.parse(query_text)
        results = searcher.search(query, limit=top_n)
        return format_keyword_results(results)


def format_similar_review_results(documents, similarity_scores, source_business_id: str, top_n: int):
    ranked_pairs = sorted(
        enumerate(similarity_scores),
        key=lambda item: item[1],
        reverse=True,
    )

    formatted = []
    rank = 1
    for doc_index, score in ranked_pairs:
        document = documents[doc_index]
        if document["business_id"] == source_business_id:
            continue
        formatted.append(
            {
                "rank": rank,
                "score": round(float(score), 4),
                "docID": document["doc_num"],
                "business_id": document["business_id"],
                "name": document["name"],
                "city": document["city"],
                "state": document["state"],
                "categories": document["categories"],
                "review_count": document["review_count"],
                "snippet": document["review_snippet"],
            }
        )
        rank += 1
        if len(formatted) >= top_n:
            break

    return formatted


def search_by_similar_reviews(
    documents,
    business_id_to_doc,
    tfidf_matrix,
    row_mapping: dict,
    source_business_id: str,
    top_n: int,
):
    source_document = business_id_to_doc.get(source_business_id)
    if source_document is None:
        raise ValueError(f"Business ID not found: {source_business_id}")

    source_row = row_mapping["business_id_to_row"].get(source_business_id)
    if source_row is None:
        raise ValueError(f"Business ID not found in TF-IDF cache: {source_business_id}")

    similarity_scores = cosine_similarity(tfidf_matrix[source_row], tfidf_matrix).flatten()
    return format_similar_review_results(documents, similarity_scores, source_business_id, top_n)


def print_results(mode: str, results, elapsed_seconds: float):
    print(f"Mode: {mode}")
    print(f"Returned Results: {len(results)}")
    print(f"Query Time: {elapsed_seconds:.4f} seconds")
    print()

    for result in results:
        print(f"Rank: {result['rank']}")
        print(f"Score: {result['score']}")
        print(f"docID: {result['docID']}")
        print(f"Business ID: {result['business_id']}")
        print(f"Name: {result['name']}")
        print(f"Location: {result['city']}, {result['state']}")
        if "review_count" in result:
            print(f"Review Count: {result['review_count']}")
        print(f"Categories: {result['categories']}")
        print(f"Snippet: {result['snippet']}")
        print()


def parse_args():
    parser = argparse.ArgumentParser(description="Search engine for Philadelphia Yelp businesses.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    keyword_parser = subparsers.add_parser("keyword", help="Search businesses by keywords in their names.")
    keyword_parser.add_argument("query", type=str, help="Keyword query for business name search.")
    keyword_parser.add_argument("--top_n", type=int, default=DEFAULT_TOP_N, help="Number of results to return.")

    similar_parser = subparsers.add_parser(
        "similar_reviews",
        help="Search businesses with reviews similar to a given business.",
    )
    similar_parser.add_argument("business_id", type=str, help="Business ID used as the source business.")
    similar_parser.add_argument("--top_n", type=int, default=DEFAULT_TOP_N, help="Number of results to return.")

    return parser.parse_args()


def main():
    args = parse_args()

    script_dir = Path(__file__).resolve().parent
    documents_path = script_dir / "business_documents.jsonl"
    index_dir = script_dir / "whoosh_index"
    tfidf_cache_dir = script_dir / "tfidf_cache"

    if not documents_path.exists():
        raise FileNotFoundError(f"Business documents file not found: {documents_path}")

    documents, business_id_to_doc = load_documents(documents_path)

    if args.mode == "keyword":
        ix = open_whoosh_index(index_dir)
        start_time = time.perf_counter()
        results = search_by_keywords(ix, args.query, args.top_n)
        elapsed_seconds = time.perf_counter() - start_time
        print_results("keyword", results, elapsed_seconds)
        return

    if args.mode == "similar_reviews":
        start_time = time.perf_counter()
        _, tfidf_matrix, row_mapping = load_tfidf_cache(tfidf_cache_dir)
        results = search_by_similar_reviews(
            documents,
            business_id_to_doc,
            tfidf_matrix,
            row_mapping,
            args.business_id,
            args.top_n,
        )
        elapsed_seconds = time.perf_counter() - start_time
        print_results("similar_reviews", results, elapsed_seconds)


if __name__ == "__main__":
    main()
