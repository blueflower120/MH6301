import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib
from whoosh import index
from whoosh.analysis import StemmingAnalyzer
from whoosh.fields import ID, NUMERIC, STORED, TEXT, Schema
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


TOP_SNIPPET_LENGTH = 300


def load_businesses(businesses_path: Path):
    businesses = {}
    with businesses_path.open("r", encoding="utf-8") as infile:
        for line in infile:
            if not line.strip():
                continue
            business = json.loads(line)
            businesses[business["business_id"]] = business
    return businesses


def aggregate_reviews(reviews_path: Path):
    aggregated = {}
    with reviews_path.open("r", encoding="utf-8") as infile:
        for line in infile:
            if not line.strip():
                continue
            review = json.loads(line)
            business_id = review["business_id"]
            bucket = aggregated.setdefault(
                business_id,
                {
                    "review_count": 0,
                    "review_stars_sum": 0.0,
                    "reviews_text_parts": [],
                },
            )
            bucket["review_count"] += 1
            bucket["review_stars_sum"] += float(review.get("stars", 0.0))
            text = str(review.get("text", "")).strip()
            if text:
                bucket["reviews_text_parts"].append(text)
    return aggregated


def build_documents(businesses: dict, aggregated_reviews: dict):
    documents = []
    for doc_num, business_id in enumerate(sorted(businesses.keys())):
        business = businesses[business_id]
        review_data = aggregated_reviews.get(business_id, {})
        review_text = " ".join(review_data.get("reviews_text_parts", []))
        review_count = int(review_data.get("review_count", 0))
        average_review_stars = (
            review_data["review_stars_sum"] / review_count if review_count else 0.0
        )

        documents.append(
            {
                "doc_num": doc_num,
                "business_id": business_id,
                "name": str(business.get("name", "")).strip(),
                "city": str(business.get("city", "")).strip(),
                "state": str(business.get("state", "")).strip(),
                "categories": str(business.get("categories", "") or "").strip(),
                "business_stars": float(business.get("stars", 0.0)),
                "review_count": review_count,
                "average_review_stars": round(average_review_stars, 4),
                "review_snippet": review_text[:TOP_SNIPPET_LENGTH],
                "reviews_text": review_text,
            }
        )
    return documents


def write_documents(documents, output_path: Path):
    with output_path.open("w", encoding="utf-8") as outfile:
        for document in documents:
            outfile.write(json.dumps(document, ensure_ascii=False) + "\n")


def build_review_tfidf_cache(documents, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)

    review_texts = [document["reviews_text"] for document in documents]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(review_texts)

    vectorizer_path = cache_dir / "review_vectorizer.joblib"
    matrix_path = cache_dir / "review_tfidf_matrix.npz"
    mapping_path = cache_dir / "review_row_mapping.json"

    joblib.dump(vectorizer, vectorizer_path)
    sparse.save_npz(matrix_path, tfidf_matrix)

    row_mapping = {
        "doc_num_to_row": {str(document["doc_num"]): row_index for row_index, document in enumerate(documents)},
        "business_id_to_row": {
            document["business_id"]: row_index for row_index, document in enumerate(documents)
        },
    }
    mapping_path.write_text(json.dumps(row_mapping, indent=2, ensure_ascii=False), encoding="utf-8")

    return vectorizer_path, matrix_path, mapping_path, tfidf_matrix.shape


def create_schema():
    analyzer = StemmingAnalyzer()
    return Schema(
        doc_num=NUMERIC(stored=True, unique=True),
        business_id=ID(stored=True, unique=True),
        name=TEXT(stored=True, analyzer=analyzer, field_boost=3.0),
        city=ID(stored=True),
        state=ID(stored=True),
        categories=TEXT(stored=True, analyzer=analyzer),
        business_stars=NUMERIC(stored=True, decimal_places=4),
        review_count=NUMERIC(stored=True),
        average_review_stars=NUMERIC(stored=True, decimal_places=4),
        review_snippet=STORED,
    )


def prepare_index_directory(base_index_dir: Path):
    if not base_index_dir.exists():
        return base_index_dir

    try:
        shutil.rmtree(base_index_dir)
        return base_index_dir
    except PermissionError:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return base_index_dir.parent / f"{base_index_dir.name}_{timestamp}"


def build_whoosh_index(documents, index_dir: Path):
    index_dir.mkdir(parents=True, exist_ok=True)

    ix = index.create_in(index_dir, create_schema())
    writer = ix.writer(limitmb=256)
    for document in documents:
        writer.add_document(
            doc_num=document["doc_num"],
            business_id=document["business_id"],
            name=document["name"],
            city=document["city"],
            state=document["state"],
            categories=document["categories"],
            business_stars=document["business_stars"],
            review_count=document["review_count"],
            average_review_stars=document["average_review_stars"],
            review_snippet=document["review_snippet"],
        )
    writer.commit()


def write_summary(documents, output_path: Path, index_dir: Path, tfidf_cache_info: dict):
    businesses_with_reviews = sum(1 for document in documents if document["review_count"] > 0)
    summary = {
        "document_definition": "One business is indexed as one document. Each document contains the business name and the concatenated review text of that business.",
        "number_of_documents": len(documents),
        "businesses_with_reviews": businesses_with_reviews,
        "index_directory": str(index_dir),
        "stored_fields": [
            "doc_num",
            "business_id",
            "name",
            "city",
            "state",
            "categories",
            "business_stars",
            "review_count",
            "average_review_stars",
            "review_snippet",
        ],
        "indexed_text_fields": ["name", "categories"],
        "reviews_text_storage": "Full aggregated review text is stored in business_documents.jsonl for later similar-review search.",
        "analyzer": "Whoosh StemmingAnalyzer",
        "tfidf_cache": tfidf_cache_info,
    }
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    script_dir = Path(__file__).resolve().parent
    data_sampling_dir = script_dir.parent / "Dataset_Analysis" / "Data_Sampling"

    businesses_path = data_sampling_dir / "philadelphia_businesses.json"
    reviews_path = data_sampling_dir / "philadelphia_reviews.json"

    if not businesses_path.exists():
        raise FileNotFoundError(f"Sampled businesses file not found: {businesses_path}")
    if not reviews_path.exists():
        raise FileNotFoundError(f"Sampled reviews file not found: {reviews_path}")

    documents_output_path = script_dir / "business_documents.jsonl"
    summary_output_path = script_dir / "index_summary.json"
    index_dir = prepare_index_directory(script_dir / "whoosh_index")
    tfidf_cache_dir = script_dir / "tfidf_cache"

    print("Loading sampled businesses...")
    businesses = load_businesses(businesses_path)

    print("Aggregating reviews by business...")
    aggregated_reviews = aggregate_reviews(reviews_path)

    print("Building business-level documents...")
    documents = build_documents(businesses, aggregated_reviews)

    print("Writing aggregated documents...")
    write_documents(documents, documents_output_path)

    print("Creating Whoosh index...")
    build_whoosh_index(documents, index_dir)

    print("Building TF-IDF cache for similar review search...")
    vectorizer_path, matrix_path, mapping_path, matrix_shape = build_review_tfidf_cache(
        documents, tfidf_cache_dir
    )

    print("Writing index summary...")
    write_summary(
        documents,
        summary_output_path,
        index_dir,
        {
            "vectorizer_path": str(vectorizer_path),
            "matrix_path": str(matrix_path),
            "mapping_path": str(mapping_path),
            "matrix_shape": list(matrix_shape),
        },
    )

    print("Index build complete.")
    print(f"Documents saved to: {documents_output_path}")
    print(f"Whoosh index saved to: {index_dir}")
    print(f"Summary saved to: {summary_output_path}")


if __name__ == "__main__":
    main()
