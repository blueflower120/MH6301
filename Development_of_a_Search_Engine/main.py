import argparse
import time
from pathlib import Path

from search_engine import (
    DEFAULT_TOP_N,
    load_documents,
    load_tfidf_cache,
    open_whoosh_index,
    print_results,
    search_by_keywords,
    search_by_similar_reviews,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Main entry for the Philadelphia business search engine.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    build_parser = subparsers.add_parser(
        "build",
        help="Show how to build index artifacts before running search.",
    )
    build_parser.add_argument(
        "--show_command",
        action="store_true",
        help="Print the build command for the user.",
    )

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

    if args.mode == "build":
        print("Run the following command to build or rebuild the index artifacts:")
        print("python Development_of_a_Search_Engine\\build_index.py")
        return

    documents_path = script_dir / "business_documents.jsonl"
    index_dir = script_dir / "whoosh_index"
    tfidf_cache_dir = script_dir / "tfidf_cache"

    if not documents_path.exists():
        raise FileNotFoundError(
            "Search artifacts are missing. Run `python Development_of_a_Search_Engine\\build_index.py` first."
        )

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
