import json
import random
import re
from collections import Counter
from pathlib import Path

from nltk.stem import LancasterStemmer, PorterStemmer


MIN_REVIEW_COUNT = 50
TOP_N_WORDS = 20
RANDOM_SEED = 42
TOKEN_PATTERN = re.compile(r"[a-z]+")
STOPWORDS = {
    "a",
    "about",
    "after",
    "again",
    "all",
    "also",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "done",
    "down",
    "during",
    "each",
    "even",
    "few",
    "for",
    "from",
    "further",
    "get",
    "got",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "d",
    "ll",
    "m",
    "re",
    "s",
    "t",
    "ve",
}


def load_businesses(businesses_path: Path):
    businesses = {}
    with businesses_path.open("r", encoding="utf-8") as infile:
        for line in infile:
            if not line.strip():
                continue
            business = json.loads(line)
            businesses[business["business_id"]] = business
    return businesses


def count_reviews_per_business(reviews_path: Path):
    counts = Counter()
    with reviews_path.open("r", encoding="utf-8") as infile:
        for line in infile:
            if not line.strip():
                continue
            review = json.loads(line)
            counts[review["business_id"]] += 1
    return counts


def select_business(review_counts: Counter, businesses: dict):
    eligible_ids = [
        business_id
        for business_id, count in review_counts.items()
        if count >= MIN_REVIEW_COUNT and business_id in businesses
    ]
    if not eligible_ids:
        raise ValueError(
            f"No business has at least {MIN_REVIEW_COUNT} reviews in the sampled dataset."
        )

    random.seed(RANDOM_SEED)
    selected_business_id = random.choice(eligible_ids)
    selected_business = businesses[selected_business_id]
    return selected_business, review_counts[selected_business_id], len(eligible_ids)


def collect_reviews_for_business(reviews_path: Path, business_id: str):
    reviews = []
    texts = []

    with reviews_path.open("r", encoding="utf-8") as infile:
        for line in infile:
            if not line.strip():
                continue
            review = json.loads(line)
            if review["business_id"] != business_id:
                continue
            reviews.append(review)
            texts.append(review.get("text", ""))

    return reviews, texts


def tokenize(texts: list[str]):
    tokens = []
    for text in texts:
        for token in TOKEN_PATTERN.findall(text.lower()):
            if len(token) < 2 or token in STOPWORDS:
                continue
            tokens.append(token)
    return tokens


def stem_tokens(tokens: list[str], stemmer):
    return [stemmer.stem(token) for token in tokens]


def summarize_frequency(tokens: list[str], top_n: int):
    frequency = Counter(tokens)
    return {
        "total_tokens": len(tokens),
        "unique_tokens": len(frequency),
        "top_words": [
            {"word": word, "count": count} for word, count in frequency.most_common(top_n)
        ],
    }


def save_json(output_path: Path, payload):
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    script_dir = Path(__file__).resolve().parent
    data_sampling_dir = script_dir.parent / "Data_Sampling"

    businesses_path = data_sampling_dir / "philadelphia_businesses.json"
    reviews_path = data_sampling_dir / "philadelphia_reviews.json"

    if not businesses_path.exists():
        raise FileNotFoundError(f"Sampled businesses file not found: {businesses_path}")
    if not reviews_path.exists():
        raise FileNotFoundError(f"Sampled reviews file not found: {reviews_path}")

    print("Loading sampled Philadelphia businesses...")
    businesses = load_businesses(businesses_path)

    print("Counting reviews per business...")
    review_counts = count_reviews_per_business(reviews_path)

    print("Selecting one business for B1...")
    selected_business, selected_review_count, eligible_business_count = select_business(
        review_counts, businesses
    )

    print("Collecting all reviews for the selected business...")
    selected_reviews, review_texts = collect_reviews_for_business(
        reviews_path, selected_business["business_id"]
    )

    print("Running tokenization and stemming experiments...")
    original_tokens = tokenize(review_texts)
    porter_tokens = stem_tokens(original_tokens, PorterStemmer())
    lancaster_tokens = stem_tokens(original_tokens, LancasterStemmer())

    result_summary = {
        "selected_business": {
            "business_id": selected_business["business_id"],
            "name": selected_business.get("name", ""),
            "city": selected_business.get("city", ""),
            "state": selected_business.get("state", ""),
            "stars": selected_business.get("stars", 0.0),
            "review_count_in_sampled_dataset": selected_review_count,
        },
        "selection_rule": {
            "minimum_review_count": MIN_REVIEW_COUNT,
            "eligible_businesses": eligible_business_count,
            "random_seed": RANDOM_SEED,
        },
        "experiments": {
            "without_stemming": summarize_frequency(original_tokens, TOP_N_WORDS),
            "porter_stemming": summarize_frequency(porter_tokens, TOP_N_WORDS),
            "lancaster_stemming": summarize_frequency(lancaster_tokens, TOP_N_WORDS),
        },
    }

    selected_business_output = script_dir / "selected_business.json"
    selected_reviews_output = script_dir / "B1_reviews.json"
    frequency_output = script_dir / "word_frequency_summary.json"

    save_json(selected_business_output, result_summary["selected_business"])
    save_json(selected_reviews_output, selected_reviews)
    save_json(frequency_output, result_summary)

    print("Selected Business:", result_summary["selected_business"]["name"])
    print("Business ID:", result_summary["selected_business"]["business_id"])
    print("Number of Reviews in B1:", selected_review_count)
    print("Eligible Businesses (>= minimum review count):", eligible_business_count)
    print()
    print("Top words without stemming:")
    for item in result_summary["experiments"]["without_stemming"]["top_words"]:
        print(f"  {item['word']}: {item['count']}")
    print()
    print("Top words with Porter stemming:")
    for item in result_summary["experiments"]["porter_stemming"]["top_words"]:
        print(f"  {item['word']}: {item['count']}")
    print()
    print("Top words with Lancaster stemming:")
    for item in result_summary["experiments"]["lancaster_stemming"]["top_words"]:
        print(f"  {item['word']}: {item['count']}")
    print()
    print(f"Selected business summary saved to: {selected_business_output}")
    print(f"B1 review dataset saved to: {selected_reviews_output}")
    print(f"Word frequency summary saved to: {frequency_output}")


if __name__ == "__main__":
    main()
