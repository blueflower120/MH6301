import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
WHITESPACE_PATTERN = re.compile(r"\s+")

NEGATIVE_MARKERS = {
    "bad",
    "terrible",
    "awful",
    "worst",
    "poor",
    "slow",
    "rude",
    "dirty",
    "disappointing",
    "disappointed",
    "overpriced",
    "expensive",
    "cold",
    "bland",
    "burnt",
    "unfriendly",
    "mediocre",
    "crowded",
    "noisy",
    "hard",
    "difficult",
    "limited",
    "wait",
    "waiting",
    "late",
}

MAX_REVIEW_STARS = 3.0
TOPIC_WINDOW_SIZE = 8
MAX_TOPICS_PER_SENTENCE = 2

COMPLAINT_TOPICS = {
    "service": ["service", "staff", "server", "waiter", "waitress", "manager", "rude", "attitude"],
    "wait_time": ["wait", "waiting", "slow", "line", "queue", "busy", "crowded", "late"],
    "price": ["price", "prices", "expensive", "overpriced", "cost", "worth"],
    "cleanliness": ["dirty", "clean", "messy", "bathroom", "hygiene", "sanitary"],
    "parking": ["parking", "park", "garage", "lot", "street parking"],
    "food_quality": ["food", "dish", "meal", "taste", "flavor", "cold", "burnt", "bland", "stale"],
}


def parse_args():
    parser = argparse.ArgumentParser(description="Extract complaint sentences from Philadelphia Yelp reviews.")
    parser.add_argument(
        "--business_id",
        type=str,
        default=None,
        help="Optional business ID. If omitted, the tool scans the full sampled dataset.",
    )
    parser.add_argument(
        "--max_sentences",
        type=int,
        default=50,
        help="Maximum number of complaint sentences to save.",
    )
    return parser.parse_args()


def normalize_text(text: str):
    return WHITESPACE_PATTERN.sub(" ", str(text).strip())


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as infile:
        for line in infile:
            if line.strip():
                yield json.loads(line)


def load_business_map(path: Path):
    business_map = {}
    for business in load_jsonl(path):
        business_map[business["business_id"]] = business
    return business_map


def split_review_into_sentences(text: str):
    cleaned = normalize_text(text)
    if not cleaned:
        return []
    return [sentence for sentence in SENTENCE_SPLIT_PATTERN.split(cleaned) if len(sentence) >= 20]


def contains_negative_marker(sentence: str):
    sentence_lower = sentence.lower()
    return any(marker in sentence_lower for marker in NEGATIVE_MARKERS)


def tokenize(sentence: str):
    return re.findall(r"[a-z]+", sentence.lower())


def find_negative_positions(tokens):
    return [index for index, token in enumerate(tokens) if token in NEGATIVE_MARKERS]


def keyword_matches_tokens(keyword: str, tokens, start_index: int, end_index: int):
    keyword_tokens = keyword.lower().split()
    keyword_length = len(keyword_tokens)
    for index in range(start_index, end_index - keyword_length + 1):
        if tokens[index : index + keyword_length] == keyword_tokens:
            return True
    return False


def detect_topics(sentence: str):
    tokens = tokenize(sentence)
    negative_positions = find_negative_positions(tokens)
    if not negative_positions:
        return []

    topic_scores = {}
    for topic, keywords in COMPLAINT_TOPICS.items():
        score = 0
        for negative_position in negative_positions:
            window_start = max(0, negative_position - TOPIC_WINDOW_SIZE)
            window_end = min(len(tokens), negative_position + TOPIC_WINDOW_SIZE + 1)
            for keyword in keywords:
                if keyword_matches_tokens(keyword, tokens, window_start, window_end):
                    score += 1
        if score > 0:
            topic_scores[topic] = score

    ranked_topics = sorted(topic_scores.items(), key=lambda item: item[1], reverse=True)
    return [topic for topic, _ in ranked_topics[:MAX_TOPICS_PER_SENTENCE]]


def extract_complaints(reviews, business_map, max_sentences: int):
    extracted = []
    topic_counts = Counter()
    business_counts = Counter()

    for review in reviews:
        if float(review.get("stars", 0.0)) > MAX_REVIEW_STARS:
            continue

        business_id = review["business_id"]
        business = business_map.get(business_id, {})
        for sentence in split_review_into_sentences(review.get("text", "")):
            if not contains_negative_marker(sentence):
                continue

            matched_topics = detect_topics(sentence)
            if not matched_topics:
                continue

            extracted.append(
                {
                    "business_id": business_id,
                    "business_name": business.get("name", ""),
                    "review_id": review.get("review_id", ""),
                    "stars": review.get("stars", 0),
                    "topics": matched_topics,
                    "sentence": sentence,
                }
            )
            business_counts[business_id] += 1
            topic_counts.update(matched_topics)

    extracted.sort(key=lambda item: (len(item["topics"]), -float(item["stars"])), reverse=True)
    return extracted[:max_sentences], topic_counts, business_counts


def main():
    args = parse_args()

    script_dir = Path(__file__).resolve().parent
    data_sampling_dir = script_dir.parent / "Dataset_Analysis" / "Data_Sampling"
    businesses_path = data_sampling_dir / "philadelphia_businesses.json"
    reviews_path = data_sampling_dir / "philadelphia_reviews.json"

    if not businesses_path.exists():
        raise FileNotFoundError(f"Sampled businesses file not found: {businesses_path}")
    if not reviews_path.exists():
        raise FileNotFoundError(f"Sampled reviews file not found: {reviews_path}")

    print("Loading Philadelphia businesses...")
    business_map = load_business_map(businesses_path)

    print("Scanning reviews for complaint sentences...")
    filtered_reviews = []
    for review in load_jsonl(reviews_path):
        if args.business_id and review["business_id"] != args.business_id:
            continue
        filtered_reviews.append(review)

    extracted, topic_counts, business_counts = extract_complaints(
        filtered_reviews, business_map, args.max_sentences
    )

    output_path = script_dir / "complaint_sentences.json"
    summary_path = script_dir / "complaint_summary.json"

    output_path.write_text(json.dumps(extracted, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_payload = {
        "business_filter": args.business_id,
        "scanned_review_count": len(filtered_reviews),
        "saved_sentence_count": len(extracted),
        "topic_counts": dict(topic_counts.most_common()),
        "top_businesses_by_complaints": [
            {
                "business_id": business_id,
                "business_name": business_map.get(business_id, {}).get("name", ""),
                "complaint_sentence_count": count,
            }
            for business_id, count in business_counts.most_common(10)
        ],
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Saved Complaint Sentences:", len(extracted))
    print("Most Common Complaint Topics:")
    for topic, count in topic_counts.most_common():
        print(f"  {topic}: {count}")
    print()
    if summary_payload["top_businesses_by_complaints"]:
        print("Top Businesses by Complaint Sentences:")
        for item in summary_payload["top_businesses_by_complaints"][:5]:
            print(
                f"  {item['business_name']} ({item['business_id']}): "
                f"{item['complaint_sentence_count']}"
            )
        print()

    print(f"Complaint sentences saved to: {output_path}")
    print(f"Complaint summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
