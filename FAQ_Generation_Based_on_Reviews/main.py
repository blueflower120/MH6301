import json
import random
from collections import Counter
from pathlib import Path

from config import MIN_REVIEW_COUNT, RANDOM_SEED
from faq_generator import generate_faqs


def load_jsonl(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as infile:
        for line in infile:
            if not line.strip():
                continue
            records.append(json.loads(line))
    return records


def save_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def count_reviews_by_business(reviews):
    counts = Counter()
    for review in reviews:
        counts[review["business_id"]] += 1
    return counts


def select_business(businesses, review_counts):
    eligible_businesses = [
        business
        for business in businesses
        if review_counts[business["business_id"]] > MIN_REVIEW_COUNT
    ]
    if not eligible_businesses:
        raise ValueError(
            f"No business has more than {MIN_REVIEW_COUNT} reviews in the sampled dataset."
        )

    random.seed(RANDOM_SEED)
    selected_business = random.choice(eligible_businesses)
    return selected_business, len(eligible_businesses)


def collect_business_reviews(reviews, business_id: str):
    return [review for review in reviews if review["business_id"] == business_id]


def main():
    script_dir = Path(__file__).resolve().parent
    data_sampling_dir = script_dir.parent / "Dataset_Analysis" / "Data_Sampling"

    businesses_path = data_sampling_dir / "philadelphia_businesses.json"
    reviews_path = data_sampling_dir / "philadelphia_reviews.json"

    if not businesses_path.exists():
        raise FileNotFoundError(f"Sampled businesses file not found: {businesses_path}")
    if not reviews_path.exists():
        raise FileNotFoundError(f"Sampled reviews file not found: {reviews_path}")

    print("Loading sampled Philadelphia businesses...")
    businesses = load_jsonl(businesses_path)

    print("Loading sampled Philadelphia reviews...")
    reviews = load_jsonl(reviews_path)

    print("Counting reviews for each business...")
    review_counts = count_reviews_by_business(reviews)

    print("Selecting one business for FAQ generation...")
    selected_business, eligible_business_count = select_business(businesses, review_counts)

    print("Collecting all reviews for the selected business...")
    business_reviews = collect_business_reviews(reviews, selected_business["business_id"])

    print("Generating FAQs from reviews...")
    faq_result = generate_faqs(business_reviews)

    selected_business_output = script_dir / "selected_business.json"
    reviews_output = script_dir / "business_reviews.json"
    faq_output = script_dir / "faq_output.json"

    selected_business_payload = {
        "business_id": selected_business["business_id"],
        "name": selected_business.get("name", ""),
        "city": selected_business.get("city", ""),
        "state": selected_business.get("state", ""),
        "categories": selected_business.get("categories", ""),
        "stars": selected_business.get("stars", 0.0),
        "review_count_in_sampled_dataset": len(business_reviews),
        "eligible_businesses_over_threshold": eligible_business_count,
        "selection_threshold": MIN_REVIEW_COUNT,
        "random_seed": RANDOM_SEED,
    }

    faq_payload = {
        "selected_business": selected_business_payload,
        "generation_summary": {
            "sentence_count": faq_result["sentence_count"],
            "detected_topic_count": faq_result["detected_topic_count"],
            "generated_faq_count": len(faq_result["faqs"]),
        },
        "faqs": faq_result["faqs"],
    }

    save_json(selected_business_output, selected_business_payload)
    save_json(reviews_output, business_reviews)
    save_json(faq_output, faq_payload)

    print("Selected Business:", selected_business_payload["name"])
    print("Business ID:", selected_business_payload["business_id"])
    print("Review Count:", selected_business_payload["review_count_in_sampled_dataset"])
    print("Generated FAQ Count:", len(faq_result["faqs"]))
    print()

    for faq in faq_result["faqs"]:
        print("Question:", faq["question"])
        print("Answer:", faq["answer"])
        print("Mention Count:", faq["mention_count"])
        if faq["evidence"]:
            print("Evidence:", faq["evidence"][0])
        print()

    print(f"Selected business summary saved to: {selected_business_output}")
    print(f"Business reviews saved to: {reviews_output}")
    print(f"FAQ results saved to: {faq_output}")


if __name__ == "__main__":
    main()
