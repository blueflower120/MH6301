import json
from pathlib import Path


TARGET_CITY = "Philadelphia"


def sample_businesses(business_input_path: Path, business_output_path: Path, target_city: str):
    business_ids = set()
    business_count = 0
    business_stars_sum = 0.0

    with business_input_path.open("r", encoding="utf-8") as infile, business_output_path.open(
        "w", encoding="utf-8"
    ) as outfile:
        for line in infile:
            if not line.strip():
                continue

            business = json.loads(line)
            city = str(business.get("city", "")).strip().lower()
            if city != target_city.lower():
                continue

            outfile.write(json.dumps(business, ensure_ascii=False) + "\n")
            business_ids.add(business["business_id"])
            business_count += 1
            business_stars_sum += float(business.get("stars", 0.0))

    average_business_stars = business_stars_sum / business_count if business_count else 0.0
    return business_ids, business_count, average_business_stars


def sample_reviews(review_input_path: Path, review_output_path: Path, business_ids: set[str]):
    review_count = 0
    review_stars_sum = 0.0

    with review_input_path.open("r", encoding="utf-8") as infile, review_output_path.open(
        "w", encoding="utf-8"
    ) as outfile:
        for line in infile:
            if not line.strip():
                continue

            review = json.loads(line)
            if review.get("business_id") not in business_ids:
                continue

            outfile.write(json.dumps(review, ensure_ascii=False) + "\n")
            review_count += 1
            review_stars_sum += float(review.get("stars", 0.0))

    average_review_stars = review_stars_sum / review_count if review_count else 0.0
    return review_count, average_review_stars


def build_summary(
    metropolitan_area: str,
    business_count: int,
    review_count: int,
    average_business_stars: float,
    average_review_stars: float,
):
    average_reviews_per_business = review_count / business_count if business_count else 0.0
    return {
        "metropolitan_area": metropolitan_area,
        "number_of_businesses": business_count,
        "number_of_reviews": review_count,
        "average_reviews_per_business": round(average_reviews_per_business, 4),
        "average_business_stars": round(average_business_stars, 4),
        "average_review_stars": round(average_review_stars, 4),
    }


def print_summary(summary: dict):
    print("Sampled Metropolitan Area:", summary["metropolitan_area"])
    print("Number of Businesses:", summary["number_of_businesses"])
    print("Number of Reviews:", summary["number_of_reviews"])
    print("Average Reviews per Business:", summary["average_reviews_per_business"])
    print("Average Business Stars:", summary["average_business_stars"])
    print("Average Review Stars:", summary["average_review_stars"])


def main():
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parents[1]
    dataset_dir = project_root / "Dataset"

    business_input_path = dataset_dir / "yelp_academic_dataset_business.json"
    review_input_path = dataset_dir / "yelp_academic_dataset_review.json"

    business_output_path = script_dir / "philadelphia_businesses.json"
    review_output_path = script_dir / "philadelphia_reviews.json"
    summary_output_path = script_dir / "sampling_summary.json"

    if not business_input_path.exists():
        raise FileNotFoundError(f"Business dataset not found: {business_input_path}")
    if not review_input_path.exists():
        raise FileNotFoundError(f"Review dataset not found: {review_input_path}")

    print(f"Sampling businesses for {TARGET_CITY}...")
    business_ids, business_count, average_business_stars = sample_businesses(
        business_input_path, business_output_path, TARGET_CITY
    )

    print(f"Sampling reviews for {TARGET_CITY}...")
    review_count, average_review_stars = sample_reviews(
        review_input_path, review_output_path, business_ids
    )

    summary = build_summary(
        metropolitan_area=TARGET_CITY,
        business_count=business_count,
        review_count=review_count,
        average_business_stars=average_business_stars,
        average_review_stars=average_review_stars,
    )

    summary_output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print_summary(summary)
    print(f"Business subset saved to: {business_output_path}")
    print(f"Review subset saved to: {review_output_path}")
    print(f"Summary saved to: {summary_output_path}")


if __name__ == "__main__":
    main()
