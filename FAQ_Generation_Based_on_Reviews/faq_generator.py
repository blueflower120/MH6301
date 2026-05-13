import re
from collections import Counter, defaultdict

from config import (
    ANSWER_PREFIXES,
    EVIDENCE_PER_FAQ,
    MAX_EVIDENCE_SENTENCE_LENGTH,
    QUESTION_TEMPLATES,
    TOP_FAQ_COUNT,
    TOPIC_KEYWORDS,
)


SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_text(text: str):
    return WHITESPACE_PATTERN.sub(" ", str(text).strip())


def split_into_sentences(reviews):
    sentences = []
    for review in reviews:
        review_text = normalize_text(review.get("text", ""))
        if not review_text:
            continue
        for sentence in SENTENCE_SPLIT_PATTERN.split(review_text):
            cleaned_sentence = normalize_text(sentence)
            if len(cleaned_sentence) < 20:
                continue
            sentences.append(cleaned_sentence)
    return sentences


def sentence_matches_topic(sentence: str, keywords: list[str]):
    sentence_lower = sentence.lower()
    matched_keywords = []
    for keyword in keywords:
        if keyword in sentence_lower:
            matched_keywords.append(keyword)
    return matched_keywords


def detect_topics(sentences):
    topic_matches = defaultdict(list)

    for sentence in sentences:
        for topic, keywords in TOPIC_KEYWORDS.items():
            matched_keywords = sentence_matches_topic(sentence, keywords)
            if not matched_keywords:
                continue

            topic_matches[topic].append(
                {
                    "sentence": sentence,
                    "matched_keywords": matched_keywords,
                }
            )

    return topic_matches


def rank_topics(topic_matches):
    topic_scores = Counter()
    for topic, matches in topic_matches.items():
        keyword_diversity = len(
            {
                keyword
                for match in matches
                for keyword in match["matched_keywords"]
            }
        )
        topic_scores[topic] = len(matches) + keyword_diversity

    ranked_topics = [topic for topic, _ in topic_scores.most_common(TOP_FAQ_COUNT)]
    return ranked_topics


def trim_sentence(sentence: str, max_length: int):
    if len(sentence) <= max_length:
        return sentence
    return sentence[: max_length - 3].rstrip() + "..."


def collect_evidence(matches, top_k: int):
    ranked_matches = sorted(
        matches,
        key=lambda item: (len(item["matched_keywords"]), len(item["sentence"])),
        reverse=True,
    )

    evidence = []
    seen_sentences = set()
    for match in ranked_matches:
        sentence = match["sentence"]
        if sentence in seen_sentences:
            continue
        evidence.append(trim_sentence(sentence, MAX_EVIDENCE_SENTENCE_LENGTH))
        seen_sentences.add(sentence)
        if len(evidence) >= top_k:
            break

    return evidence


def summarize_sentiment(evidence_sentences):
    positive_markers = {
        "good",
        "great",
        "excellent",
        "friendly",
        "helpful",
        "clean",
        "fresh",
        "love",
        "amazing",
        "delicious",
        "easy",
        "convenient",
        "worth",
        "generous",
    }
    negative_markers = {
        "bad",
        "slow",
        "rude",
        "dirty",
        "expensive",
        "hard",
        "difficult",
        "crowded",
        "busy",
        "noisy",
        "small",
        "limited",
        "long",
        "wait",
    }

    positive_hits = 0
    negative_hits = 0
    for sentence in evidence_sentences:
        sentence_lower = sentence.lower()
        positive_hits += sum(1 for marker in positive_markers if marker in sentence_lower)
        negative_hits += sum(1 for marker in negative_markers if marker in sentence_lower)

    if positive_hits > negative_hits:
        return "generally positive"
    if negative_hits > positive_hits:
        return "mixed to negative"
    return "mixed"


def build_answer(topic: str, evidence_sentences):
    prefix = ANSWER_PREFIXES[topic]
    sentiment_summary = summarize_sentiment(evidence_sentences)
    return f"{prefix} {sentiment_summary}, based on repeated customer comments."


def build_faq_item(topic: str, topic_matches):
    evidence = collect_evidence(topic_matches[topic], EVIDENCE_PER_FAQ)
    return {
        "topic": topic,
        "question": QUESTION_TEMPLATES[topic],
        "answer": build_answer(topic, evidence),
        "evidence": evidence,
        "mention_count": len(topic_matches[topic]),
    }


def generate_faqs(reviews):
    sentences = split_into_sentences(reviews)
    topic_matches = detect_topics(sentences)
    ranked_topics = rank_topics(topic_matches)

    faqs = [build_faq_item(topic, topic_matches) for topic in ranked_topics]
    return {
        "sentence_count": len(sentences),
        "detected_topic_count": len(topic_matches),
        "faqs": faqs,
    }
