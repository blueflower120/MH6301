MIN_REVIEW_COUNT = 100
TOP_FAQ_COUNT = 8
EVIDENCE_PER_FAQ = 3
MAX_EVIDENCE_SENTENCE_LENGTH = 240
RANDOM_SEED = 42


TOPIC_KEYWORDS = {
    "service": [
        "service",
        "staff",
        "friendly",
        "helpful",
        "attentive",
        "rude",
        "manager",
        "server",
        "waiter",
        "waitress",
    ],
    "wait_time": [
        "wait",
        "waiting",
        "line",
        "busy",
        "crowded",
        "queue",
        "packed",
        "slow",
    ],
    "price": [
        "price",
        "prices",
        "expensive",
        "cheap",
        "cost",
        "value",
        "worth",
        "priced",
        "affordable",
    ],
    "parking": [
        "parking",
        "park",
        "garage",
        "lot",
        "street parking",
        "meter",
    ],
    "reservation": [
        "reservation",
        "reservations",
        "reserve",
        "book",
        "booking",
        "table",
    ],
    "food_quality": [
        "food",
        "delicious",
        "tasty",
        "fresh",
        "flavor",
        "menu",
        "dish",
        "meal",
        "taste",
    ],
    "portion_size": [
        "portion",
        "portions",
        "large",
        "small",
        "share",
        "sized",
        "huge",
        "generous",
    ],
    "atmosphere": [
        "atmosphere",
        "ambience",
        "ambiance",
        "music",
        "noisy",
        "quiet",
        "decor",
        "vibe",
        "environment",
    ],
    "cleanliness": [
        "clean",
        "dirty",
        "spotless",
        "messy",
        "bathroom",
        "hygiene",
        "sanitary",
    ],
    "location_access": [
        "location",
        "located",
        "area",
        "easy to find",
        "convenient",
        "walk",
        "walking",
        "accessible",
    ],
}


QUESTION_TEMPLATES = {
    "service": "How is the service here?",
    "wait_time": "Is there usually a long wait?",
    "price": "Is this place expensive?",
    "parking": "Is parking available?",
    "reservation": "Do I need a reservation?",
    "food_quality": "How is the food quality?",
    "portion_size": "Are the portion sizes generous?",
    "atmosphere": "What is the atmosphere like?",
    "cleanliness": "Is the place clean?",
    "location_access": "Is the location convenient to access?",
}


ANSWER_PREFIXES = {
    "service": "Reviews suggest the service is",
    "wait_time": "Reviews indicate the wait time is",
    "price": "Reviews suggest the pricing is",
    "parking": "Reviews suggest parking is",
    "reservation": "Reviews indicate reservations are",
    "food_quality": "Reviews suggest the food quality is",
    "portion_size": "Reviews suggest the portion sizes are",
    "atmosphere": "Reviews describe the atmosphere as",
    "cleanliness": "Reviews suggest cleanliness is",
    "location_access": "Reviews suggest the location is",
}
