
import re

SPAM_KEYWORDS = [
    "click here",
    "you won",
    "you have won",
    "won a prize",
    "claim your prize",
    "claim now",
    "free gift",
    "congratulations",
    "cash prize",
    "limited offer",
    "this link",
    "winner",
    "free entry",
    "bank account",
    "account suspended",
    "verify your information",
    "click here",
    "confirm your password",
    "update your payment",
    "account has been blocked",
"your account is suspended",
"bank account has been suspended",
"verify your account",
"verify your bank account",
"unusual activity",
"security alert",
"confirm your identity",
"provide your personal information",
]


def analyze_keywords(message):

    message = message.lower()

    detected_keywords = []

    for keyword in SPAM_KEYWORDS:

        pattern = (
            r"(?<!\w)"
            + re.escape(keyword)
            + r"(?!\w)"
        )

        if re.search(pattern, message):
            detected_keywords.append(keyword)

    return {
        "detected_keywords": detected_keywords,
        "keyword_count": len(detected_keywords)
    }
