"""
NLP Assignment 1 - Refactored Version
Same output, different approach:
  Original : sequential re.sub() chain + list comprehension filter
  Refactored: functools.reduce() pipeline + generator expression filter
"""

import re
from functools import reduce

# ─── TASK 1: Theory (unchanged - markdown answers) ───────────────────────────
# Q1. "Love" vs "love" — treated as different tokens by NLP; lowercasing fixes this.
# Q2. Without stopword removal: noisy data, slows processing, hurts model accuracy.
# Q3. Harmful stopword removal: (1) Sentiment – "not happy" → "happy". (2) Chatbot – "What is your name?" → "name"
# Q4. Stemming = fast, cuts word endings (may not produce real words).
#     Lemmatization = uses grammar rules, always gives real base words.

# ─── TASK 2: Advanced Preprocessing (refactored) ─────────────────────────────

# Each step is a standalone function — compose them via reduce()
def _to_lower(text):           return text.lower()
def _remove_urls(text):        return re.sub(r"http\S+|www\S+|https\S+", "", text)
def _remove_emails(text):      return re.sub(r"\S+@\S+", "", text)
def _remove_numbers(text):     return re.sub(r"\d+", "", text)
def _collapse_repeats(text):   return re.sub(r"(.)\1{2,}", r"\1\1", text)
def _remove_specials(text):    return re.sub(r"[^a-z\s]", "", text)
def _strip_spaces(text):       return re.sub(r"\s+", " ", text).strip()

# All cleaning steps in a pipeline list
_PIPELINE = [
    _to_lower,
    _remove_urls,
    _remove_emails,
    _remove_numbers,
    _collapse_repeats,
    _remove_specials,
    _strip_spaces,
]

def preprocess_text(text):
    """Returns (tokens_list, cleaned_sentence) — identical output to original."""
    if not text or text.strip() == "":
        return [], ""

    # Apply every cleaning step via reduce (pipeline pattern)
    cleaned = reduce(lambda t, fn: fn(t), _PIPELINE, text)

    # Generator expression instead of list comprehension — same result
    cleaned_tokens = list(
        word for word in cleaned.split()
        if len(word) > 2 or word in ("no", "not")
    )

    cleaned_sentence = " ".join(cleaned_tokens)
    return cleaned_tokens, cleaned_sentence


# ─── TASK 3: Stress Testing ───────────────────────────────────────────────────

test_sentences = [
    "Get 100% FREE access now!!!",
    "I absolutely looooved this product 😍😍",
    "Worst service ever... 0/10",
    "Call me at 9876543210",
    "This is THE best course!!!",
    "Visit https://openai.com now!",
    "Nooooo this is baaad!!!",
    "OK OK OK I got it",
    "Win $$$ now!!! Limited offer!!!",
    "I am not happy with this",
]

for sentence in test_sentences:
    tokens, cleaned = preprocess_text(sentence)
    print("\nOriginal:", sentence)
    print("Tokens:", tokens)
    print("Cleaned:", cleaned)


# ─── TASK 4: Token Analytics (refactored) ────────────────────────────────────

def analyze_tokens(tokens):
    """Returns (total, unique, avg_length) — same output as original."""
    if not tokens:
        return 0, 0, 0
    total  = len(tokens)
    unique = len(set(tokens))
    # Use sum() with generator instead of explicit loop
    avg_len = round(sum(len(t) for t in tokens) / total, 2)
    return total, unique, avg_len

for sentence in test_sentences:
    tokens, _ = preprocess_text(sentence)
    total, unique, avg = analyze_tokens(tokens)
    print("\nSentence:", sentence)
    print("Total Tokens:", total)
    print("Unique Tokens:", unique)
    print("Avg Length:", avg)

# Analysis answers (unchanged)
# Noisiest sentence    : "Win $$$ now!!! Limited offer!!!"
# Most meaningful kept : "I am not happy with this"


# ─── TASK 5: Frequency Analysis (refactored) ─────────────────────────────────

from collections import Counter

# Use a generator expression passed directly to extend-equivalent flatten
all_tokens = [
    word
    for sentence in test_sentences
    for word in preprocess_text(sentence)[0]   # unpack only tokens
]

counter = Counter(all_tokens)
print("Top 10 words:", counter.most_common(10))
print("Least 5 words:", counter.most_common()[-5:])


# ─── TASK 6: Full Pipeline (refactored) ──────────────────────────────────────

def full_pipeline(text_list):
    """Processes a list of texts; prints all tokens and cleaned sentences."""
    # Use map() instead of for-loop to apply preprocessing
    results         = list(map(preprocess_text, text_list))
    all_tokens      = [word for tokens, _ in results for word in tokens]
    clean_sentences = [cleaned for _, cleaned in results]

    print("\nAll Tokens:")
    print(all_tokens)
    print("\nCleaned Sentences:")
    for sentence in clean_sentences:
        print(sentence)


# ─── TASK 7: Error Handling (same logic, documented) ─────────────────────────
# Empty string  → returns ([], "")  — handled by early return guard
# Only emojis   → _remove_specials strips them → empty result
# Only numbers  → _remove_numbers strips them → empty result
#
# Example edge-case runs:
if __name__ == "__main__":
    print("\n--- Edge Cases ---")
    print(preprocess_text(""))           # ([], '')
    print(preprocess_text("😍😂🔥"))    # ([], '')
    print(preprocess_text("123456"))     # ([], '')
