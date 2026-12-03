"""Interactive command-line playground for word embeddings."""

from __future__ import annotations

import random

from src.embeddings import EmbeddingService

EXAMPLE_WORDS = [
    "beach", "ocean", "sand", "holiday", "swimming", "mountain",
    "computer", "programming", "sun", "water", "vacation", "forest",
    "liquid", "river", "lake", "stream", "hiking", "climbing",
    "python", "java", "javascript", "c++", "ruby", "go",
    "sell", "offer", "gift", "buy", "trade", "market", "stock", "investment",
    "happy", "sad", "angry", "excited", "bored",
]


def main() -> None:
    """Load the model once, inspect example vectors, then run experiments."""
    print("Loading all-MiniLM-L6-v2 on CPU (first run downloads the model)...")
    try:
        service = EmbeddingService()
        print("Model loaded successfully.\n")

        example_vectors = service.encode(EXAMPLE_WORDS)
        print(f"Encoded {len(EXAMPLE_WORDS)} example words.")
        print(f"Embedding dimensions: {example_vectors.shape[1]}")
        print(f"First five values for '{EXAMPLE_WORDS[0]}': {example_vectors[0][:5]}\n")
        print("Example words: " + ", ".join(EXAMPLE_WORDS))

        while True:
            #target = random.choice(EXAMPLE_WORDS)
            target = "sell"
            print(f"\nYour target word: {target}")
            raw_quit = input("Press Enter to continue (or 'q' to quit): ").strip()
            if raw_quit.lower() in {"q", "quit", "exit"}:
                break

            default_candidates = ", ".join(
                word for word in EXAMPLE_WORDS if word != target
            )
            raw_candidates = input(
                "Provide candidate words, comma-separated: "
            ).strip()
            candidate_text = raw_candidates or default_candidates
            candidates = [word.strip() for word in candidate_text.split(",")]
            candidates = [word for word in candidates if word]
            if not candidates:
                print("Please enter at least one candidate word.")
                continue

            try:
                results = service.rank_words(target, candidates)
            except ValueError as error:
                print(f"Could not rank these words: {error}")
                continue

            print(f"\nWords most similar to '{target}':")
            for word, score in results:
                print(f"  {word}: {score}")

        print("Goodbye!")
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Unable to run the embedding experiment: {error}")


if __name__ == "__main__":
    main()
