"""Compare one target word with comma-separated candidate words."""

from __future__ import annotations

from src.embeddings import EmbeddingService


def main() -> None:
    """Prompt for a target and candidates, then print similarity scores."""
    target = input("Target word: ").strip()
    raw_candidates = input("Candidate words (comma-separated): ").strip()
    candidates = [word.strip() for word in raw_candidates.split(",") if word.strip()]

    if not target or not candidates:
        print("Please provide a target word and at least one candidate word.")
        return

    try:
        service = EmbeddingService()
        vectors = service.encode([target, *candidates])
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Unable to compare the words: {error}")
        return

    print(f"\nScores compared with '{target}':")
    for candidate, vector in zip(candidates, vectors[1:]):
        similarity = service.cosine_similarity(vectors[0], vector)
        score = (1.0 - similarity) * 1000
        print(f"  {candidate}: similarity={similarity:.2f}, score={score:.0f}")


if __name__ == "__main__":
    main()
