"""Three-screen, single-player Streamlit word guessing game."""

from __future__ import annotations

import html
import json
import random
from pathlib import Path

import streamlit as st

from src.embeddings import EmbeddingService

WORD_LIST_PATH = Path(__file__).with_name("words.txt")
ASSOCIATIONS_PATH = Path(__file__).with_name("word_associations.json")


@st.cache_resource
def get_embedding_service() -> EmbeddingService:
    """Share the loaded model across Streamlit reruns and user sessions."""
    return EmbeddingService()


@st.cache_data
def load_words() -> tuple[str, ...]:
    """Load the game's candidate targets from the adjacent word list."""
    words = tuple(
        word.strip().lower()
        for word in WORD_LIST_PATH.read_text(encoding="utf-8").splitlines()
        if word.strip()
    )
    if not words:
        raise ValueError(f"No words found in {WORD_LIST_PATH.name}.")
    return words


@st.cache_data
def load_associations() -> dict[str, frozenset[str]]:
    """Load the quick-association words used for the fixed score."""
    associations = json.loads(ASSOCIATIONS_PATH.read_text(encoding="utf-8"))
    return {
        target.casefold(): frozenset(word.casefold() for word in related_words)
        for target, related_words in associations.items()
    }


def initialize_game_state() -> None:
    defaults = {
        "screen": "start",
        "target": "",
        "guesses": [],
        "guess_error": "",
        "result": "",
        "input_epoch": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def start_game() -> None:
    st.session_state.target = random.choice(load_words())
    st.session_state.guesses = []
    st.session_state.guess_error = ""
    st.session_state.result = ""
    st.session_state.input_epoch += 1
    st.session_state.screen = "playing"


def add_guess() -> None:
    guess = st.session_state[f"guess_input_{st.session_state.input_epoch}"].strip()
    if not guess:
        st.session_state.guess_error = "Enter a word to score."
        return
    if len(guess.split()) != 1:
        st.session_state.guess_error = "Please enter one word at a time."
        return

    try:
        related_words = load_associations().get(st.session_state.target.casefold(), frozenset())
        if guess.casefold() in related_words:
            score = 200
        else:
            score = get_embedding_service().rank_words(st.session_state.target, [guess])[0][1]
    except (OSError, RuntimeError, ValueError) as error:
        st.session_state.guess_error = f"Could not score that word: {error}"
        return

    st.session_state.guesses.append({"word": guess, "score": score})
    st.session_state.guess_error = ""
    if guess.casefold() == st.session_state.target.casefold():
        st.session_state.result = "won"
        st.session_state.screen = "result"


def finish_game(result: str) -> None:
    st.session_state.result = result
    st.session_state.screen = "result"


def score_color(score: int) -> str:
    if score < 500:
        return "#d8f3dc"
    if score <= 700:
        return "#fff3bf"
    return "#ffe0e0"


def render_guesses() -> None:
    for attempt in reversed(st.session_state.guesses):
        color = score_color(attempt["score"])
        word = html.escape(attempt["word"])
        st.markdown(
            f'<div style="background:{color}; color:#1f2937; padding:0.75rem 1rem; '
            f'margin:0.35rem 0; border-radius:0.5rem; display:flex; '
            f'justify-content:flex-start; gap:0.35rem;"><strong>{word}</strong>'
            f'<span>({attempt["score"]})</span></div>',
            unsafe_allow_html=True,
        )


initialize_game_state()
st.title("Contexto-like word game")

if st.session_state.screen == "start":
    st.write("Guess the hidden word. Each guess gets a score; lower scores mean a closer match.")
    if st.button("Start game", type="primary"):
        start_game()
        st.rerun()

elif st.session_state.screen == "playing":
    st.write("The target word is hidden. Enter one word at a time; lower scores are closer.")
    with st.form("guess_form", clear_on_submit=True):
        st.text_input("Your guess", key=f"guess_input_{st.session_state.input_epoch}")
        add = st.form_submit_button("Add word", type="primary")
    if add:
        add_guess()
        st.rerun()
    if st.session_state.guess_error:
        st.error(st.session_state.guess_error)

    render_guesses()
    end_col, give_up_col = st.columns(2)
    if end_col.button("End game"):
        finish_game("ended")
        st.rerun()
    if give_up_col.button("Give up"):
        finish_game("gave_up")
        st.rerun()

else:
    if st.session_state.result == "won":
        st.success("You guessed it!")
    elif st.session_state.result == "gave_up":
        st.info("You gave up.")
    else:
        st.info("Game ended.")

    st.markdown(f"### The word was **{html.escape(st.session_state.target)}**")
    if st.session_state.guesses:
        st.caption("Your guesses")
        render_guesses()
    if st.button("Play again", type="primary"):
        start_game()
        st.rerun()
