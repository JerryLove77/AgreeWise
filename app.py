"""AgreeWise web app: ask a plain-language question about an app's privacy policy.

Run from the project folder, after the setup steps in README.md:

    streamlit run app.py

The app reads data/processed/, data/embeddings/ and results/ from the folder this file is in
(or from the folder named by the AGREEWISE_ROOT environment variable, which the tests use).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(os.environ.get("AGREEWISE_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agreewise.answerability import BORDERLINE_MARGIN, format_signal_and_threshold  # noqa: E402
from agreewise.highlight import highlight_html, match_spans  # noqa: E402
from agreewise.pipeline import METHOD_NAMES, METHODS, AgreeWise  # noqa: E402
from agreewise.segment import GRANULARITIES  # noqa: E402

REPO_URL = "https://github.com/JerryLove77/AgreeWise"
MARK_STYLE = "background-color: rgba(250, 204, 21, 0.45); color: inherit; padding: 0 2px; border-radius: 3px;"
METHOD_HELP = {
    "hybrid": "Fuses the BM25 (or BM25+PRF) and dense rankings with Reciprocal Rank Fusion (best overall).",
    "dense": "Sentence embeddings (all-MiniLM-L6-v2): matches meaning, not just words.",
    "prf": "BM25 with pseudo-relevance feedback: adds words from the top passages to the question.",
    "bm25": "Classic keyword ranking: only passages that share words with the question score above zero.",
}
# What the "not found" decision compares with the threshold; {signal} is replaced by its value.
SIGNAL_NAMES = {
    "bm25": "the BM25 score of the best passage ({signal})",
    "prf": "the BM25+PRF score of the best passage ({signal})",
    "dense": "the cosine similarity between the question and the closest passage ({signal})",
    "hybrid": "the cosine similarity between the question and the closest passage ({signal}), which the hybrid "
              "takes from its dense part,",
}

st.set_page_config(page_title="AgreeWise", page_icon="🔎", layout="centered")


@st.cache_resource(show_spinner="Loading AgreeWise (the first start takes about 10 seconds)…")
def load_system(root: str, granularity: str) -> AgreeWise:
    """Load the corpus, the tuned parameters and the embedding model, once per granularity."""
    system = AgreeWise(Path(root), granularity)
    # Load the sentence-embedding model now rather than on the first new question.
    # The tests turn this off, because they use a fake model.
    if os.environ.get("AGREEWISE_PRELOAD_MODEL", "1") == "1":
        try:
            system.retriever("dense").encoder.encode(["warm-up"])
        except ImportError:
            pass  # dense and hybrid search unavailable; BM25 still works
    return system


def use_example(doc_id: str) -> None:
    """Copy the chosen example question into the question box."""
    example = st.session_state.get(f"example_{doc_id}")
    if example:
        st.session_state["question"] = example


def clear_stale_example(doc_id: str) -> None:
    """Reset the example dropdown once the question box no longer holds the chosen example."""
    key = f"example_{doc_id}"
    example = st.session_state.get(key)
    if example and st.session_state.get("question", "").strip() != example.strip():
        st.session_state[key] = ""


def sidebar():
    """Draw the settings sidebar; returns (method, granularity, top, show_labels)."""
    with st.sidebar:
        st.header("Settings")
        method = st.selectbox("Retrieval method", METHODS, index=METHODS.index("hybrid"),
                              format_func=METHOD_NAMES.get, help="\n\n".join(
                                  f"**{METHOD_NAMES[m]}**: {METHOD_HELP[m]}" for m in METHODS))
        granularity = st.radio("Passages", GRANULARITIES, format_func=str.capitalize, horizontal=True,
                               help="Sentence: single sentences. Paragraph: windows of three consecutive sentences.")
        top = st.slider("Passages to show", 1, 10, 5)
        show_labels = st.checkbox("Show expert annotations", value=True,
                                  help="For questions from the PrivacyQA dataset, mark the passages that "
                                       "contain a sentence experts labeled relevant (majority vote).")
        st.divider()
        st.caption("Data: PrivacyQA (Ravichander et al., EMNLP 2019), 35 mobile-app privacy policies with "
                   "1,750 questions.")
        st.caption("CS 410 course project, Fall 2026, by Bochun Yuan, Jianrui Zhang and Liwei Liu. "
                   f"[Code and documentation on GitHub]({REPO_URL}).")
    return method, granularity, top, show_labels


def show_decision(answer, method: str) -> None:
    """Show the found / not-found verdict, a close-call note, and how it was decided."""
    if answer.threshold is None:
        st.warning("No tuned \"not found\" threshold is available; run `scripts/tune_hybrid.py`.")
        return
    if answer.not_found:
        st.warning("**No relevant clause found.** This policy does not seem to address the question."
                   + (" The closest passages are shown below anyway." if answer.hits else ""), icon="🚫")
    else:
        st.success("**Relevant clauses found.**", icon="✅")
    if answer.borderline:
        st.caption(f"⚖️ **Close call.** The score is within {BORDERLINE_MARGIN:.0%} of the threshold. On the "
                   "PrivacyQA training questions, decisions this close were right about 60% of the time, "
                   "against about 70% for the others.")
    signal, threshold = format_signal_and_threshold(answer.signal, answer.threshold)
    with st.expander("How was this decided?"):
        st.markdown(
            f"AgreeWise compares {SIGNAL_NAMES[method].format(signal=f'**{signal}**')} with a threshold tuned on the "
            f"PrivacyQA training questions (**{threshold}**). Below the threshold, it answers "
            "\"No relevant clause found\". The decision is not perfect: on the PrivacyQA test questions it is "
            "right for roughly 67–76% of them, depending on the method (see `results/evaluation.md`)."
        )


def main() -> None:
    """Draw the page: policy and question, verdict, ranked passages, the full policy."""
    method, granularity, top, show_labels = sidebar()
    st.title("🔎 AgreeWise")
    st.caption("Ask a question about an app's privacy policy in plain language. AgreeWise finds the clauses "
               "that answer it, or tells you when the policy does not say.")

    try:
        system = load_system(str(ROOT), granularity)
    except FileNotFoundError as error:
        st.error(f"The corpus is not built yet ({error}). Follow the setup steps in README.md.")
        st.stop()
    corpus = system.corpus

    doc_ids = sorted(corpus.policies, key=lambda d: corpus.policies[d].name.lower())
    doc_id = st.selectbox("Privacy policy", doc_ids, format_func=lambda d: (
        f"{corpus.policies[d].name}  ·  {len(corpus.policies[d].sentences)} sentences"))
    policy = corpus.policies[doc_id]

    examples = [q.text for q in corpus.questions if q.doc_id == doc_id]
    st.selectbox("Example questions from PrivacyQA (optional)", [""] + examples, key=f"example_{doc_id}",
                 format_func=lambda text: text or "Choose an example…", on_change=use_example, args=(doc_id,))
    question = st.text_input("Your question", key="question", on_change=clear_stale_example, args=(doc_id,),
                             placeholder="e.g. Will this app share my location with advertisers?").strip()
    if not question:
        st.info("Type a question, or pick an example, to search this policy.")
        return

    try:
        with st.spinner("Searching…"):
            answer = system.ask(doc_id, question, method, top)
    except ImportError:
        st.error("Dense and hybrid search need the packages in requirements.txt. Choose BM25 or BM25+PRF, "
                 "or install them.")
        return

    show_decision(answer, method)

    gold = None
    if show_labels:
        match = next((q for q in corpus.questions if q.doc_id == doc_id and q.text == question), None)
        if match is not None:
            gold = set(match.relevant_sentences("majority"))
            if gold:
                st.caption(f"This is a PrivacyQA {match.split} question: experts marked {len(gold)} "
                           f"sentence{'' if len(gold) == 1 else 's'} relevant. Passages containing one are marked ⭐.")
            else:
                st.caption(f"This is a PrivacyQA {match.split} question that experts found unanswerable "
                           "from this policy.")

    if not answer.hits:
        st.info(f"None of the question's words appear in this policy (common words such as \"what\" or \"is\" "
                f"are ignored), so {METHOD_NAMES[method]} has no passage to rank. Hybrid or Dense search can "
                "still find passages that say the same thing in other words.")

    for hit in answer.hits:
        p = hit.passage
        where = f"sentence {p.start + 1}" if p.end - p.start == 1 else f"sentences {p.start + 1}–{p.end}"
        star = " · ⭐ expert-labeled relevant" if gold and any(s in gold for s in p.sentence_indices) else ""
        with st.container(border=True):
            st.markdown(f"**{hit.rank}.** {where.capitalize()} of {len(policy.sentences)} · "
                        f"score {hit.score:.3f}{star}")
            st.html(f'<div style="line-height: 1.6;">'
                    f'{highlight_html(p.text, match_spans(p.text, question), MARK_STYLE)}</div>')
            before = policy.sentences[p.start - 1] if p.start > 0 else ""
            after = policy.sentences[p.end] if p.end < len(policy.sentences) else ""
            if before or after:
                with st.expander("Surrounding text"):
                    if before:
                        st.caption(f"Before: {before}")
                    if after:
                        st.caption(f"After: {after}")

    with st.expander(f"Read the full {policy.name} policy"):
        st.text("\n".join(f"{i + 1:>4}  {s}" for i, s in enumerate(policy.sentences)))


main()
