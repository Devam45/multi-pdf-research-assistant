from typing import Set, Tuple


# --------------------------------------------------
# HARD OUT-OF-SCOPE FILTER
# --------------------------------------------------
def is_out_of_scope_query(query: str) -> bool:
    query = query.lower().strip()

    greetings = {
        "hi", "hello", "hey", "how are you", "how r u",
        "what's up", "who are you", "good morning",
        "good evening", "good afternoon"
    }

    # Exact greetings
    if query in greetings:
        return True

    # Very short / vague
    if len(query.split()) < 3:
        return True

    # Non-informational questions
    if query.endswith("?") and any(
        word in query for word in ["you", "your", "name"]
    ):
        return True

    return False


# --------------------------------------------------
# CLEANING UTILITIES
# --------------------------------------------------
def deduplicate_text(text: str) -> str:
    seen = set()
    cleaned = []

    for line in text.splitlines():
        key = line.strip().lower()
        if key and key not in seen:
            seen.add(key)
            cleaned.append(line.strip())

    return "\n".join(cleaned)


def remove_fragments(text: str) -> str:
    cleaned = []

    for line in text.splitlines():
        line = line.strip()

        if line.lower().startswith(("and ", "or ", "but ")):
            continue

        if len(line) < 20 and not line.endswith("."):
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


def format_answer(text: str) -> str:
    formatted = []

    for line in text.splitlines():
        if line.isupper() or line.endswith(":") or (
            len(line) < 60 and line.istitle()
        ):
            formatted.append(f"\n### {line}")
        else:
            formatted.append(line)

    return "\n".join(formatted).strip()


# --------------------------------------------------
# MAIN ANSWER FUNCTION (USED BY CLI + STREAMLIT)
# --------------------------------------------------
def answer_question(
    vectordb,
    query: str,
    k: int = 4
) -> Tuple[str, Set[str]]:

    # 🚫 HARD STOP — NO RETRIEVAL
    if is_out_of_scope_query(query):
        return (
            "👋 I’m a **document-based research assistant**.\n\n"
            "Please ask a question related to the uploaded PDFs.",
            set()
        )

    # 🔍 Retrieval
    results = vectordb.max_marginal_relevance_search(
        query=query,
        k=k,
        fetch_k=10
    )

    if not results:
        return "No relevant information found in the documents.", set()

    raw = ""
    sources = set()

    for doc in results:
        raw += doc.page_content + "\n\n"
        src = doc.metadata.get("source")
        if src:
            sources.add(src)

    # 🧹 Post-processing
    raw = deduplicate_text(raw)
    raw = remove_fragments(raw)
    final_answer = format_answer(raw)

    return final_answer, sources
