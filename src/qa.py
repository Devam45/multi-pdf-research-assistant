from typing import Set, Tuple
import re


# --------------------------------------------------
# OUT-OF-SCOPE FILTER
# --------------------------------------------------
def is_out_of_scope_query(query: str) -> bool:
    query = query.lower().strip()

    greetings = {
        "hi", "hello", "hey", "how are you", "how r u",
        "what's up", "who are you", "good morning",
        "good evening", "good afternoon"
    }

    if query in greetings:
        return True

    if len(query.split()) < 3:
        return True

    if query.endswith("?") and any(
        word in query for word in ["you", "your", "name"]
    ):
        return True

    return False


# --------------------------------------------------
# DETECT LIST / ENUMERATION TYPE QUERIES
# --------------------------------------------------
def is_list_query(query: str) -> bool:
    query = query.lower()
    keywords = [
        "list",
        "what models",
        "which models",
        "show all",
        "available models",
        "what are the models"
    ]
    return any(k in query for k in keywords)


# --------------------------------------------------
# CLEANING HELPERS
# --------------------------------------------------
def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strong_deduplicate(text_blocks):
    """
    Deduplicate entire chunks using normalized text
    """
    seen = set()
    unique = []

    for block in text_blocks:
        key = normalize_text(block).lower()
        if key not in seen:
            seen.add(key)
            unique.append(normalize_text(block))

    return unique


def format_blocks(blocks):
    return "\n".join([f"- {block}" for block in blocks])


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------
def answer_question(
    vectordb,
    query: str,
    k: int = 5
) -> Tuple[str, Set[str]]:

    # 🚫 Out-of-scope handling
    if is_out_of_scope_query(query):
        return (
            "👋 I’m a document-based research assistant.\n\n"
            "Please ask a question related to the uploaded documents.",
            set()
        )

        # 🎯 Smart retrieval strategy
    if is_list_query(query):
        # For list-type questions, return all Excel rows
        results = vectordb.similarity_search(query="Model:", k=20)
    else:
        results = vectordb.similarity_search(query=query, k=k)


    raw_blocks = []
    sources = set()

    for doc in results:
        cleaned = normalize_text(doc.page_content)
        raw_blocks.append(cleaned)

        src = doc.metadata.get("source")
        if src:
            sources.add(src)

    # Strong deduplication
    unique_blocks = strong_deduplicate(raw_blocks)

    final_answer = format_blocks(unique_blocks)

    return final_answer, sources
