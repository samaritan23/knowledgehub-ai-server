import json
import re

from openai import OpenAI

from knowledgehub.config import OPENAI_API_KEY, OPENAI_CHAT_MODEL
from knowledgehub.search import Passage, SearchResult, search
from knowledgehub.usage import add_chat_tokens

REFUSAL = "not in your documents"


def ask_question(question: str) -> dict:
    text = question.strip()
    if not text:
        raise ValueError("question is missing")
    return respond(text, search(text))


def respond(question: str, found: SearchResult) -> dict:
    if found.refused:
        return {"status": "refused", "answer": REFUSAL, "citations": []}

    answer, cited_ids, quote = _write_answer(question, found.passages)
    if answer.strip().lower() == REFUSAL or not _quote_supports_answer(
        quote, answer, found.passages
    ):
        return {"status": "refused", "answer": REFUSAL, "citations": []}

    allowed = {passage.chunk_id: passage for passage in found.passages}
    citations = [
        {
            "chunk_id": allowed[chunk_id].chunk_id,
            "filename": allowed[chunk_id].filename,
            "page": allowed[chunk_id].page,
            "text": allowed[chunk_id].text,
        }
        for chunk_id in cited_ids
        if chunk_id in allowed
    ]
    return {"status": "answered", "answer": answer, "citations": citations}


def _write_answer(question: str, passages: list[Passage]) -> tuple[str, list[str], str]:
    labeled = "\n\n".join(
        f"id: {passage.chunk_id}\nfile: {passage.filename}\npage: {passage.page}\n{passage.text}"
        for passage in passages
    )
    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=OPENAI_CHAT_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer only from the passages. "
                    "Respond as JSON with keys answer, chunk_ids, and quote. "
                    "chunk_ids is a list of the passage ids you used. "
                    "quote is a short span copied exactly from one passage that supports the answer. "
                    f'If the passages do not contain the answer, set answer to "{REFUSAL}", '
                    "quote to an empty string, and chunk_ids to an empty list."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nPassages:\n{labeled}",
            },
        ],
    )
    if response.usage is not None:
        add_chat_tokens(response.usage.prompt_tokens, response.usage.completion_tokens)
    content = response.choices[0].message.content or ""
    payload = json.loads(content)
    answer = str(payload.get("answer", "")).strip()
    raw_ids = payload.get("chunk_ids", [])
    chunk_ids = [str(chunk_id) for chunk_id in raw_ids] if isinstance(raw_ids, list) else []
    quote = payload.get("quote", "")
    if not isinstance(quote, str):
        quote = ""
    return answer, chunk_ids, quote.strip()


def _quote_in_passages(quote: str, passages: list[Passage]) -> bool:
    needle = _normalize(quote)
    if not needle:
        return False
    haystacks = [_normalize(passage.text) for passage in passages]
    if any(needle in haystack for haystack in haystacks):
        return True
    parts = [
        part.strip()
        for part in re.split(r"[.;]", needle)
        if len(part.split()) >= 4
    ]
    return any(part in haystack for part in parts for haystack in haystacks)


def _quote_supports_answer(quote: str, answer: str, passages: list[Passage]) -> bool:
    if not _quote_in_passages(quote, passages):
        return False
    return _numbers(answer) <= _numbers(quote)


def _normalize(text: str) -> str:
    folded = " ".join(text.split()).casefold()
    for source, target in (
        ("“", '"'),
        ("”", '"'),
        ("‘", "'"),
        ("’", "'"),
        ("–", "-"),
        ("—", "-"),
    ):
        folded = folded.replace(source, target)
    return folded


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", text.replace(",", "")))
