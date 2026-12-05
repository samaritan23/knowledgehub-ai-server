import json

from openai import OpenAI

from knowledgehub.config import OPENAI_API_KEY, OPENAI_CHAT_MODEL
from knowledgehub.usage import add_chat_tokens


def rewrite_question(question: str) -> str:
    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=OPENAI_CHAT_MODEL,
        response_format={"type": "json_object"},
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Rewrite the question as one sentence for searching an Indian "
                    "university student conduct and disciplinary code. Replace words "
                    "those codes do not use with the words they do use, and do not "
                    "leave the everyday synonym in the rewrite. "
                    "Respond as JSON with key rewritten. Do not answer the question."
                ),
            },
            {"role": "user", "content": question},
        ],
    )
    if response.usage is not None:
        add_chat_tokens(response.usage.prompt_tokens, response.usage.completion_tokens)
    content = response.choices[0].message.content or ""
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return ""
    rewritten = payload.get("rewritten", "")
    if not isinstance(rewritten, str):
        return ""
    return " ".join(rewritten.split())
