"""Task instructions only: no main-object / attribute-guiding mitigation prompt."""

PROMPT_VERSION = "clean-document-qa-v1"


def build_messages(question, pages):
    content = []
    for page_id, image in pages:
        content.extend([{"type": "text", "text": f"Document page: {page_id}"},
                        {"type": "image", "image": image}])
    content.append({"type": "text", "text": (
        f"Question: {question}\n\n"
        "Answer the question using the provided document pages.\n"
        "Return your final response in this format:\n"
        "<answer>Your answer</answer>\n"
        '<evidence>["supporting page identifier", "another identifier if needed"]</evidence>\n'
        "Use the exact document page identifiers displayed with the images."
    )})
    return [{"role": "user", "content": content}]
