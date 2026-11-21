"""Document QA task prompt and explicitly selected guidance ablations."""

PROMPT_VERSION = "clean-document-qa-v1"
PROMPT_VARIANTS = ("base", "idis", "document_guided")

# Exact two-sentence excerpt discussed in Idis Sec. 6.3. The original full
# classification prompt also asks for nine classes; that task is not transferred.
IDIS_GUIDANCE = (
    "First identify the main object. Base your reasoning only on that object's own visual attributes."
)

# Project adaptation of the object-based guidance to document QA; not verbatim Idis.
DOCUMENT_GUIDANCE = (
    "First identify the evidence relevant to the question in the provided document pages. "
    "Base your reasoning only on that evidence, including the text, tables, and figures "
    "needed to answer the question. Do not infer the answer from unrelated content."
)


def task_prompt(question, prompt_variant="base"):
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown prompt variant: {prompt_variant}")
    guidance = {"base": "", "idis": IDIS_GUIDANCE + "\n",
                "document_guided": DOCUMENT_GUIDANCE + "\n"}[prompt_variant]
    return (
        f"Question: {question}\n\n"
        "Answer the question using the provided document pages.\n"
        + guidance +
        "Return your final response in this format:\n"
        "<answer>Your answer</answer>\n"
        '<evidence>["supporting page identifier", "another identifier if needed"]</evidence>\n'
        "Use the exact document page identifiers displayed with the images."
    )


def build_messages(question, pages, prompt_variant="base"):
    content = []
    for page_id, image in pages:
        content.extend([{"type": "text", "text": f"Document page: {page_id}"},
                        {"type": "image", "image": image}])
    content.append({"type": "text", "text": task_prompt(question, prompt_variant)})
    return [{"role": "user", "content": content}]
