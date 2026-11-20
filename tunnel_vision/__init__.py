"""Clean UniDoc-Bench inference and separately invoked local evaluation."""

DATASET_ID = "Salesforce/UniDoc-Bench"
DATASET_REVISION = "2e22c592438d1e52c39bd769aab2901d596af746"
MODEL_ID = "Qwen/Qwen3-VL-8B-Thinking"
MODEL_REVISION = "92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b"
DOMAINS = (
    "commerce_manufacturing", "construction", "crm", "education",
    "energy", "finance", "healthcare", "legal",
)
MODALITIES = ("image_only", "image_plus_text_as_answer", "table_required", "text_only")
