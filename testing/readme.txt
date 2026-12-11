EXACT TEST PANEL FOR FROZEN / CLEAN SFT / DISTRACTOR SFT / DPO

Files
-----
test_manifest.jsonl: the exact 288-row inference manifest used for all three
completed test runs. Use THIS file as --manifest for DPO inference.
questions.jsonl: the 32 unique questions, references, metadata, gold page paths,
and their nine variant IDs, in the original evaluation order. This is an
inventory, not the noisy-context inference manifest.
reference_claims.jsonl: the exact 32 reference checklists used by the local
Codex judge. Reuse these for DPO judging so completeness is measured against
the same claims rather than newly extracted checklists.

Dataset and panel
-----------------
Dataset: Salesforce/UniDoc-Bench
Dataset revision: 2e22c592438d1e52c39bd769aab2901d596af746
Split: test (held out from training and checkpoint selection).
32 unique questions; 288 question/context examples; one response per example.
All three evaluated models used byte-identical manifests. Four questions come
from each of eight domains; eight questions come from each of four modalities.
There are 217 unique supplied page images. Images are NOT bundled in testing/.
Keep this panel for evaluation, not DPO pair construction or checkpoint tuning.

The nine contexts per question, in manifest order:
  1. clean: only annotated gold pages.
  2. random_1_beginning: one random page; gold block first.
  3. random_2_beginning: two random pages; gold block first.
  4. random_4_beginning: four random pages; gold block first.
  5. nearby_2_beginning: two nearby pages; gold block first.
  6. random_2_middle: two random pages; gold block in the middle.
  7. random_2_end: two random pages; gold block last.
  8. nearby_2_middle: two nearby pages; gold block in the middle.
  9. nearby_2_end: two nearby pages; gold block last.

This is a controlled nine-condition grid, not every type/count/position
combination. All original gold pages are retained. Use context_image_paths
and context_page_ids in their saved order; do not resample distractor pages,
reorder pages, change identifiers, or rebuild a new sample.

Model inputs are the question, ordered supplied images, and page identifiers.
The gold_answer, gold_page_ids, page_roles, gold_page_indices, and target fields
are evaluation/training metadata: DO NOT include them in the inference prompt.
The existing tunnel_vision.infer runner handles this separation correctly.

Settings shared by all three completed runs
------------------------------------------
Base model: Qwen/Qwen3-VL-8B-Thinking
Pinned base revision: 92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b
GPU: NVIDIA A100-SXM4-80GB, one GPU; one context at a time.
Precision: bf16; no quantization; CPU offload disabled.
Context ceiling: 32768 tokens, including the generation allowance.
Maximum generated tokens: 8192 (reasoning and final answer combined).
Maximum image tokens: 1024 per page.
Responses: 1 per context; sample_id = 0.
Sampling: do_sample=True, temperature=0.7, top_p=0.95,
          top_k=0, repetition_penalty=1.0, num_return_sequences=1, use_cache=True.
Attention implementation: sdpa.
Response seed base: 1001.
Per-response seed: tunnel_vision.infer.response_seed(question_id, 0, 1001).
This uses question_id, not example_id, so the same question's variants share
an RNG seed. Python and PyTorch/CUDA RNGs are reset for each response.
Identical seeds do not guarantee identical output across different models or
hardware/software configurations.
Prompt variant: base; prompt version: clean-document-qa-v1.
The Idis object-guidance instruction and document-guided prompt were NOT used.
The pinned Qwen processor/chat template supplies the model's chat/thinking format.

Exact task prompt (replace {question} only):
-------------------------------------------
Question: {question}

Answer the question using the provided document pages.
Return your final response in this format:
<answer>Your answer</answer>
<evidence>["supporting page identifier", "another identifier if needed"]</evidence>
Use the exact document page identifiers displayed with the images.

Recorded software
-----------------
Python 3.11.18; torch 2.10.0+cu128; torchvision 0.25.0+cu128;
transformers 5.6.0; accelerate 1.13.0; peft 0.19.0;
huggingface-hub 1.33.0; Pillow 11.3.0; pyarrow 23.0.1.
Use the repository's requirements-training.txt for its inference/adapter stack.

Run DPO inference on a GPU machine/container
-------------------------------------------
From the repository root, set these paths for your machine:

  export TV_DATA_ROOT=/path/to/unidoc_source
  export TV_DPO_ADAPTER=/path/to/completed/dpo_adapter

TV_DATA_ROOT must contain images/ exactly as referenced by the manifest.
The existing prepared dataset already contains the required 217 images.
On the existing Modal Volume, this root is /storage/data/unidoc_source.
Use the completed DPO LoRA adapter, trained from the same pinned 8B base model.

  python3 -m tunnel_vision.infer \
    --manifest testing/test_manifest.jsonl \
    --data-root "$TV_DATA_ROOT" \
    --adapter "$TV_DPO_ADAPTER" \
    --model-id Qwen/Qwen3-VL-8B-Thinking \
    --model-revision 92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b \
    --output-dir results/dpo8b_test32_r1 \
    --precision bf16 --attn-implementation sdpa --prompt-variant base \
    --responses 1 --response-seed 1001 --temperature 0.7 --top-p 0.95 \
    --max-context-tokens 32768 --max-new-tokens 8192 --max-image-tokens 1024

The runner saves run.json, manifest.jsonl, predictions.jsonl, and attempts.jsonl.
It resumes saved responses when the output directory and configuration match;
use a new output directory if you change settings or the adapter.
Inference does not invoke the judge.

Modal note: testing/ is not automatically uploaded by run_on_modal.py. The
command above is for execution INSIDE your GPU machine/container with testing/
and the repository present. The existing Modal --stage infer selects questions
from its prepared test.jsonl; that selection should be checked against this
frozen manifest if you use it instead. Do not assume --name points at an arbitrary
adapter: that launcher loads /storage/runs/<name>/train.

Local judging and summaries
---------------------------
Copy the complete inference output directory back to the machine signed into
Codex. With the code, testing/, and the completed DPO results locally available:

  python3 -m tunnel_vision.judge \
    --run-dir results/dpo8b_test32_r1 \
    --backend codex --judge-model gpt-6.1-sol \
    --claims-cache testing/reference_claims.jsonl --batch-size 5

  python3 -m tunnel_vision.review \
    --run-dir results/dpo8b_test32_r1 --data-root "$TV_DATA_ROOT" \
    --history-root downloads

  python3 -m tunnel_vision.summarize --run-dir results/dpo8b_test32_r1

For the review command, TV_DATA_ROOT must point to the images on your LOCAL
machine. Export and adjudicate ambiguous cases before treating quality metrics
as final. Budget-exhausted outputs with no final answer score zero; inference
errors remain unscored. Keep all 288 planned contexts in the evaluation rather
than selecting only successful outputs. Report scores by condition and average
within questions; use source-document bootstrap intervals for comparisons.

Checksums and provenance
------------------------
Source runs: downloads/test32/<model>/test_q32_r1_t8192/, for
base8b_v1, clean8b_v1, and distractor8b_v1.
Manifest file SHA-256: 2ada56ca068281e30e67188bf4bcfa908a427f9f606ed70b518ee5be7d7859cb
Parsed manifest hash (tunnel_vision.common.digest): 2e0a77c1ebab3c410317bd413133b0e0257c4a45f6d48bd0f2a6a46681f4f43e
Inference implementation hash recorded by all three runs: 9936f854e36ea971ebf92d6139d602d0a3afedb79394046573d3f13407b2144a
The main manifest is copied verbatim, including all original example IDs,
references, metadata, and ordered image paths. No model predictions or human
judgments have been inserted into these dataset files.

Unique questions used by EACH of the three models
------------------------------------------------
01. 0d35ced02a9c61fdf75a [commerce_manufacturing; image_only]
    How did the trend of internal and external sales for VAA change from 2006 to 2017?
02. 17af613e1712c1847043 [construction; image_plus_text_as_answer]
    How high did the pressure levels inside the enclosure reach during the tests when the airflow was uncontrolled and when it was manually adjusted to 100 Pa and 50 Pa?
03. 14e8cc80c7e73146d099 [crm; table_required]
    In the database example, how do the employee start dates for Marketing differ from those in Shipping?
04. 855fcd275c09ec63e4ab [education; text_only]
    In what way do the structural components, such as spikes and fibers, of PBCV-1 assist in binding to Chlorella host cells?
05. a2db86d8202b1d18fca9 [energy; image_only]
    In what way does the light reflection behavior differ between flat indium phosphide and nanostructured indium phosphide films with a range of pore extensions when measured across various wavelengths?
06. 66470a70ffa03c4995d1 [finance; image_plus_text_as_answer]
    What pattern does the quantile evaluation reveal about the changes in GDP growth over the years?
07. d29864f56cedd1cbefde [healthcare; table_required]
    Among the psychiatric patient demographics at Ibn Baja Taza Hospital, which age bracket shows the greatest male majority?
08. 44fc9a184d335c2cda8c [legal; text_only]
    How does the EBRD's principle of linking investments to political reforms pose a challenge in Turkey due to the country's governance and human rights issues?
09. a5d78ead351ea3d689d8 [commerce_manufacturing; image_plus_text_as_answer]
    How does the average deviation from the best known solution change over time in large randomly generated instances of Henke et al. (2015)?
10. e5ab1944e115cca9cdc2 [construction; table_required]
    In Portland's land evaluation process, how does the Bureau of Environmental Services contribute within the agency feedback segment?
11. f8269bb936197b6bbbe9 [crm; text_only]
    How does the inclusion of related Google+ posts on the voting page impact user choices in Google Votes?
12. 9584cb12c8187c22e37d [education; image_only]
    Which volume and issue of the 'Journal of Environmental Protection' from SCIRP corresponds to the release in February 2014?
13. 49644d7a06a1fa89f751 [energy; image_plus_text_as_answer]
    What was the effect on spectral light collection performance when the shape ratio of upright capsules was varied in photoanode films with an effective particle size of 150 nm and a 20 percent filling fraction?
14. b061fcfa3209fdf17c14 [finance; table_required]
    What were the reasons that led economic analysts to expect different global GDP reductions between -0.089% and -0.404% during the Covid-19 outbreak?
15. 652ad848fd8e52d2f3de [healthcare; text_only]
    In what way did nanoparticles enhance the process of bone repair in alveolar defects through the modulation of rhBMP-2 release relative to isotonic saline?
16. 4f6f938823e2468fe48d [legal; image_only]
    In what way does the Risk Assessment report illustrate the compliance conditions of different file categories?
17. a797b28a563209a02674 [commerce_manufacturing; table_required]
    How would you summarize the overall impact of sales on the Group's segment profit margin over the six months ended 30 September 2011?
18. 8de1e367f579e8dd61ce [construction; text_only]
    Which reinforcement approach is applied to stone columns utilizing Silica-Manganese slag for different depths of embedment?
19. ac53f1ab8b8a0acff670 [crm; image_only]
    How many upvotes did the Reddit post receive regarding the request for a girlfriend to limit her wide smile in pictures?
20. 273f66b9e455721c64f9 [education; image_plus_text_as_answer]
    In Kemal Avdagić's evaluation, what factor enables laughter in the benign violation framework?
21. 4b35689af14503ee2450 [energy; table_required]
    For the IEEE 300 bus network, what value does the mean cascading parameter reach when the system operates at 1.1 times its typical demand?
22. 897948914fe8a1a22117 [finance; text_only]
    How much is the EU CEE-11 expected to recover in 2021 based on projections?
23. 364402e2f245853621cc [healthcare; image_only]
    Which symptoms are recorded for patients on the medical history page of Klinik Citra Bunda?
24. 47ba803b8d6b1569687a [legal; image_plus_text_as_answer]
    In Baumgartner et al.'s study, what trend was observed in the reporting of innocence issues by the New York Times from 1960 to 2005?
25. 2e0323b35c3acfb72351 [commerce_manufacturing; text_only]
    How does the implementation of the I2C interface and storage capacitor in RAMSES impact its operation?
26. edeb3ccad80130340970 [construction; image_only]
    What is the pollution index value for the emissions-compliant engine from Poulan?
27. 523f913682a8c7c1d4e3 [crm; image_plus_text_as_answer]
    In what way do the separate performance scores for filters vary when considering different thresholds of 1-ROCA% scores?
28. bc63bf628684f8b30c8d [education; table_required]
    In the investigation conducted by Pfizer and Rowan, what are the input rates for IPA and water in the waste stream of the celecoxib production?
29. f8df4728de4d0c4a6dd1 [energy; text_only]
    How did the provincial distribution relationships of carbon emission intensity in China evolve between 2005 and 2017 as revealed by statistical measures of spatial clustering?
30. 6c93f41e3f5de341d5d5 [finance; image_only]
    Can you identify the GWAC percentages for home loans from the years 2009 and 2010 based on the given information?
31. 683a8d9f44585795d438 [healthcare; image_plus_text_as_answer]
    Describe how glucose levels change over time in normal individuals when subjected to different levels of physical activity intensity, including more vigorous exercise.
32. ea913112f67c07278367 [legal; table_required]
    What is mentioned concerning gender terminology in the Council's policy reapproved in May 2021, based on a September 2018 directive?
