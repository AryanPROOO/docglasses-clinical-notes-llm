# Clinical Notes Extraction with Fine-Tuned Qwen2.5-1.5B-Instruct

Take-home assignment for the **AI Developer** role at **DocGlasses AI**.  
This project fine-tunes a small open-weight instruct LLM (`Qwen2.5-1.5B-Instruct`, 1.5B parameters) using QLoRA + Unsloth to convert short doctor–patient conversations into structured 5-field JSON clinical notes, evaluates base vs. fine-tuned quality and hallucinations, and exports a quantized **GGUF (`Q4_K_M`)** model for local on-device serving.

- **LoRA Adapter (Hugging Face Hub):** [aryanprooo/qwen2.5-1.5b-clinical-notes-lora](https://huggingface.co/aryanprooo/qwen2.5-1.5b-clinical-notes-lora)
- **Notebook:** [`clinical_notes_finetune.ipynb`](./clinical_notes_finetune.ipynb)
- **Hardware Used:** Google Colab — NVIDIA L4 GPU (22.0 GB VRAM)
- **Time Spent:** `[FILL IN, e.g., 4.5 hours]`

---

## 1. Setup & How to Run

1. Open [`clinical_notes_finetune.ipynb`](./clinical_notes_finetune.ipynb) in Google Colab.
2. Enable GPU runtime: **Runtime → Change runtime type → GPU** (tested on NVIDIA L4; also fits comfortably on a free 16 GB T4 since peak VRAM is `6.04 GB`).
3. Run all cells from top to bottom:
   - Installs `unsloth`, `datasets`, `rouge-score`, `huggingface_hub`, and `tqdm`.
   - Loads `har1/MTS_Dialogue-Clinical_Note`, formats it into the 5-key JSON schema, and splits into `1,140` train / `100` held-out test examples (`seed=42`).
   - Evaluates the base model, runs QLoRA fine-tuning, re-evaluates on the exact same 100 test examples, pushes the LoRA adapter to Hugging Face Hub, exports to GGUF (`Q4_K_M`), and runs a sample inference with `llama.cpp`.

### Dataset & Schema Mapping
We used the public **MTS-Dialog** dataset (`har1/MTS_Dialogue-Clinical_Note`, 1,301 rows total; no real patient data). Each row contains a doctor–patient `dialogue`, a single clinical `section_header`, and its `section_text`.
- Section headers (`CC`, `GENHX`, `FAM/SOCHX`, `PASTMEDICALHX`, `PASTSURGICAL`, `ROS`, `GYNHX`, `MEDICATIONS`, `ALLERGY`, `ASSESSMENT`, `DIAGNOSIS`, `PLAN`, `DISPOSITION`) were mapped to the 5 required JSON keys: `chief_complaint`, `history`, `medications`, `assessment`, and `plan`.
- Unmapped headers (e.g., `EXAM`, `LABS`, `IMAGING`) were excluded, leaving **1,240** examples (`1,140` train / `100` held-out test).
- Because each MTS-Dialog sample covers one section, the active section is populated and the remaining 4 keys are set to `""` to keep labels strictly grounded in the dialogue and discourage fabricating unmentioned fields.

---

## 2. Fine-Tuning Configuration & Metrics

| Parameter | Value |
|---|---|
| Base Model | `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit` |
| Method | QLoRA (4-bit `bitsandbytes` + Unsloth) |
| LoRA Rank (`r`) / Alpha | `16` / `16` (`lora_dropout=0`) |
| Target Modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Trainable Parameters | `18,464,768 / 1,562,179,072` (`1.18%`) |
| Learning Rate | `2e-4` (linear scheduler, `10` warmup steps) |
| Batch Size | `4` per device × `4` grad accum = `16` effective |
| Epochs / Steps | `2` epochs (`144` steps) |
| Optimizer / Precision | `adamw_8bit` / `bf16` |
| Training Loss | `2.1786` (step 10) → `1.0289` (step 140) |
| **Training Time** | **203.2 s (3.39 mins)** |
| **Peak VRAM** | **6.04 GB** |

---

## 3. Evaluation Results (100 Held-Out Test Examples)

| Model | Valid JSON (all 5 fields) | ROUGE-L |
|---|---|---|
| Base (`Qwen2.5-1.5B-Instruct`) | 0.0% | 0.2214 |
| Fine-tuned (QLoRA) | **95.0%** | **0.6375** |

**Notes on the metrics:**
- Strict `json.loads()` parsing was used without stripping markdown fences. The base model scored `0.0%` strict valid JSON primarily because it wraps outputs in ```` ```json ```` blocks or adds conversational text, whereas the fine-tuned model outputs raw, directly parseable JSON on `95.0%` of test cases.
- The remaining `5.0%` invalid JSON outputs from the fine-tuned model were caused by either runaway repetition hitting `max_new_tokens=256` (truncating the closing brace) or minor syntax issues such as a trailing comma.

---

## 4. Error Analysis: 5 Hand-Picked Hallucination Examples

1. **Test ID 40 (`PASTSURGICAL`) — Runaway fabricated medical history:**  
   - *Conversation:* Patient only mentions coronary artery bypass surgery and angioplasty in 2010 and negative prostate biopsies last year.  
   - *Hallucination:* The model entered a repetition loop and fabricated **HIV, Hepatitis C, syphilis, tuberculosis, COPD, asthma, depression, alcohol/tobacco use disorder, and vaccine reactions** (also truncating the JSON at 256 tokens).  
   - *Clinical risk:* High — injects severe false diagnoses into the patient's permanent chart.

2. **Test ID 32 (`ROS`) — Direct contradiction & invented diagnosis:**  
   - *Conversation:* Patient explicitly states *"No vision changes"* and blood pressure is never discussed.  
   - *Hallucination:* Model outputs **`visual disturbances`** and **`orthostatic hypotension`**.  
   - *Clinical risk:* High — reverses a negative neurological red-flag symptom and adds an unverified cardiovascular condition.

3. **Test ID 5 (`GENHX`) — Incorrect medication–indication mapping:**  
   - *Conversation:* Doctor notes the patient is taking **Cymbalta** for **depression**, and separately has painless hemorrhoids.  
   - *Hallucination:* Model writes **`treating hemorrhoids with Cymbalta`**.  
   - *Clinical risk:* High — misattributes a psychiatric medication (SNRI) to an unrelated gastrointestinal condition.

4. **Test ID 62 (`GENHX`) — Reversed treatment response & symptom trigger:**  
   - *Conversation:* Patient says physical therapy *"is going really well... definitely seen the difference"* and explicitly denies cold-weather pain (*"No, I have not noticed anything"*).  
   - *Hallucination:* Model writes **`exacerbated by... cold weather changes`** and **`no significant improvement with conservative treatment`**.  
   - *Clinical risk:* Medium–High — could mislead a clinician into escalating to invasive treatment (e.g., surgery) when PT is actually working.

5. **Test ID 68 (`GENHX`) — Contradictory relief factor & invented exam findings:**  
   - *Conversation:* Patient says pain *gets better* when lying down or elevating the leg, had arthroscopies on the *left* knee only, and quadriceps strength is never tested.  
   - *Hallucination:* Model writes **`worsened by lying down or elevating the leg`**, **`bilateral arthroscopic procedures`**, and **`mild weakness in the quadriceps muscle`**.  
   - *Clinical risk:* Medium–High — introduces wrong laterality (`bilateral` vs. left), reverses a key symptom modifier, and fabricates a physical exam finding.

---

## 5. Export & Local Serving (GGUF `Q4_K_M`)

The LoRA adapter was merged into the base weights and exported to **GGUF (`Q4_K_M`)** via `model.save_pretrained_gguf("gguf_model", tokenizer, quantization_method="q4_k_m")`.

### Example Request
```text
Doctor: What brings you in today?
Patient: I have had a throbbing headache for three days and mild nausea.
Doctor: Have you taken anything for it?
Patient: Just ibuprofen 400 mg twice a day, which helps a little.
Doctor: Sounds like a tension or migraine headache. Let's try sumatriptan as needed and follow up in two weeks.
```

### Example Response (`llama.cpp`, `Q4_K_M`, 191.6 tokens/sec)
```json
{"chief_complaint": "", "history": "Symptoms: throbbing headache for 3 days, mild nausea\r\nDiagnosis: Tension or migraine headache\r\nHistory of Patient: Taking ibuprofen twice daily for pain relief\r\nPlan Of Action: Prescribe sumatriptan as needed and follow up in two weeks", "medications": "", "assessment": ""}
```
*(Note: Because the training set came from MTS-Dialog where most examples are single-section `GENHX` notes, the model placed the full summary into `history` and omitted the trailing `"plan"` key here — another reason to pair fine-tuning with grammar-constrained JSON decoding (GBNF) in `llama.cpp` and multi-section training data in production.)*

---

## 6. What I Would Change With a Week and a Larger GPU

With a full week and a larger GPU (e.g., an A100), I would train on **full multi-section clinical encounters** such as ACI-Bench combined with MTS-Dialog so the model learns to populate all five JSON fields simultaneously from realistic, longer conversations. I would compare `Qwen2.5-3B-Instruct` and `Llama-3.2-3B-Instruct` with systematic hyperparameter sweeps (LoRA rank, learning rate, and early stopping on a validation split) and apply **DPO or rejection sampling** specifically targeting factual faithfulness to eliminate negation flips and runaway loops. At inference time, I would enforce **grammar-constrained JSON decoding (GBNF)** in `llama.cpp` to guarantee 100% schema compliance on-device, and add an automated **LLM-as-a-judge / NLI faithfulness check** alongside ROUGE-L to measure hallucinations quantitatively.

---

## 7. Tools & Documentation Used

- **Libraries & Docs:** Unsloth, Hugging Face `transformers`, `trl`, `peft`, `datasets`, `rouge-score`, `llama.cpp`.
- **AI Assistants:** Used Antigravity (AI coding assistant) for notebook scaffolding, debugging, and README drafting. All code, training runs, evaluation metrics, and error analyses were executed and verified directly.
