# How easy are the multiple-choice distractors? An image-free audit

## Claim
The multiple-choice (MC) test sets built by `scripts/prepare_hf_vqa.py` (this repository's reading of the MedFG-VQA / LLaVA-Med protocol: *reference answer + 3 distractors from the training answer pool*) contain distractors that are, most of the time, unrelated to the question. A large part of the open-question MC accuracy is therefore reachable **without looking at the image**, and on PathVQA **without even reading the question**.

## How the MC sets are built (`scripts/prepare_hf_vqa.py`, `medfg/data.make_mc_from_open`)
1. Closed questions (reference `yes`/`no`) get options `[yes, no]`.
2. Pool = the sorted set of **distinct** answers of all open questions (train + test).
3. For each open test question: draw 3 distractors **uniformly** from the pool minus the reference (`random.Random(0)`), add the reference, shuffle.

Nothing conditions the draw on the question type, the organ, the modality or the answer's frequency. Real examples from the generated `test_mc.jsonl` (VQA-RAD):

| Question | Options (correct in bold) |
|---|---|
| which side of the heart border is obscured? | horsehoe kidney · gi · l2-3 · **right** |
| is the colon more prominent on the patient's right or left side? | the 3rd ventricle and the lateral ventricles · pons · **left** · midline |
| where is the colon most prominent from this view? | **left** · t2-mri · varicocele · underneath the right hemidiaphragm |
| where are the kidney? | in the bowels · appendicitis · 5.6cm focal, predominantly hypodense · **not seen here** |

## Image-free shortcuts measured (`audit_mc.py`)
Sets produced by **this repository's unmodified `scripts/prepare_hf_vqa.py`** (HF `flaviagiammarino/vqa-rad`, `flaviagiammarino/path-vqa`). Open questions have 4 options (chance 25%); closed questions 2 options (chance 50%).

| Shortcut (no image) | VQA-RAD open (200) | PathVQA open (3,357) |
|---|---|---|
| **Answer prior**: pick the option that is the most frequent answer in the training set (question not read) | **32.0%** (64/200) | **64.0%** (2,148/3,357) |
| **Question type**: the question asks for a number / side / modality / plane, and the correct option is the only option of that type | **70.2%** (33/47 such questions) | 37.5% (15/40) |
| Type uniqueness: the correct option is the only number / side / modality / plane option | 26.0% (52/200) | 1.2% (39/3,357) |
| Word overlap: pick the option sharing the most words with the question | 20.0% (40/200) | 3.2% (107/3,357) |
| Blind LM: SmolLM2-360M-Instruct (MedFG-VQA's own LLM, untrained) scores the options from the question alone | 28.5% (57/200) | 24.0% (144/600, random subset) |

Closed questions, blind LM: VQA-RAD 53.8% (135/251), PathVQA 36.3% (218/600; below chance, a yes/no likelihood bias).

## Reading
- **PathVQA, answer prior: 64% with no image and no question.** The pool holds 4,099 distinct answers, most of them rare; uniform sampling almost always draws rare distractors, while the reference is often a common answer. A model fine-tuned on the training split learns these answer frequencies, and option-likelihood scoring (`evaluate.py --mode likelihood`) rewards exactly that.
- **VQA-RAD, question type: 70%.** When the question asks "which side / how many / which modality / which plane", the correct option is usually the only option of the right kind.
- **An untrained text-only LM does not exploit these shortcuts by itself** (blind SmolLM2: about chance). The shortcuts become available once a model has been trained on the dataset's answer distribution, or on question–answer type matching, both of which happen during fine-tuning.
- Consistent with this, this repository's own image controls on VQA-RAD (run `v4compile_s7`, `evaluate.py` likelihood, fp32) lose only 4.3 points with an all-grey image (62.8% → 58.5%) and 3.8 points with another question's image (59.0%).
- Open questions (4-way MC) then score **higher** than closed yes/no questions (2-way) in MC protocols, the reverse of every free-form evaluation.

## Caveats
- These are properties of this repository's builder. The MedFG-VQA authors have released neither code nor option files (nor has LLaVA-Med released its `test_w_options.json`), so the paper's own option sets cannot be audited; the paper only states "reference answer + distractors from the training answer pool", which is what this builder implements.
- The answer-type rules are simple regexes (`audit_mc.answer_type`); "other" answers are never counted as type-unique, so the type shortcuts are lower bounds.
- Blind-LM PathVQA figures use a random subset of 600 questions per type (seed 0).

## Reproduce
```bash
python scripts/prepare_hf_vqa.py --dataset vqa-rad  --out data/vqarad
python scripts/prepare_hf_vqa.py --dataset path-vqa --out data/pathvqa
python audit_mc.py --mc data/vqarad/test_mc.jsonl  --train data/vqarad/train.jsonl  --blind_lm HuggingFaceTB/SmolLM2-360M-Instruct
python audit_mc.py --mc data/pathvqa/test_mc.jsonl --train data/pathvqa/train.jsonl --blind_lm HuggingFaceTB/SmolLM2-360M-Instruct --blind_max 600
```
(CPU is enough: about 40 minutes for both datasets with 16 cores.)
