"""MediX-R1 evaluation protocol (free-form answer + LLM judge), re-implemented for MedFG-VQA.

Source: MediX-R1, eval/utils.py (`generate`, `evaluate`, `_run_eval_rounds`), github.com/mbzuai-oryx/MediX-R1,
arXiv 2602.23363. MediX-R1 is released under CC-BY-NC-SA 4.0 (research use only); the judge prompt below is
copied verbatim from it.

Protocol
  generation : user turn = image (JPEG) + the raw question; no system prompt; greedy (temperature 0, top_p 1),
               max 2048 new tokens.
  judge      : Qwen/Qwen3-14B (OpenAI-compatible server, temperature 0, top_p 1, max 512 tokens), BASE_PROMPT,
               3 rounds in one conversation (after each verdict: "Please reevaluate and make sure your judgment is
               correct."), score = 1 if at least 2 of the 3 rounds say 1, else 0. Text after </think> only.
  metric     : mean score over all questions (MediX-R1 reports no closed/open split; we add one, split on the
               reference answer being yes/no).
"""
import json

GEN_KWARGS = dict(max_new_tokens=2048, temperature=0.0, top_p=1.0)
JUDGE_MODEL = "Qwen/Qwen3-14B"
JUDGE_KWARGS = dict(max_tokens=512, temperature=0.0, top_p=1.0)
REEVALUATE = "Please reevaluate and make sure your judgment is correct."


def strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    if "</thinking>" in text:
        return text.split("</thinking>")[-1].strip()
    return text


def judge_prompt(question: str, correct_answer: str, predicted_answer: str) -> str:
    no_think_suffix = " /no_think"
    return f"""You are a medical expert.

Your task is to evaluate whether the Predicted Answer correctly answers the Medical Question, based on the Ground Truth (Correct Answer) provided.

Question:
{question}

Correct Answer:
{correct_answer}

Predicted Answer:
{predicted_answer}

Score 1 if the predicted answer matches the correct answer either fully in text or by indicating the correct option label (e.g., "B", "Option B", or a paraphrased version that clearly identifies the correct choice). Score 0 if the predicted answer is incorrect or points to the wrong option.

Respond strictly in the following JSON format:

```json
{{
"score": <score>
}}
```{no_think_suffix}"""


def _round_score(out: str):
    out = strip_think(out)
    start, end = out.find("{"), out.rfind("}") + 1
    return json.loads(out[start:end])["score"]  # raw value, as MediX-R1 (counted with scores.count(1))


def judge(client, question: str, answer: str, response: str, model: str = JUDGE_MODEL, rounds: int = 3) -> int:
    """MediX-R1 binary judgement: 3 rounds, majority vote. `client` = openai.OpenAI(base_url=..., api_key=...)."""
    messages = [{"role": "user", "content": [{"type": "text",
                                              "text": judge_prompt(question, answer, strip_think(response))}]}]
    scores = []
    for _ in range(rounds):
        out = client.chat.completions.create(model=model, messages=messages, **JUDGE_KWARGS).choices[0].message.content
        messages.append({"role": "assistant", "content": [{"type": "text", "text": out}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": REEVALUATE}]})
        scores.append(_round_score(out))
    return 1 if scores.count(1) >= 2 else 0
