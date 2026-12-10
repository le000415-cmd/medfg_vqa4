"""ClinFusion evaluation protocol (closed = lettered MCQ with strict <answer> tag + regex fallback; open = LLM judge),
re-implemented for MedFG-VQA.

Source: ClinFusion, eval/Evaluation/evaluators/evaluator_general.py (`_prepare_mcq_prompt`, `_prepare_open_prompt`,
`_eval_mcq`, `_parse_mcq_with_regex`, `_eval_mcq_regex_fallback`, `_eval_open`, `_parse_structured_text_output`,
`truncate_by_word`), github.com/alibaba-damo-academy/ClinFusion (commit 2db9d00), Apache License 2.0. Prompts and
parsing rules are copied verbatim; the shipped evaluator config is use_regex_fallback=True, use_llm_fallback=False.

Protocol
  items      : ClinFusion's own file eval/Evaluation/datasets/general_eval_data_with_tags_v1.jsonl (sources vqa_rad,
               path_vqa, slake): eval_method "mcq" (closed; options given, e.g. {"A": "yes", "B": "no"}) or "open".
  generation : the prompt below + the image; ClinFusion's own runs use greedy decoding, max 4096 new tokens.
  closed     : output must be exactly <answer>X</answer> (after </think>, truncated to 200 words); otherwise the
               regex fallback (keyword 'answer is ...', leading letter, single unambiguous letter mention).
  open       : judge (GPT-4.1 in the paper; any OpenAI-compatible model here), temperature 0, max 8192 tokens,
               verdict [JUDGEMENT] correct / incorrect; unparsable verdict = 0.
  metric     : mean accuracy, overall and per eval_method.
"""
import re

GEN_KWARGS = dict(max_new_tokens=4096, temperature=0.0, top_p=1.0)
JUDGE_MODEL = "gpt-4.1"
JUDGE_KWARGS = dict(max_tokens=8192, temperature=0.0)
MAX_WORDS = 200


def truncate_by_word(text: str, max_words: int = MAX_WORDS) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words])


def mcq_prompt(question: str, options: dict, has_image: bool = True) -> str:
    options_str = "\n".join([f"{key}: {value}" for key, value in options.items()])
    valid_option_keys = ", ".join(options.keys())
    if has_image:
        start_str = "Answer the following multiple-choice question based on the provided image(s).\n\n"
    else:
        start_str = "Answer the following multiple-choice question.\n\n"
    return (
        f"{start_str}"
        f"Question: {question}\n\n"
        f"Options:\n{options_str}\n\n"
        f"""---
    **CRITICAL INSTRUCTIONS FOR AUTOMATED GRADING:**
    This is a single-choice question. You must select **ONE AND ONLY ONE** option.

    1.  Your entire output must be ONLY the **single uppercase letter** of the correct option. The valid letters for this question are: {valid_option_keys}.
    2.  This single letter MUST be enclosed in `<answer></answer>` tags.
    3.  DO NOT provide any reasoning, explanations, or any text before or after the tags.

    **Correct Format Example:**
    If 'A' is the correct option:
    <answer>A</answer>

    **Incorrect Format Examples (THESE WILL FAIL AUTOMATED GRADING):**
    -   `The correct answer is <answer>A</answer>` (Contains extra text)
    -   `A` (Missing tags)
    -   `<answer>A: Option Text</answer>` (Contains option text, not just the letter)
    -   `<answer>G2</answer>` (Contains the option's value instead of its letter key)
    -   `<answer>BDEFGI</answer>` (**INVALID**: Contains multiple letters. You must choose only one.)

    Provide your single-letter answer now.
    """
    )


def open_prompt(question: str, has_image: bool = True) -> str:
    if has_image:
        start_str = "Analyze the following image(s) and provide a concise, direct answer to the following question.\n\n"
    else:
        start_str = "Analyze the following question and provide a concise, direct answer.\n\n"
    return f"{start_str}Question: {question}\n\nAnswer:"


def parse_mcq_with_regex(response_text: str, valid_options):
    text = response_text.strip().upper()
    valid_options = [opt.upper() for opt in valid_options]
    for keyword in ['answer is', 'choice is', 'option is', 'is:', 'is']:
        pattern = re.compile(f"\\b{re.escape(keyword)}\\s*[:\\-]?\\s*\\b({'|'.join(valid_options)})\\b")
        m = pattern.search(text)
        if m:
            return m.group(1), f"Found choice via keyword '{keyword}'"
    m = re.compile(r"^\s*\(?(" + "|".join(valid_options) + r")\b").match(text)
    if m:
        return m.group(1), "Found choice as the first character in the response"
    found = [o for o in valid_options if re.search(r'\b' + o + r'\b', text)]
    if len(found) == 1:
        return found[0], "Found a single, unambiguous mention of a valid option key"
    if len(found) > 1:
        return None, f"Response is ambiguous; mentions multiple options: {', '.join(found)}"
    return None, "No specific choice could be deterministically parsed from the response"


def score_mcq(generation: str, options: dict, ground_truth: str) -> dict:
    """Strict <answer>X</answer> parse, then the regex fallback (ClinFusion's shipped config)."""
    gt = str(ground_truth).strip().upper()
    parsed = truncate_by_word(generation.split("</think>")[-1].strip())
    m = re.fullmatch(r"<answer>(.*?)</answer>", parsed.strip(), re.DOTALL)
    if m and m.group(1).strip() in options.keys():
        choice = m.group(1).strip()
        return {"accuracy": 1.0 if choice == gt else 0.0, "choice": choice, "format_error": False}
    choice, reason = parse_mcq_with_regex(parsed, list(options.keys()))
    return {"accuracy": 1.0 if choice and choice == gt else 0.0, "choice": choice, "format_error": True,
            "regex_reason": reason}


def judge_open_prompt(question: str, ground_truth: str, model_generation: str) -> str:
    # NB: ClinFusion passes the FULL generation (not the </think>-stripped one) to the judge; kept as is.
    return f"""
        Your task is to determine whether the user's answer is correct based on the provided questions and standard answers (for example, if the user expresses a similar meaning to the standard answer, or another interpretation of the standard answer, it is considered correct.)

        [QUESTION]:
        {question}

        [GROUND TRUTH ANSWER]:
        {ground_truth}

        [MODEL'S ANSWER]:
        {model_generation}
        ---

        Provide your verdict in the following structured format. Do not use JSON.
        - `[JUDGEMENT]`: Write `correct` or `incorrect` on the next line.
        - `[REASONING]`: Write a brief explanation for your decision on the next line.

        Example of the required output format:
        [JUDGEMENT]
        correct
        [REASONING]
        The standard answer is right, and the user's answer is right frontal lobe, they express the same meaning, so it is correct.
        """


def parse_structured_text_output(llm_output: str) -> dict:
    pattern = re.compile(r'\[([A-Z_]+)\]\s*(.*?)(?=\s*\[[A-Z_]+\]|\Z)', re.DOTALL)
    matches = pattern.findall(llm_output)
    if not matches:
        raise ValueError("Could not find any structured headers like [HEADER] in the output.")
    return {h.strip().lower(): c.strip().replace("\n", " ").strip() for h, c in matches}


def judge_open(client, question: str, ground_truth: str, generation: str, model: str = JUDGE_MODEL) -> dict:
    """`client` = openai.OpenAI(base_url=..., api_key=...). Returns {"accuracy", "judgement" | "judge_error"}."""
    out = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": judge_open_prompt(question, ground_truth, generation)}],
        **JUDGE_KWARGS).choices[0].message.content
    try:
        r = parse_structured_text_output(out)
        if "judgement" not in r:
            raise ValueError("Judger output missing 'judgement' key.")
        return {"accuracy": 1.0 if r["judgement"].lower() == "correct" else 0.0, "judgement": r["judgement"]}
    except ValueError as e:
        return {"accuracy": 0.0, "judge_error": str(e), "raw": out}
