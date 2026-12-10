"""CPU tests of the MediX-R1 and ClinFusion protocol code (fake judge, no network). Run: python -m pytest tests -q"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from protocols import clinfusion as CF  # noqa: E402
from protocols import medix as MX  # noqa: E402


class FakeClient:
    """OpenAI-like client returning scripted judge outputs; records the conversations it saw."""
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, **kw):
        self.calls.append(([dict(m) for m in messages], kw))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.outputs.pop(0)))])


def test_medix_majority_and_reevaluate_rounds():
    c = FakeClient(['```json\n{"score": 1}\n```', '<think>x</think>{"score": 0}', '{"score": 1}'])
    assert MX.judge(c, "q?", "yes", "<think>hmm</think>Yes.") == 1
    assert len(c.calls) == 3
    last_msgs, kw = c.calls[-1]
    assert last_msgs[-2]["role"] == "assistant" and kw["max_tokens"] == 512 and kw["temperature"] == 0.0
    assert "Yes." in last_msgs[0]["content"][0]["text"] and "hmm" not in last_msgs[0]["content"][0]["text"]
    c = FakeClient(['{"score": 0}', '{"score": 1}', '{"score": 0}'])
    assert MX.judge(c, "q?", "no", "yes") == 0


def test_medix_prompt_verbatim_markers():
    p = MX.judge_prompt("Q", "A", "P")
    assert p.startswith("You are a medical expert.") and p.endswith("``` /no_think") and '"score": <score>' in p


def test_clinfusion_mcq_strict_and_regex_fallback():
    opts = {"A": "yes", "B": "no"}
    assert CF.score_mcq("<answer>A</answer>", opts, "A") == {"accuracy": 1.0, "choice": "A", "format_error": False}
    r = CF.score_mcq("The answer is B", opts, "B")
    assert r["accuracy"] == 1.0 and r["format_error"] and r["choice"] == "B"
    assert CF.score_mcq("A and B are both plausible", opts, "B")["choice"] == "A"  # rule 2: leading letter
    assert CF.score_mcq("both A and B are plausible", opts, "A")["accuracy"] == 0.0  # rule 3: ambiguous -> 0
    assert CF.score_mcq("<think>long</think><answer>B</answer>", opts, "A")["accuracy"] == 0.0


def test_clinfusion_prompts():
    p = CF.mcq_prompt("is it?", {"A": "yes", "B": "no"})
    assert "Options:\nA: yes\nB: no" in p and "The valid letters for this question are: A, B." in p
    assert CF.open_prompt("what?").endswith("Question: what?\n\nAnswer:")


def test_clinfusion_open_judge():
    c = FakeClient(["[JUDGEMENT]\ncorrect\n[REASONING]\nsame meaning"])
    assert CF.judge_open(c, "q", "left lung", "the left one")["accuracy"] == 1.0
    c = FakeClient(["I think it's fine"])
    r = CF.judge_open(c, "q", "a", "b")
    assert r["accuracy"] == 0.0 and "judge_error" in r


def test_audit_mc_shortcuts():
    import audit_mc as A
    rows = [{"question": "how many lesions are seen?", "options": ["horsehoe kidney", "2", "gi", "pons"], "answer_idx": 1},
            {"question": "what organ is shown?", "options": ["liver", "epstein", "lsd", "preservative"], "answer_idx": 0}]
    r = A.audit(rows, ["liver", "liver", "2", "pons"])
    assert r["type_unique"] == (1, 2) and r["question_type"] == (1, 1) and r["answer_prior"] == (2, 2)
    assert A.answer_type("3 cm") == "number" and A.answer_type("left") == "side" and A.answer_type("ct") == "modality"
