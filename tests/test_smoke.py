"""CPU smoke tests with tiny random backbones (no downloads). Run: python -m pytest tests -q"""
import json
import os
import sys
import tempfile

# smoke tests always run on CPU, so they never land on someone else's GPU (run 3: OOM on GPU 0)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from medfg.config import MedFGConfig  # noqa: E402
from medfg.modules import FreqMemoryFusion, GraphAwareCrossAttention, dct_matrix  # noqa: E402


def test_dct_orthonormal():
    C = dct_matrix(64)
    assert torch.allclose(C @ C.t(), torch.eye(64), atol=1e-5)


def test_fmf_fast_idct_matches_exact():
    torch.manual_seed(0)
    x = torch.randn(2, 81, 128)
    a = FreqMemoryFusion(128, 16, 4, exact_idct=False)
    b = FreqMemoryFusion(128, 16, 4, exact_idct=True)
    b.load_state_dict(a.state_dict())
    assert torch.allclose(a(x), b(x), atol=1e-5)


def test_fmf_variants_and_div_loss():
    x = torch.randn(2, 81, 128, requires_grad=True)
    for t in ("dct", "fft", "none"):
        m = FreqMemoryFusion(128, 16, 4, transform=t)
        y = m(x)
        assert y.shape == x.shape
        (y.sum() + m.diversity_loss()).backward()
        assert m.memory.grad is not None
    m = FreqMemoryFusion(128, 16, 4)
    assert m.diversity_loss().item() < 1e-6  # orthogonal init -> ~0


def test_gaca():
    g = GraphAwareCrossAttention(64, 4, 5)
    img, txt = torch.randn(2, 81, 64), torch.randn(2, 7, 64)
    mask = torch.ones(2, 7, dtype=torch.bool); mask[1, 4:] = False
    y = g(img, txt, mask)
    assert y.shape == img.shape and torch.isfinite(y).all()
    # masked text tokens must not affect the output
    txt2 = txt.clone(); txt2[1, 4:] = 100.0
    assert torch.allclose(y[1], g(img, txt2, mask)[1], atol=1e-5)


def _tiny_model():
    from transformers import SiglipVisionConfig, SiglipVisionModel, LlamaConfig, LlamaForCausalLM, AutoTokenizer
    from medfg.model import MedFGVQA
    vis = SiglipVisionModel(SiglipVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                               num_attention_heads=4, image_size=56, patch_size=14))
    tok = None
    try:
        tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
    except Exception:
        pass
    if tok is None:
        return None
    llm = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2))
    cfg = MedFGConfig(mp_shuffle_factor=2, image_size=56, fmf_memory_size=16, fmf_topk=4, gaca_heads=4, gaca_knn_k=2)
    return MedFGVQA(cfg, vision=vis, llm=llm, tokenizer=tok)


def test_end_to_end_train_and_eval():
    from PIL import Image
    from torch.utils.data import DataLoader
    from medfg.data import VQADataset, MCDataset, Collator
    from evaluate import evaluate_mc
    model = _tiny_model()
    if model is None:
        print("tokenizer unavailable offline; skipping e2e"); return
    with tempfile.TemporaryDirectory() as d:
        for i in range(4):
            Image.new("RGB", (64, 64), (i * 60, 0, 0)).save(f"{d}/{i}.png")
        with open(f"{d}/train.jsonl", "w") as f:
            for i in range(4):
                f.write(json.dumps({"image": f"{i}.png", "question": "What modality?", "answer": "CT scan"}) + "\n")
        with open(f"{d}/mc.jsonl", "w") as f:
            for i in range(4):
                f.write(json.dumps({"image": f"{i}.png", "question": "Modality?", "options": ["CT", "MRI", "X-ray"], "answer_idx": 0}) + "\n")
        ds = VQADataset(f"{d}/train.jsonl", 56)
        coll = Collator(model.tokenizer, model.num_image_tokens)
        batch = next(iter(DataLoader(ds, 2, collate_fn=coll)))
        assert batch["image_mask"].sum(1).tolist() == [model.num_image_tokens] * 2
        opt = torch.optim.AdamW(model.param_groups())
        losses = []
        model.train()
        for _ in range(15):
            out = model(**batch); out["loss"].backward(); opt.step(); opt.zero_grad()
            losses.append(out["lm_loss"].item())
        assert losses[-1] < losses[0], losses
        assert all(p.grad is None for p in model.vision.parameters())
        res = evaluate_mc(model, MCDataset(f"{d}/mc.jsonl", 56), torch.device("cpu"), 2, workers=0)
        assert 0 <= res["accuracy"] <= 1
        model.save_trainable(f"{d}/ck.pt"); model.load_trainable(f"{d}/ck.pt")
        gen = model.generate(**{k: v for k, v in batch.items() if k != "labels"}, max_new_tokens=3)
        assert gen.shape[0] == 2
        print("losses", losses[0], "->", losses[-1], "mc acc", res)



def test_likelihood_eval_and_train_script():
    """Run train.py end-to-end (tiny model) and check metrics/log files are written."""
    import train as train_mod
    from PIL import Image
    from medfg.config import MedFGConfig
    from medfg.data import MCDataset
    from evaluate import evaluate_mc_likelihood
    tiny = _tiny_model()
    if tiny is None:
        return
    with tempfile.TemporaryDirectory() as d:
        for i in range(8):
            Image.new("RGB", (64, 64), (i * 30, 0, 0)).save(f"{d}/{i}.png")
        with open(f"{d}/train.jsonl", "w") as f:
            for i in range(8):
                f.write(json.dumps({"image": f"{i}.png", "question": "Abnormal?", "answer": "yes" if i % 2 else "no"}) + "\n")
        with open(f"{d}/mc.jsonl", "w") as f:
            for i in range(6):
                f.write(json.dumps({"image": f"{i}.png", "question": "Abnormal?", "options": ["yes", "no", "left lung"],
                                    "answer_idx": i % 2, "qtype": "closed" if i < 4 else "open"}) + "\n")
        res = evaluate_mc_likelihood(tiny, MCDataset(f"{d}/mc.jsonl", 56), torch.device("cpu"), 8)
        assert res["n"] == 6 and set(res["groups"]) == {"closed", "open"}
        tiny.cfg.save(f"{d}/cfg.json")
        train_mod.MedFGVQA = lambda cfg: _tiny_model()
        sys.argv = ["train.py", "--train", f"{d}/train.jsonl", "--val", f"{d}/mc.jsonl", "--out", f"{d}/run",
                    "--config", f"{d}/cfg.json", "--batch_size", "2", "--workers", "0",
                    "--log_every", "2", "--eval_every", "4", "--profile", "--pad_to", "8"]
        train_mod.main()
        recs = [json.loads(l) for l in open(f"{d}/run/metrics.jsonl")]
        kinds = {r["kind"] for r in recs}
        assert {"train", "eval", "summary"} <= kinds, kinds
        tr = [r for r in recs if r["kind"] == "train"][0]
        for k in ("tokens_per_s", "samples_per_s", "data_wait_frac", "img_tokens", "ans_tokens"):
            assert k in tr
        assert os.path.exists(f"{d}/run/best.pt") and os.path.exists(f"{d}/run/train_log.txt")
        print("train metrics sample:", {k: tr[k] for k in ("s_per_step", "tokens_per_s", "data_wait_frac")})


def test_speedups_are_numerically_equivalent():
    """Each v3 speed-up must reproduce the v2 computation."""
    from PIL import Image
    from torch.utils.data import DataLoader
    from medfg.data import VQADataset, MCDataset, Collator
    from medfg.cache import build_vision_cache
    from evaluate import evaluate_mc_likelihood, evaluate_mc_likelihood_naive
    torch.manual_seed(0)
    model = _tiny_model()
    if model is None:
        return
    model.eval()
    with tempfile.TemporaryDirectory() as d:
        for i in range(6):
            Image.new("RGB", (64, 64), (i * 40, 255 - i * 40, 0)).save(f"{d}/{i}.png")
        with open(f"{d}/train.jsonl", "w") as f:
            for i in range(10):  # 10 questions over 6 images -> some images repeat
                f.write(json.dumps({"image": f"{i % 6}.png", "question": "Abnormal finding" + "?" * (i % 3),
                                    "answer": ["yes", "no", "left lower lobe"][i % 3]}) + "\n")
        with open(f"{d}/mc.jsonl", "w") as f:
            for i in range(9):
                f.write(json.dumps({"image": f"{i % 6}.png", "question": "Which side" + "?" * (i % 4),
                                    "options": ["left", "right", "both lungs", "none"][: 2 + i % 3],
                                    "answer_idx": i % 2, "qtype": "closed" if i % 2 else "open"}) + "\n")
        ds = VQADataset(f"{d}/train.jsonl", 56)
        coll = Collator(model.tokenizer, model.num_image_tokens)
        batch = coll([ds[i] for i in range(10)])
        b = {k: v for k, v in batch.items()}
        # 1) scatter splice == mask splice (forward + gradients)
        outs = {}
        for mode in ("mask", "scatter"):
            model.cfg.splice_mode = mode
            model.zero_grad()
            o = model(**b)
            o["loss"].backward()
            outs[mode] = (o["loss"].item(), model.mp.proj.weight.grad.clone())
        assert abs(outs["mask"][0] - outs["scatter"][0]) < 1e-5
        assert torch.allclose(outs["mask"][1], outs["scatter"][1], atol=1e-5)
        # 2) image positions from the collator point at the image tokens
        assert torch.equal(batch["image_mask"].nonzero()[:, 1].view(10, -1), batch["image_pos"])
        # 3) cached features == live encoder
        cache = build_vision_cache(model, ds, torch.device("cpu"), batch_size=4, workers=0, log=lambda m: None)
        ds.return_image_ids = True
        cb = coll([ds[i] for i in range(10)])
        cb["vision_feats"] = cache[cb.pop("image_idx")]
        with torch.no_grad():
            l_live = model(**b)["loss"].item()
            l_cache = model(**cb)["loss"].item()
        assert abs(l_live - l_cache) < 1e-3, (l_live, l_cache)  # cache stored in bf16
        # 4) fast likelihood eval == naive eval (same per-question scores -> same accuracy)
        mc = MCDataset(f"{d}/mc.jsonl", 56)
        fast = evaluate_mc_likelihood(model, mc, torch.device("cpu"), 4, workers=0)
        naive = evaluate_mc_likelihood_naive(model, mc, torch.device("cpu"), 8)
        assert fast["accuracy"] == naive["accuracy"] and fast["groups"] == naive["groups"], (fast, naive)
        vc = build_vision_cache(model, mc, torch.device("cpu"), batch_size=4, workers=0, log=lambda m: None)
        cached = evaluate_mc_likelihood(model, mc, torch.device("cpu"), 4, workers=0, vision_cache=vc)
        assert cached["accuracy"] == naive["accuracy"], (cached, naive)
        print("equivalence ok:", outs["mask"][0], l_cache, fast["accuracy"])



def test_cache_does_not_change_training():
    """Bench run 3, variant D: with the cache on, the loss at step 100 differed (2.17 vs 2.28).
    With a dedicated shuffle generator and an fp32 cache, cached and live runs must match."""
    import train as train_mod
    from PIL import Image
    if _tiny_model() is None:
        return
    with tempfile.TemporaryDirectory() as d:
        for i in range(8):
            Image.new("RGB", (64, 64), (i * 30, 90, 255 - i * 30)).save(f"{d}/{i}.png")
        with open(f"{d}/train.jsonl", "w") as f:
            for i in range(16):
                f.write(json.dumps({"image": f"{i % 8}.png", "question": "Abnormal" + "?" * (i % 3),
                                    "answer": ["yes", "no", "left lung"][i % 3]}) + "\n")
        _tiny_model().cfg.save(f"{d}/cfg.json")
        losses = {}
        for name, extra in (("live", ["--no_cache_vision"]), ("cache", ["--cache_dtype", "fp32"])):
            torch.manual_seed(123)
            train_mod.MedFGVQA = lambda cfg: _tiny_model()
            sys.argv = ["train.py", "--train", f"{d}/train.jsonl", "--out", f"{d}/{name}",
                        "--config", f"{d}/cfg.json", "--batch_size", "4", "--workers", "2",
                        "--log_every", "1", "--seed", "7"] + extra
            train_mod.main()
            losses[name] = [json.loads(l)["lm"] for l in open(f"{d}/{name}/metrics.jsonl")
                            if '"kind": "train"' in l]
        assert len(losses["live"]) == len(losses["cache"]) == 8
        diff = max(abs(a - b) for a, b in zip(losses["live"], losses["cache"]))
        assert diff < 1e-4, (losses, diff)
        print("cache vs live max loss diff:", diff)



def test_eval_many_and_fp32():
    """eval_many.py scores several checkpoints in one process and matches evaluate.py."""
    import eval_many
    import evaluate as ev
    from PIL import Image
    from medfg.data import MCDataset
    m0 = _tiny_model()
    if m0 is None:
        return
    with tempfile.TemporaryDirectory() as d:
        for i in range(4):
            Image.new("RGB", (64, 64), (i * 60, 30, 200)).save(f"{d}/{i}.png")
        with open(f"{d}/mc.jsonl", "w") as f:
            for i in range(6):
                f.write(json.dumps({"image": f"{i % 4}.png", "question": "Side" + "?" * i,
                                    "options": ["left", "right", "both"], "answer_idx": i % 3}) + "\n")
        ckpts, expected = [], []
        def same_vision_model():
            torch.manual_seed(100)  # frozen encoder isn't in checkpoints; real runs load it pretrained
            return _tiny_model()
        for k in range(2):
            m = same_vision_model()
            torch.manual_seed(k)
            with torch.no_grad():  # make the two checkpoints' trainable weights differ
                for prm in list(m.mp.parameters()) + list(m.fmf.parameters()):
                    prm.add_(0.5 * torch.randn_like(prm))
            os.makedirs(f"{d}/r{k}")
            m.cfg.save(f"{d}/r{k}/config.json")
            m.save_trainable(f"{d}/r{k}/last.pt")
            ckpts.append(f"{d}/r{k}/last.pt")
            ev.set_eval_fp32(True)
            expected.append(ev.evaluate_mc_likelihood(m, MCDataset(f"{d}/mc.jsonl", 56),
                                                      torch.device("cpu"), 4, workers=0)["accuracy"])
        eval_many.MedFGVQA = lambda cfg: same_vision_model()
        sys.argv = ["eval_many.py", "--mc", f"{d}/mc.jsonl", "--fp32", "--batch_size", "4"] + ckpts
        eval_many.main()
        got = [json.load(open(f"{d}/r{k}/eval_likelihood_fp32full.json"))["accuracy"] for k in range(2)]
        assert got == expected, (got, expected)
        ev.set_eval_fp32(False)
        print("eval_many ok:", got)



def test_compiled_checkpoint_roundtrip():
    """Run 7: checkpoints saved from a torch.compile'd LLM had `llm._orig_mod.*` keys and
    could not be loaded into an uncompiled model. Both directions must work, incl. old files."""
    torch.manual_seed(100)
    a = _tiny_model()
    if a is None:
        return
    torch.manual_seed(100)
    b = _tiny_model()
    with torch.no_grad():
        for p_ in a.llm.parameters():
            p_.add_(1.0)
    a.llm = torch.compile(a.llm)  # wrapping is lazy: no compilation happens here
    assert any("_orig_mod" in k for k in a.state_dict())
    with tempfile.TemporaryDirectory() as d:
        a.save_trainable(f"{d}/new.pt")
        assert not any("_orig_mod" in k for k in torch.load(f"{d}/new.pt"))
        # an OLD-style checkpoint with the prefix (what run 7 produced)
        torch.save({k: v for k, v in a.state_dict().items() if not k.startswith("vision.")}, f"{d}/old.pt")
        for f in ("new.pt", "old.pt"):
            b.load_trainable(f"{d}/{f}")
            w_a = a.llm._orig_mod.model.embed_tokens.weight
            assert torch.equal(b.llm.model.embed_tokens.weight, w_a), f
        # and loading into a compiled model
        c = _tiny_model(); c.llm = torch.compile(c.llm)
        c.load_trainable(f"{d}/old.pt")
        assert torch.equal(c.llm._orig_mod.model.embed_tokens.weight, w_a)
    print("compiled checkpoint roundtrip ok")



def test_profiler_decode_matches_hf_generate_and_runs():
    """profile_inference.py: the timed KV-cache greedy loop must produce exactly the tokens
    HF generate produces (batched, left-padded), and the whole benchmark must run end to end."""
    import profile_inference as pi
    from PIL import Image
    from medfg.data import VQADataset, Collator
    torch.manual_seed(100)
    model = _tiny_model()
    if model is None:
        return
    model.eval()
    with tempfile.TemporaryDirectory() as d:
        for i in range(4):
            Image.new("RGB", (64, 64), (i * 60, 10, 90)).save(f"{d}/{i}.png")
        with open(f"{d}/test.jsonl", "w") as f:
            for i in range(6):
                f.write(json.dumps({"image": f"{i % 4}.png", "question": "What is shown" + " here" * i + "?",
                                    "answer": "x"}) + "\n")
        with open(f"{d}/mc.jsonl", "w") as f:
            for i in range(4):
                f.write(json.dumps({"image": f"{i}.png", "question": "Side?", "options": ["left", "right"],
                                    "answer_idx": i % 2}) + "\n")
        ds = VQADataset(f"{d}/test.jsonl", 56)
        coll = Collator(model.tokenizer, model.num_image_tokens, train=False)
        batch = coll([ds[i] for i in range(3)])  # different question lengths -> left padding
        model.llm.generation_config.eos_token_id = None
        dev = torch.device("cpu")
        amp = dict(device_type="cpu", dtype=torch.bfloat16, enabled=False)
        toks, fin, stage, step_t = pi.run_batch(model, batch, dev, amp, 6, pi.stop_ids(model.tokenizer),
                                                ignore_eos=True)
        ref = model.generate(**{k: v for k, v in batch.items() if k != "labels"}, max_new_tokens=6)
        assert torch.equal(toks, ref[:, :6]), (toks, ref)
        assert len(step_t) == 5 and all(b >= a for a, b in zip(step_t, step_t[1:]))
        # full benchmark run
        model.cfg.save(f"{d}/config.json"); model.save_trainable(f"{d}/last.pt")
        import medfg.model as mm
        orig = mm.MedFGVQA
        def fake(cfg):
            mm.MedFGVQA = orig  # _tiny_model itself imports MedFGVQA
            try:
                torch.manual_seed(100)
                return _tiny_model()
            finally:
                mm.MedFGVQA = fake
        mm.MedFGVQA = fake
        try:
            sys.argv = ["profile_inference.py", "--ckpt", f"{d}/last.pt", "--test", f"{d}/test.jsonl",
                        "--mc", f"{d}/mc.jsonl", "--out", f"{d}/hw", "--n", "4", "--batch_sizes", "1,2",
                        "--fixed_len", "4", "--warmup", "1", "--max_new_tokens", "5"]
            pi.main()
        finally:
            mm.MedFGVQA = orig
        R = json.load(open(f"{d}/hw/results.json"))
        assert {"gen_bs1", "gen_bs2", "fixed4_bs1", "mc_scoring"} <= set(R["runs"])
        r = R["runs"]["fixed4_bs1"]
        assert r["tokens_out"]["mean"] == 4 and r["tpot_ms"]["mean"] > 0
        assert "TTFT" in open(f"{d}/hw/report.md").read()
        print("profiler ok; fixed-len TPOT ms:", round(r["tpot_ms"]["mean"], 2))



def test_phase0_tools():
    """Phase 0: llm_fp32 loading path, blank/shuffle image controls, diagnose_modules.py."""
    import transformers
    import eval_many
    import evaluate as ev
    import diagnose_modules as dm
    from PIL import Image
    from medfg.config import MedFGConfig
    from medfg.model import MedFGVQA
    base = _tiny_model()
    if base is None:
        return
    # 1) --llm_fp32 asks transformers for fp32; default asks for the checkpoint dtype ("auto")
    seen = []
    orig_fp = transformers.AutoModelForCausalLM.from_pretrained
    def fake_fp(name, **kw):
        seen.append(kw.get("dtype", kw.get("torch_dtype")))
        return base.llm
    transformers.AutoModelForCausalLM.from_pretrained = fake_fp
    try:
        for dt in ("auto", "fp32"):
            cfg = MedFGConfig(**{**base.cfg.__dict__, "llm_dtype": dt})
            MedFGVQA(cfg, vision=base.vision, tokenizer=base.tokenizer)
    finally:
        transformers.AutoModelForCausalLM.from_pretrained = orig_fp
    assert seen == ["auto", torch.float32], seen
    # 2) image controls change the scores; 3) diagnostics run and report sane values
    with tempfile.TemporaryDirectory() as d:
        for i in range(6):
            Image.new("RGB", (64, 64), (i * 40, 255 - i * 40, (i * 90) % 255)).save(f"{d}/{i}.png")
        with open(f"{d}/mc.jsonl", "w") as f:
            for i in range(12):
                f.write(json.dumps({"image": f"{i % 6}.png", "question": "Side" + "?" * (i % 3),
                                    "options": ["left", "right", "both"], "answer_idx": i % 3}) + "\n")
        with open(f"{d}/test.jsonl", "w") as f:
            for i in range(6):
                f.write(json.dumps({"image": f"{i}.png", "question": "What" + "?" * i, "answer": "x"}) + "\n")
        def same_vision_model():
            torch.manual_seed(100)
            return _tiny_model()
        m = same_vision_model()
        os.makedirs(f"{d}/r0")
        m.cfg.save(f"{d}/r0/config.json"); m.save_trainable(f"{d}/r0/last.pt")
        eval_many.MedFGVQA = lambda cfg: same_vision_model()
        out = {}
        for mode in ("real", "blank", "shuffle"):
            sys.argv = ["eval_many.py", "--mc", f"{d}/mc.jsonl", "--fp32", "--batch_size", "6",
                        "--image_mode", mode, f"{d}/r0/last.pt"]
            eval_many.main()
            name = "likelihood_fp32full" + ("" if mode == "real" else f"_{mode}")
            out[mode] = json.load(open(f"{d}/r0/eval_{name}.json"))
        assert out["real"]["llm_dtype_scored"] == "torch.float32"
        assert all(o["n"] == 12 for o in out.values())
        ev.IMAGE_MODE = "real"; ev.set_eval_fp32(False)
        import medfg.model as mm
        orig = mm.MedFGVQA
        def fake(cfg):
            mm.MedFGVQA = orig
            try:
                return same_vision_model()
            finally:
                mm.MedFGVQA = fake
        mm.MedFGVQA = fake
        try:
            sys.argv = ["diagnose_modules.py", f"{d}/r0/last.pt", "--test", f"{d}/test.jsonl",
                        "--n", "6", "--out", f"{d}/diag"]
            dm.main()
        finally:
            mm.MedFGVQA = orig
        D = json.load(open(f"{d}/diag/diagnostics.json"))["per_ckpt"][0]
        assert 0 < D["fmf"]["retrieval_entropy"] <= 1.0 + 1e-6
        assert abs(D["fmf"]["alpha"] - 0.1) < 1e-6          # untrained checkpoint -> init value
        assert D["fmf"]["memory_offdiag_cos"] < 1e-4          # orthogonal init
        assert 0 <= D["gaca"]["gate_mean"] <= 1
        print("phase0 tools ok:", {k: round(v["accuracy"], 3) for k, v in out.items()},
              "entropy", round(D["fmf"]["retrieval_entropy"], 3))



def test_compare_hw_ab():
    """compare_hw.py: interleaved A/B on the same preprocessed requests; GACA stage ~0 when removed."""
    import compare_hw
    import medfg.model as mm
    from PIL import Image
    from medfg.config import MedFGConfig
    base = _tiny_model()
    if base is None:
        return
    with tempfile.TemporaryDirectory() as d:
        for i in range(4):
            Image.new("RGB", (64, 64), (i * 60, 20, 120)).save(f"{d}/{i}.png")
        with open(f"{d}/test.jsonl", "w") as f:
            for i in range(6):
                f.write(json.dumps({"image": f"{i % 4}.png", "question": "What" + "?" * i, "answer": "x"}) + "\n")
        for name, gaca in (("full", True), ("nogaca", False)):
            os.makedirs(f"{d}/{name}")
            cfg = MedFGConfig(**{**base.cfg.__dict__, "use_gaca": gaca})
            cfg.save(f"{d}/{name}/config.json")
            m = _tiny_model()
            if not gaca:
                m.gaca = None
            m.save_trainable(f"{d}/{name}/last.pt")
        orig = mm.MedFGVQA
        def fake(cfg):
            mm.MedFGVQA = orig
            try:
                torch.manual_seed(100)
                t = _tiny_model()
                if not cfg.use_gaca:
                    t.gaca = None
                t.cfg = cfg
                return t
            finally:
                mm.MedFGVQA = fake
        mm.MedFGVQA = fake
        try:
            sys.argv = ["compare_hw.py", f"{d}/full/last.pt", f"{d}/nogaca/last.pt", "--names", "full,nogaca",
                        "--test", f"{d}/test.jsonl", "--n", "6", "--new_tokens", "4", "--warmup", "1",
                        "--out", f"{d}/ab"]
            compare_hw.main()
        finally:
            mm.MedFGVQA = orig
        R = json.load(open(f"{d}/ab/ab_results.json"))
        assert R["models"]["nogaca"]["stage_ms_mean"]["gaca"] < R["models"]["full"]["stage_ms_mean"]["gaca"]
        assert R["paired_vs_first"]["nogaca"]["gpu_ttft_ms"]["n"] == 6
        print("compare_hw ok: gaca stage", round(R["models"]["full"]["stage_ms_mean"]["gaca"], 3), "->",
              round(R["models"]["nogaca"]["stage_ms_mean"]["gaca"], 3), "ms")



def test_fmf_fixes():
    """Phase 1 FMF fixes: a learnable temperature sharpens retrieval; scale matching makes the
    retrieved prior comparable to the feature; gradients reach tau and memory; default = paper."""
    torch.manual_seed(0)
    x = torch.randn(2, 81, 128) * 20  # SigLIP-like large feature norms
    paper = FreqMemoryFusion(128, 16, 4)
    fixed = FreqMemoryFusion(128, 16, 4, temperature=0.07, learn_temp=True, scale_match=True)
    fixed.memory.data.copy_(paper.memory.data)
    low, _ = paper._split(x)
    rp, wp, _, _ = paper.retrieve(low, return_all=True)
    rf, wf, _, _ = fixed.retrieve(low, return_all=True)
    ent = lambda w: (-(w * w.log()).sum(-1)).mean().item()
    assert ent(wf) < ent(wp), (ent(wf), ent(wp))  # sharper weights
    ratio = lambda r: (r.norm(dim=-1) / low.norm(dim=-1)).mean().item()
    assert ratio(rp) < 0.1 < ratio(rf), (ratio(rp), ratio(rf))  # paper: negligible prior
    y = fixed(x)
    (y.pow(2).mean() + fixed.diversity_loss()).backward()
    assert fixed.log_tau.grad is not None and fixed.memory.grad.abs().sum() > 0
    # default construction is exactly the paper module (no extra params)
    assert not hasattr(FreqMemoryFusion(128, 16, 4), "log_tau")
    print("fmf fixes ok: entropy", round(ent(wp), 3), "->", round(ent(wf), 3),
          "| prior/feature norm", round(ratio(rp), 3), "->", round(ratio(rf), 3))



def test_runs_abc_tools():
    """Graph-only GACA ignores the question; --epochs scales training; make_joint rewrites paths."""
    import subprocess
    import train as train_mod
    from PIL import Image
    from medfg.data import VQADataset
    # 1) graph-only GACA: output must not depend on the question text
    g = GraphAwareCrossAttention(64, 4, 5, use_graph=True, use_xattn=False)
    img = torch.randn(2, 81, 64)
    y1 = g(img, torch.randn(2, 7, 64)); y2 = g(img, torch.randn(2, 7, 64) * 50)
    assert torch.allclose(y1, y2)
    gx = GraphAwareCrossAttention(64, 4, 5, use_graph=True, use_xattn=True)
    assert not torch.allclose(gx(img, torch.randn(2, 7, 64)), gx(img, torch.randn(2, 7, 64) * 50))
    if _tiny_model() is None:
        return
    with tempfile.TemporaryDirectory() as d:
        for sub in ("a", "b"):
            os.makedirs(f"{d}/{sub}/images")
            for i in range(3):
                Image.new("RGB", (64, 64), (i * 80, 40, 90)).save(f"{d}/{sub}/images/{i}.png")
            with open(f"{d}/{sub}/train.jsonl", "w") as f:
                for i in range(4):
                    f.write(json.dumps({"image": f"images/{i % 3}.png", "question": f"{sub} q{i}?",
                                        "answer": "yes"}) + "\n")
            with open(f"{d}/{sub}/test_mc.jsonl", "w") as f:
                for i in range(10):
                    f.write(json.dumps({"image": f"images/{i % 3}.png", "question": "q?",
                                        "options": ["yes", "no"], "answer_idx": 0, "qtype": "closed"}) + "\n")
        # 2) make_joint: 8 rows, images resolvable from the joint folder, subset written
        subprocess.run([sys.executable, "scripts/make_joint.py", "--train", f"{d}/a/train.jsonl",
                        f"{d}/b/train.jsonl", "--out", f"{d}/joint", "--subsample_test",
                        f"{d}/b/test_mc.jsonl:5"], check=True, capture_output=True)
        ds = VQADataset(f"{d}/joint/train.jsonl", 56)
        assert len(ds) == 8 and {r["source"] for r in ds.rows} == {"a", "b"}
        _ = ds[0]["pixel_values"]  # image path resolves
        assert sum(1 for _ in open(f"{d}/b/test_mc_5.jsonl")) == 5
        # 3) --epochs doubles the number of optimisation steps
        _tiny_model().cfg.save(f"{d}/cfg.json")
        steps = {}
        for ep in ("2", "4"):
            train_mod.MedFGVQA = lambda cfg: _tiny_model()
            sys.argv = ["train.py", "--train", f"{d}/joint/train.jsonl", "--out", f"{d}/run_ep{ep}",
                        "--config", f"{d}/cfg.json", "--batch_size", "4", "--workers", "0",
                        "--log_every", "1", "--epochs", ep, "--no_xattn"]
            train_mod.main()
            summ = [json.loads(l) for l in open(f"{d}/run_ep{ep}/metrics.jsonl") if '"summary"' in l][0]
            steps[ep] = summ["steps"]
        assert steps["4"] == 2 * steps["2"], steps
        assert json.load(open(f"{d}/run_ep4/config.json"))["gaca_use_xattn"] is False
    print("runs A-C tools ok:", steps)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
