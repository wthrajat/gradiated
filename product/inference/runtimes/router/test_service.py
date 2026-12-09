"""CPU tests for the router runtime: no GPU, weights or network.

Torch-dependent head loading runs only where torch is installed. Token-ID parity with the
trainer runs when ROUTER_TOKENIZER points at the fixture's tokenizer directory.
"""
import asyncio
import base64
import collections
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("kev_http", ROOT.parent / "kev/adapter.py")
kev_http = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = kev_http
spec.loader.exec_module(kev_http)
spec = importlib.util.spec_from_file_location("router_service", ROOT / "service.py")
service = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = service
spec.loader.exec_module(service)
spec = importlib.util.spec_from_file_location("router_vendor", ROOT / "vendor.py")
vendor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vendor)

from grad_router import RouterPolicy  # noqa: E402  (vendored; service.py put it on sys.path)

WS = "0193a1b2-0000-7000-8000-000000000001"
VERSION = "0193a1b2-0000-7000-8000-0000000000aa"
NAME = f"{WS}/{VERSION}"
BACKBONE = service.BackboneSpec("Qwen/Qwen3.5-2B", "b" * 40, 4, 12)
CONFIG = {
    "format": "router_bundle", "format_version": 3,
    "candidates": ["cheap", "mid", "strong"], "route_order": ["cheap", "mid"], "fallback_model": "strong",
    "policy": "threshold", "lambda": None, "threshold": 0.7, "temperature": 1.5, "pricing": None,
    "max_quality_drop": 0.02, "calibrated": True, "head_file": "router_head.safetensors",
    "adapter": {"kind": "frozen_head"}, "pooling": "last_token", "hidden_size": 4, "max_seq_len": 64, "layer": 12,
    "head": {"kind": "mlp", "hidden": 8, "activation": "gelu_erf", "layer_norm_eps": 1e-5},
    "chat_template_kwargs": {"add_generation_prompt": True, "enable_thinking": True},
    "truncation_side": "left", "template_revision": "qwen3.5@1", "thinking": "auto", "preserve_thinking": False,
    "base_model": "qwen/qwen3.5-2b", "base_model_repo": BACKBONE.repository,
    "base_model_revision": BACKBONE.revision, "serving_revision": BACKBONE.revision,
}
CONFIG["render_sha256"] = service.render_sha256(CONFIG)
# grad's own fingerprint for these candidates and fallback (RouterTask.fingerprint, recorded by
# make_parity_fixture.py in fixtures/head_parity.json), not one this runtime computed.
GRAD_HEAD_FIXTURE = json.loads((ROOT / "fixtures/head_parity.json").read_text())
assert (GRAD_HEAD_FIXTURE["candidates"], GRAD_HEAD_FIXTURE["fallback_model"]) == (CONFIG["candidates"], CONFIG["fallback_model"])
CONFIG["fingerprint"] = GRAD_HEAD_FIXTURE["fingerprint"]
MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "I was charged twice."}]


class CharTokenizer:
    """One token per character, with offsets, like a fast tokenizer's batch call."""

    def __call__(self, texts, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens is False and return_offsets_mapping is True
        return {"input_ids": [[ord(c) for c in t] for t in texts],
                "offset_mapping": [[(i, i + 1) for i in range(len(t))] for t in texts]}


class FakeHead:
    """A head that ignores the features and answers fixed logits, as service.Head.apply does."""

    def __init__(self, config, logits):
        self.config, self.policy, self.logits, self.nbytes = config, RouterPolicy.from_config(config), list(logits), 0
        self.calls = []

    @property
    def candidates(self):
        return self.policy.candidates

    def apply(self, features, rows):
        self.calls.append(list(rows))
        return [list(self.logits) for _ in rows]


def fake_head(config=CONFIG, logits=(2.0, 3.0, 0.0)):
    return FakeHead(config, logits), None


def engine(logits=(2.0, 3.0, 0.0), config=CONFIG):
    head, features = fake_head(config, logits)
    seen = []

    def forward(sequences, width):
        seen.extend(sequences)
        assert width % service.PAD_MULTIPLE == 0 and width >= max(map(len, sequences))
        return [features] * len(sequences)  # a head ignores them

    store = head_store(lambda ws, v: (ws, v), loader=lambda found, backbone: head)
    return service.Engine(CharTokenizer(), forward, store), seen


def head_store(fetch, loader=None, capacity_bytes=None, **options):
    """The runtime's head store (the shared lora/head_bundles.HeadStore); ``loader(found, backbone)``."""
    if loader is None:
        return service.router_heads(fetch, BACKBONE, **options)
    # These tests exercise per-version gates with many threads at once; the shared store's bound on
    # concurrent cold loads (MAX_LOADS) has its own tests in lora/head_bundles' users.
    options.setdefault("max_loads", 64)
    return service.HeadStore(fetch, lambda found: loader(found, BACKBONE),
                             capacity_bytes or service.HEAD_CACHE_BYTES, noun="router version", **options)


def nothing(sequences, width):
    return [None] * len(sequences)


def request(**overrides):
    body = {"model": NAME, "state": MESSAGES,
            "questions": {"model": {"type": "choice", "criteria": {"cheap": None, "mid": None, "strong": None}}}}
    body.update(overrides)
    return body


class VendorTests(unittest.TestCase):
    def test_vendored_sources_match_the_pinned_grad_commit(self):
        manifest = vendor.verify()
        self.assertRegex(manifest["commit"], r"^[0-9a-f]{40}$")

    def test_the_vendored_policy_passes_grads_shared_fixtures(self):
        cases = json.loads((ROOT / "vendor/router_policy.json").read_text())["cases"]
        self.assertGreaterEqual(len(cases), 10)
        for case in cases:
            with self.subTest(case["name"]):
                got = RouterPolicy.from_config(case["config"]).decide(case["logits"], allowed=case.get("allowed"))
                self.assertEqual(got["choice"], case["expected"]["choice"])
                for model, p in case["expected"]["probabilities"].items():
                    self.assertAlmostEqual(got["probabilities"][model], p, delta=1e-12)


class RenderParityTests(unittest.TestCase):
    """fixtures/render_parity.json comes from the router recipe's own RouterTask._encode."""

    fixture = json.loads((ROOT / "fixtures/render_parity.json").read_text())

    def test_the_runtime_renders_the_text_the_recipe_trained_on(self):
        for case in self.fixture["cases"]:
            with self.subTest(case["messages"][-1]["content"][:30] if isinstance(case["messages"][-1]["content"], str) else "parts"):
                self.assertEqual(service.render(case["config"], case["messages"]).text, case["text"])

    def test_the_developer_role_renders_as_system_like_imported_traces(self):
        case = next(c for c in self.fixture["cases"] if c["messages"][0]["role"] == "system")
        developer = [dict(case["messages"][0], role="developer"), *case["messages"][1:]]
        self.assertEqual(service.render(case["config"], developer).text, case["text"])
        self.assertEqual(service.validate(request(state=developer))[4], developer)

    def test_trailing_assistant_turns_are_dropped_like_training(self):
        case = self.fixture["cases"][0]
        with_answer = case["messages"] + [{"role": "assistant", "content": "earlier answer"}]
        self.assertEqual(service.render(case["config"], with_answer).text, case["text"])

    @unittest.skipUnless(os.environ.get("ROUTER_TOKENIZER"), "set ROUTER_TOKENIZER to the fixture's tokenizer")
    def test_the_runtime_produces_the_token_ids_the_recipe_trained_on(self):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(os.environ["ROUTER_TOKENIZER"])
        for case in self.fixture["cases"]:
            self.assertEqual(service.prompt_ids(tokenizer, case["config"], case["messages"]), case["ids"])

    def test_the_fingerprint_is_grads(self):
        self.assertEqual(service.router_fingerprint(GRAD_HEAD_FIXTURE["candidates"], GRAD_HEAD_FIXTURE["fallback_model"]),
                         GRAD_HEAD_FIXTURE["fingerprint"])

    def test_the_render_hash_covers_grads_render_probe(self):
        probe = service.render_probe()
        self.assertEqual(len(probe), 3)
        self.assertTrue(all(m["role"] in ("system", "user", "assistant") for c in probe for m in c))
        # grad's RouterTask.render_sha256() for a default qwen/qwen3.5-2b router run, pinned on both sides
        # (grad test_render_sha256_is_pinned_for_the_router_backbone).
        self.assertEqual(service.render_sha256({"template_revision": "qwen3.5@1", "thinking": "auto",
                                                "preserve_thinking": False}),
                         "20ba118536acd1c13d8c8af07527f6a19e605583943cf48ec7ccf87b4318e184")
        self.assertNotEqual(service.render_sha256(CONFIG), service.render_sha256(dict(CONFIG, preserve_thinking=True)))
        self.assertIsNone(service.render_sha256(dict(CONFIG, template_revision="unknown@1")))

    def test_left_truncation_keeps_the_last_max_seq_len_tokens(self):
        cfg = dict(CONFIG, max_seq_len=8)
        full = service.prompt_ids(CharTokenizer(), dict(CONFIG, max_seq_len=10_000), MESSAGES)
        self.assertEqual(service.prompt_ids(CharTokenizer(), cfg, MESSAGES), full[-8:])

    def test_non_text_parts_and_assistant_only_states_are_rejected(self):
        image = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x.invalid/a.png"}}]}]
        with self.assertRaisesRegex(service.InvalidRequest, "text messages only"):
            service.render(CONFIG, image)
        with self.assertRaisesRegex(service.InvalidRequest, "non-assistant"):
            service.render(CONFIG, [{"role": "assistant", "content": "hi"}])


class ValidationTests(unittest.TestCase):
    def test_accepts_a_router_request(self):
        self.assertEqual(service.validate(request()), (WS, VERSION, "model", ["cheap", "mid", "strong"], MESSAGES))
        self.assertEqual(service.validate(request(priority=-10))[0], WS)

    def test_rejects_malformed_requests(self):
        bad = [
            request(extra=1),
            request(model="gradiated/router-1"),
            request(model=f"{WS}/{VERSION}/x"),
            request(state="a string"),
            request(state=[]),
            request(state=[{"content": "no role"}]),
            request(priority=1),
            request(questions={}),
            request(questions={"a": {"type": "choice", "criteria": {"x": None}}, "b": {"type": "choice", "criteria": {"x": None}}}),
            request(questions={"model": {"type": "noul"}}),
            request(questions={"model": {"type": "choice", "criteria": ["cheap"]}}),
            request(questions={"model": {"type": "choice", "criteria": {}}}),
            request(questions={"model": {"type": "choice", "criteria": {"cheap": None}, "extra": 1}}),
            request(questions={"x" * 201: {"type": "choice", "criteria": {"cheap": None}}}),
            request(state=[{"role": "user", "content": float("nan")}]),
            request(state=[{"role": "user", "content": "x", "deep": json.loads("[" * 40 + "]" * 40)}]),
        ]
        for body in bad:
            with self.subTest(body=str(body)[:80]), self.assertRaises(service.InvalidRequest):
                service.validate(body)


class EngineTests(unittest.TestCase):
    def test_answers_with_the_bundles_policy(self):
        eng, seen = engine()
        out = eng.answer(request())
        want = RouterPolicy.from_config(CONFIG).decide([2.0, 3.0, 0.0])
        self.assertEqual(out["model"], NAME)
        self.assertEqual(out["answers"], {"model": {"type": "choice", **want}})
        self.assertEqual(out["answers"]["model"]["choice"], "cheap")
        self.assertEqual(out["usage"], {"input_tokens": len(seen[0]), "cached_input_tokens": 0, "output_tokens": 0})
        self.assertLessEqual(len(seen[0]), CONFIG["max_seq_len"])

    def test_probabilities_are_independent_not_a_distribution(self):
        eng, _ = engine(logits=(9.0, 9.0, 9.0))
        probabilities = eng.answer(request())["answers"]["model"]["probabilities"]
        self.assertGreater(sum(probabilities.values()), 2.5)

    def test_a_subset_restricts_the_choice_and_the_answer(self):
        eng, _ = engine(logits=(0.5, 1.0, 2.0))
        body = request(questions={"pick": {"type": "choice", "instructions": "ignored", "criteria": {"cheap": None, "mid": "desc"}}})
        answer = eng.answer(body)["answers"]["pick"]
        self.assertEqual(answer, {"type": "choice", **RouterPolicy.from_config(CONFIG).decide([0.5, 1.0, 2.0], allowed=["cheap", "mid"])})
        self.assertEqual(list(answer["probabilities"]), ["cheap", "mid"])
        self.assertEqual(answer["choice"], "mid")

    def test_the_base_name_answers_the_workers_verification_canary(self):
        head, _ = fake_head()
        store = head_store(lambda ws, v: None, loader=lambda found, backbone: head)
        seen = []

        def forward(sequences, width):
            seen.extend(sequences)
            return [[0.5, -1.0]] * len(sequences)

        eng = service.Engine(CharTokenizer(), forward, store)
        # The worker's request (product/services/worker/src/model-verification.ts).
        body = {"model": "gradiated/router-1",
                "state": {"message": "I was charged twice. This is a billing problem.", "verification": "x"},
                "questions": {"category": {"type": "choice", "instructions": "Choose the support department",
                                           "criteria": {"billing": "Payments and charges",
                                                        "technical": "Software errors"}}}}
        out = eng.answer(body)
        self.assertEqual(out["model"], "gradiated/router-1")
        self.assertEqual(out["answers"]["category"], {"type": "choice", "choice": "billing", "confidence": 1.0,
                                                      "probabilities": {"billing": 1.0, "technical": 0.0}})
        self.assertGreater(out["usage"]["input_tokens"], 0)
        self.assertEqual(len(seen), 1, "the canary runs the shared backbone")
        broken = service.Engine(CharTokenizer(), lambda sequences, width: [[float("nan")]] * len(sequences), store)
        with self.assertRaisesRegex(RuntimeError, "invalid backbone output"):
            broken.answer(body)

    def test_unknown_candidates_name_the_trained_ones(self):
        eng, _ = engine()
        body = request(questions={"model": {"type": "choice", "criteria": {"cheap": None, "gpt-x": None}}})
        with self.assertRaisesRegex(service.InvalidRequest, "unknown candidate gpt-x: this router chooses among cheap, mid, strong"):
            eng.answer(body)

    def test_a_gpu_error_fails_health(self):
        head, _ = fake_head()
        store = head_store(lambda ws, v: None, loader=lambda found, backbone: head)

        def broken(sequences, width):
            raise RuntimeError("CUDA error")

        exits = []
        eng = service.Engine(CharTokenizer(), broken, store, on_fatal=lambda: exits.append(1))
        with self.assertRaises(RuntimeError):
            eng.answer(request())
        self.assertFalse(eng.healthy)
        self.assertEqual(exits, [1], "the process exits so the supervisor restarts it")

    def test_the_default_on_a_failed_forward_is_to_exit_for_a_restart(self):
        timers = []

        class Timer:
            def __init__(self, delay, function, args=()):
                timers.append((delay, function, args))
                self.daemon = False

            def start(self):
                pass

        original = service.threading.Timer
        service.threading.Timer = Timer
        try:
            self.assertIs(service.Batcher(lambda s, w: []).on_fatal, service.exit_soon)
            service.exit_soon()
        finally:
            service.threading.Timer = original
        self.assertEqual(timers, [(1.0, service.os._exit, (1,))])

    def test_a_failed_head_is_dropped_from_the_store(self):
        class Broken(FakeHead):
            def apply(self, features, rows):
                raise RuntimeError("bad head")

        head = Broken(CONFIG, (0.0, 0.0, 0.0))
        store = head_store(lambda ws, v: None, loader=lambda found, backbone: head)
        eng = service.Engine(CharTokenizer(), lambda sequences, width: [[0.0]] * len(sequences), store)
        with self.assertRaisesRegex(service.HeadUnavailable, "router head failed"):
            eng.answer(request())
        self.assertEqual(store.heads, {})
        with self.assertRaisesRegex(service.HeadUnavailable, "could not be loaded"):
            store.get(WS, VERSION)  # remembered as failed for failure_ttl
        self.assertTrue(eng.healthy)

    def test_a_failing_head_fails_qualification_as_invalid_only_for_bad_output(self):
        for error, want in [(service.HeadOutputInvalid("router head produced non-finite logits"),
                             (422, {"error": "invalid_adapter"})),
                            (RuntimeError("CUDA out of memory"), (503, {"error": "adapter_unavailable"}))]:
            class Broken(FakeHead):
                def apply(self, features, rows):
                    raise error

            head = Broken(CONFIG, (0.0, 0.0, 0.0))
            eng = service.Engine(CharTokenizer(), lambda sequences, width: [[0.0]] * len(sequences),
                                 head_store(lambda ws, v: None, loader=lambda found, backbone: head))
            with self.subTest(error=type(error).__name__):
                status, body = HttpTests.call(self, service.App(eng), {"name": VERSION, "workspace_id": WS},
                                              path="/internal/adapters/probe")
                self.assertEqual((status, body), want)

    def test_a_malformed_canary_question_is_a_422(self):
        for questions in [{"q": "choice"}, {"q": ["choice"]}, {"q": None}]:
            with self.subTest(questions=questions), self.assertRaises(service.InvalidRequest):
                service.validate_canary({"model": "gradiated/router-1", "state": {}, "questions": questions})


class HeadStoreTests(unittest.TestCase):
    def test_caches_evicts_and_loads_each_version_once(self):
        calls = []
        store = head_store(lambda ws, v: calls.append(v) or v, capacity_bytes=2,
                                  loader=lambda found, backbone: (time.sleep(0.05), found)[1], size=lambda head: 1)
        threads = [threading.Thread(target=store.get, args=(WS, "v1")) for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(calls, ["v1"])
        store.get(WS, "v2")
        store.get(WS, "v3")
        self.assertEqual([k[1] for k in store.heads], ["v2", "v3"])
        self.assertEqual(store.get(WS, "v1"), "v1")
        self.assertEqual(calls, ["v1", "v2", "v3", "v1"])

    def test_a_failed_load_answers_503_at_once_until_it_expires(self):
        attempts, active, overlap, now = [], [0], [], [0.0]

        def fetch(ws, v):
            active[0] += 1
            overlap.append(active[0])
            time.sleep(0.05)
            active[0] -= 1
            attempts.append(v)
            if len(attempts) == 1:
                raise OSError("grant refused")
            return v

        store = head_store(fetch, loader=lambda found, backbone: found, clock=lambda: now[0])
        outcomes = []

        def get():
            started = time.monotonic()
            try:
                store.get(WS, "v1")
                outcomes.append(("ok", time.monotonic() - started))
            except service.HeadUnavailable:
                outcomes.append(("503", time.monotonic() - started))

        threads = [threading.Thread(target=get) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        # One fetch; the seven waiters get the remembered failure instead of fetching in turn.
        self.assertEqual((attempts, max(overlap)), (["v1"], 1))
        self.assertEqual([o for o, _ in outcomes], ["503"] * 8)
        self.assertLess(max(t for _, t in outcomes), 0.5)
        with self.assertRaises(service.HeadUnavailable):
            store.get(WS, "v1")
        self.assertEqual(attempts, ["v1"])
        now[0] += sys.modules["head_bundles"].FAILED_LOAD_TTL_SECONDS + 1
        self.assertEqual(store.get(WS, "v1"), "v1")
        self.assertEqual((store.loads, store.failures), (1, 1))

    def test_a_version_never_loads_twice_at_once_even_after_eviction(self):
        lock, active, peak = threading.Lock(), {}, {}

        def fetch(ws, v):
            with lock:
                active[v] = active.get(v, 0) + 1
                peak[v] = max(peak.get(v, 0), active[v])
            time.sleep(0.02)
            with lock:
                active[v] -= 1
            return v

        # Room for one head: each version's load evicts the other's, so waiters often find it gone.
        store = head_store(fetch, loader=lambda found, backbone: found,
                                  capacity_bytes=1, size=lambda head: 1)
        threads = [threading.Thread(target=store.get, args=(WS, f"v{i % 2}")) for i in range(16)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(max(peak.values()), 1, peak)
        self.assertEqual(store.bytes, len(store.heads))
        self.assertLessEqual(store.bytes, 1)

    def test_gates_are_shared_while_used_and_removed_after(self):
        lock, active, peak = threading.Lock(), {}, {}

        def fetch(ws, v):
            with lock:
                active[v] = active.get(v, 0) + 1
                peak[v] = max(peak.get(v, 0), active[v])
            time.sleep(0.01)
            with lock:
                active[v] -= 1
            return v

        store = head_store(fetch, loader=lambda found, backbone: found,
                                  capacity_bytes=1, size=lambda head: 1)
        threads = [threading.Thread(target=store.get, args=(WS, f"v{i % 3}")) for i in range(30)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(max(peak.values()), 1, peak)
        self.assertEqual(store.loading, {}, "every gate is removed once nobody holds or waits on it")

    def test_waiting_for_another_load_is_bounded(self):
        release = threading.Event()

        def fetch(ws, v):
            release.wait(5)
            return v

        store = head_store(fetch, loader=lambda found, backbone: found, gate_wait=0.1)
        first = threading.Thread(target=store.get, args=(WS, "v1"))
        first.start()
        time.sleep(0.05)
        started = time.monotonic()
        with self.assertRaisesRegex(service.HeadUnavailable, "still loading"):
            store.get(WS, "v1")
        self.assertLess(time.monotonic() - started, 0.5)
        release.set()
        first.join()
        self.assertEqual(store.get(WS, "v1"), "v1")


class DiskCacheTests(unittest.TestCase):
    def dirs(self, root, names):
        for i, name in enumerate(names):
            (root / name).mkdir()
            (root / name / ".verified.json").write_text("{}")
            os.utime(root / name, (1000 + i, 1000 + i))

    def test_keeps_the_most_recently_used_bundles(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.dirs(root, ["a", "b", "c", "d"])
            (root / "e.partial").mkdir()
            os.utime(root / "a", (2000, 2000))  # "a" was used again most recently.
            service.BundleCache(root, keep=2).prune()
            # A .partial this process is not staging is a crash's, and goes too (#179's cache).
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["a", "d"])

    def test_a_bundle_being_parsed_is_never_pruned(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.dirs(root, ["old", "new"])
            cache = service.BundleCache(root, keep=1)
            self.assertTrue(cache.use_existing(root / "old"))  # A load is parsing "old" ...
            os.utime(root / "old", (1000, 1000))  # ... and it is the least recently used.
            cache.prune()
            # The bundle in use stays; it counts toward keep, so the other one goes.
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["old"])
            cache.release(root / "old")
            (root / "newer").mkdir()
            (root / "newer" / ".verified.json").write_text("{}")
            os.utime(root / "newer", (3000, 3000))
            cache.prune()
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["newer"])
            self.assertFalse(cache.use_existing(root / "old"))

    def test_the_store_releases_a_bundle_once_it_is_parsed(self):
        released = []

        def fetch(ws, v):
            return (v, {})

        fetch.release = released.append
        store = head_store(fetch, loader=lambda found, backbone: found[0])
        self.assertEqual(store.get(WS, "v1"), "v1")
        self.assertEqual(released, [("v1", {})])

        def broken(found, backbone):
            raise ValueError("bad bundle")

        store = head_store(fetch, loader=broken)
        with self.assertRaises(service.HeadUnavailable):
            store.get(WS, "v2")
        self.assertEqual(released[-1], ("v2", {}))


class BundleCheckTests(unittest.TestCase):
    def test_accepts_the_configured_backbone(self):
        service.check_config(CONFIG, BACKBONE)

    def test_rejects_bundles_this_runtime_cannot_serve(self):
        cases = {
            "frozen_head": {"adapter": {"kind": "lora", "rank": 8, "alpha": 8, "target_modules": ["q_proj"]}},
            "not Qwen": {"base_model_repo": "Qwen/Qwen3-0.6B"},
            "full depth": {"layer": None},
            "layer 16": {"layer": 16},
            "trained on": {"base_model_revision": "c" * 40},
            "hidden_size": {"hidden_size": 8},
            "max_seq_len": {"max_seq_len": 40_000},
            "renderer": {"template_revision": "unknown@1"},
            "candidates": {"candidates": ["only"]},
            "64 distinct": {"candidates": [f"m{i}" for i in range(65)]},
            "head must be": {"head": None},
            "temperatures must be": {"temperatures": {"cheap": 0.0}},
            "temperatures negative": {"temperature": -1.0},
            "temperatures nan": {"temperatures": {"cheap": float("nan")}},
            "temperatures foreign": {"temperatures": {"gpt-x": 1.0}},
            "threshold": {"threshold": "high"},
            "linear head": {"head": {"kind": "linear"}},
            "tanh": {"head": dict(CONFIG["head"], activation="gelu_tanh")},
            "eps": {"head": dict(CONFIG["head"], layer_norm_eps=1e-6)},
            "format version 3": {"format_version": 2},
            "serving_revision": {"serving_revision": "c" * 40},
            "render_sha256": {"render_sha256": "0" * 64},
            "fingerprint": {"fingerprint": "0" * 64},
            "fingerprint fallback": {"fallback_model": "cheap"},
            "render_sha256 thinking": {"preserve_thinking": True},
            "too wide": {"head": dict(CONFIG["head"], hidden=4096)},
            "extra field": {"head": dict(CONFIG["head"], dropout=0.15)},
            "chat_template_kwargs": {"chat_template_kwargs": {"add_generation_prompt": False, "enable_thinking": True}},
        }
        for message, overrides in cases.items():
            with self.subTest(message), self.assertRaises(ValueError):
                service.check_config(dict(CONFIG, **overrides), BACKBONE)

    def test_the_head_is_the_recipes_mlp(self):
        service.check_config(dict(CONFIG, head=dict(CONFIG["head"], hidden=256)), BACKBONE)
        self.assertEqual(service.head_bytes(2048, 256, 8), 4 * (2 * 2048 + 256 * 2048 + 256 + 8 * 256 + 8))
        self.assertLess(service.head_bytes(2048, 256, 64), 2.2e6)

    def test_the_bundle_must_match_the_published_version(self):
        published = {"candidates": CONFIG["candidates"], "fallback_model": CONFIG["fallback_model"]}
        service.check_published(CONFIG, published)
        service.check_published(CONFIG, None)
        for adapter in [dict(published, candidates=["cheap", "strong"]), dict(published, fallback_model="cheap")]:
            with self.assertRaisesRegex(ValueError, "published version"):
                service.check_published(CONFIG, adapter)

    def test_a_malformed_bundle_is_invalid_not_unavailable(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for text in ["[1, 2]", '{"format": "router_bundle", "adapter": "frozen_head"}', "{not json"]:
                (directory / "router_config.json").write_text(text)
                with self.subTest(text), self.assertRaises(ValueError):
                    service.load_head(directory, BACKBONE)
            store = head_store(lambda ws, v: directory)
            with self.assertRaises(service.HeadUnavailable) as caught:
                store.get(WS, VERSION)
            self.assertTrue(caught.exception.invalid)
            app = service.App(service.Engine(CharTokenizer(), nothing, head_store(lambda ws, v: directory)))
            status, body = HttpTests.call(self, app, {"name": VERSION, "workspace_id": WS}, path="/internal/adapters/probe")
            self.assertEqual((status, body), (422, {"error": "invalid_adapter"}))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"), "needs torch")
    def test_corrupt_head_tensors_are_invalid(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "router_config.json").write_text(json.dumps(CONFIG))
            (directory / "router_head.safetensors").write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00not-json")
            with self.assertRaisesRegex(ValueError, "malformed router bundle"):
                service.load_head(directory, BACKBONE)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"), "needs torch")
    def test_a_head_that_overflows_raises_inside_its_own_apply(self):
        import tempfile

        import torch
        from safetensors.torch import save_file

        torch.manual_seed(0)
        tensors = mlp_tensors(4, 8, 3)
        tensors["fc2.weight"] = torch.full((3, 8), 3e38)  # finite in F32, overflows to inf in use
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "router_config.json").write_text(json.dumps(CONFIG))
            save_file(tensors, str(directory / "router_head.safetensors"))
            head = service.load_head(directory, BACKBONE)
        with self.assertRaisesRegex(ValueError, "non-finite logits"):
            head.apply(torch.randn(2, 4), [0, 1])

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"), "needs torch")
    def test_loads_an_mlp_head_and_refuses_a_bad_one(self):
        import tempfile

        import torch
        from safetensors.torch import save_file

        torch.manual_seed(0)
        tensors = mlp_tensors(4, 8, 3)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "router_config.json").write_text(json.dumps(CONFIG))
            save_file(tensors, str(directory / "router_head.safetensors"))
            head = service.load_head(directory, BACKBONE)
            x = torch.randn(5, 4)
            want = reference_mlp(tensors, x[[1, 3]])
            got = torch.tensor(head.apply(x, [1, 3]), dtype=torch.float64)
            self.assertTrue(torch.allclose(got, want, atol=1e-6), (got, want))
            self.assertEqual(head.nbytes, service.head_bytes(4, 8, 3))
            for broken in [dict(tensors, **{"fc2.bias": torch.full((3,), float("nan"))}),
                           {k: v for k, v in tensors.items() if k != "norm.bias"},
                           dict(tensors, weight=torch.zeros(3, 4)),
                           dict(tensors, **{"fc1.weight": tensors["fc1.weight"].double()})]:
                save_file(broken, str(directory / "router_head.safetensors"))
                with self.assertRaises(ValueError):
                    service.load_head(directory, BACKBONE)


def job_lengths(batch):
    return [(job.tenant, len(job.ids)) for job in batch]


class BatcherTests(unittest.TestCase):
    def batcher(self, forward=None, **options):
        return service.Batcher(forward or (lambda sequences, width: [sum(s) for s in sequences]), **options)

    def test_a_tenant_with_a_deep_queue_does_not_starve_a_newcomer(self):
        b = self.batcher(max_batch=4)
        for _ in range(20):
            b.submit("a", [1] * 100)
        for _ in range(2):
            b.submit("b", [1] * 100)
        self.assertEqual(job_lengths(b.take()), [("a", 100), ("b", 100), ("a", 100), ("b", 100)])
        self.assertEqual(job_lengths(b.take()), [("a", 100)] * 4)

    def test_fair_by_tokens_not_requests(self):
        b = self.batcher(max_batch=11, max_batch_tokens=65536)
        for _ in range(5):
            b.submit("long", [1] * 1000)
        for _ in range(20):
            b.submit("short", [1] * 100)
        tenants = collections.Counter(t for t, _ in job_lengths(b.take()))
        self.assertEqual(tenants, {"long": 1, "short": 10})

    def test_an_idle_tenant_banks_no_credit(self):
        b = self.batcher(max_batch=1)
        b.submit("a", [1] * 10)
        b.take()
        b.submit("b", [1] * 10)
        b.submit("b", [1] * 10)
        b.submit("a", [1] * 10)  # "a" rejoins at "b"'s count, not at zero; "b" has waited longer.
        self.assertEqual([job_lengths(b.take())[0][0] for _ in range(3)], ["b", "a", "b"])

    def test_queues_are_bounded_overall_and_per_tenant(self):
        b = self.batcher(max_queued=3, max_queued_per_tenant=2)
        b.submit("a", [1])
        b.submit("a", [1])
        with self.assertRaisesRegex(service.Busy, "queued for this workspace") as caught:
            b.submit("a", [1])
        self.assertEqual(caught.exception.status, 429)
        b.submit("b", [1])
        with self.assertRaisesRegex(service.Busy, "runtime busy"):
            b.submit("c", [1])
        self.assertEqual((b.stats["rejected_tenant"], b.stats["rejected_full"]), (1, 1))

    def test_admission_counts_requests_still_rendering(self):
        b = self.batcher(max_queued=10, max_queued_per_tenant=2)
        b.admit("a")
        b.admit("a")
        with self.assertRaisesRegex(service.Busy, "queued for this workspace"):
            b.admit("a")
        b.withdraw("a")  # its render failed
        b.submit("a", [1], admitted=True)
        b.admit("a")
        self.assertEqual(b.pending["a"], 2)
        b.take()
        self.assertEqual(b.pending["a"], 1, "a request taken into a batch frees its place")

    def test_a_batch_respects_the_padded_token_budget(self):
        b = self.batcher(max_batch=64, max_batch_tokens=512)
        for length in (100, 120, 300, 10):
            b.submit("a", [1] * length)
        # 100 and 120 pad to 128 each; 300 would pad all three to 320 (960 > 512).
        self.assertEqual(job_lengths(b.take()), [("a", 100), ("a", 120)])
        self.assertEqual(job_lengths(b.take()), [("a", 300)])
        self.assertEqual(job_lengths(b.take()), [("a", 10)])

    def test_waiting_too_long_is_503_and_a_cancelled_request_is_skipped(self):
        now = [0.0]
        b = self.batcher(queue_timeout=1.0, clock=lambda: now[0])
        old = b.submit("a", [1])
        gone = b.submit("b", [2])
        gone.cancel()
        now[0] = 0.5
        fresh = b.submit("c", [3])
        now[0] = 1.2
        self.assertEqual(job_lengths(b.take()), [("c", 1)])
        with self.assertRaisesRegex(service.Busy, "too long") as caught:
            old.result(0)
        self.assertEqual(caught.exception.status, 503)
        self.assertEqual((b.queued, b.stats["timeouts"], fresh.done()), (0, 1, False))

    def test_cut_into_passes_of_similar_length(self):
        jobs = [service.Job("t", [1] * n, None, 0) for n in (600, 10, 20, 500, 60)]
        self.assertEqual([[len(j.ids) for j in g] for g in service.split_by_length(jobs)], [[10, 20, 60], [500, 600]])

    def test_passes_use_power_of_two_batch_sizes(self):
        jobs = list(range(13))
        self.assertEqual([len(c) for c in service.power_of_two_chunks(jobs)], [8, 4, 1])
        self.assertEqual([x for c in service.power_of_two_chunks(jobs) for x in c], jobs)
        sizes = []

        def forward(sequences, width):
            sizes.append((len(sequences), width))
            return [sum(s) for s in sequences]

        b = self.batcher(forward)
        short = [b.submit("a", [i] * 10) for i in range(7)]
        b.run_batch(b.take())  # 7 short prompts: one pass filled up to 8 rows
        long = [b.submit("a", [i] * 1000) for i in range(7)]
        b.run_batch(b.take())  # 7 x 1,024 padded: 4 + 2 + 1 rows, no filler
        self.assertEqual(sizes, [(8, 64), (4, 1024), (2, 1024), (1, 1024)])
        self.assertEqual([f.result(0) for f in short + long], [i * 10 for i in range(7)] + [i * 1000 for i in range(7)])

    def test_each_request_gets_its_own_row_from_concurrent_batches(self):
        sizes = []

        def forward(sequences, width):
            sizes.append(len(sequences))
            time.sleep(0.02)
            return [sum(s) for s in sequences]

        b = self.batcher(forward).start()
        futures = {}
        lock = threading.Lock()

        def submit(i):
            future = b.submit(f"t{i % 5}", [i] * (1 + i % 7))
            with lock:
                futures[i] = future

        threads = [threading.Thread(target=submit, args=(i,)) for i in range(48)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual({i: f.result(5) for i, f in futures.items()}, {i: i * (1 + i % 7) for i in range(48)})
        self.assertGreater(max(sizes), 1, "concurrent requests share forward passes")
        self.assertEqual(b.stats["requests"], 48)

    def test_an_async_backbone_fault_fails_the_batch_not_a_head(self):
        """A CUDA fault in the forward pass surfaces at the next sync. The batcher syncs right after
        the forward, so it is the backbone's failure (restart), never a router head's (invalidate)."""
        def forward(sequences, width):
            return [0.0] * len(sequences)

        def sync():
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

        forward.sync = sync
        head = FakeHead(CONFIG, (1.0, 0.0, 0.0))
        exits, dropped = [], []
        b = self.batcher(forward, on_fatal=lambda: exits.append(1), on_head_failed=lambda key, invalid: dropped.append((key, invalid)))
        job = b.submit("t", [1] * 10, head=head, key=("t", "v1"))
        self.assertFalse(b.run_batch(b.take()))
        with self.assertRaisesRegex(RuntimeError, "requires restart"):
            job.result(0)
        self.assertEqual((exits, dropped, head.calls), ([1], [], []))
        self.assertFalse(b.healthy)

    def test_a_fault_checking_the_features_is_a_backbone_fault(self):
        """The finiteness check runs on the GPU as well; if it raises, the batch fails and the
        runtime restarts instead of the batcher thread dying with its requests unanswered."""
        class Features(list):
            def isfinite(self):
                raise RuntimeError("CUDA error: out of memory")

        def forward(sequences, width):
            return Features([0.0] * len(sequences))

        head = FakeHead(CONFIG, (1.0, 0.0, 0.0))
        exits, dropped = [], []
        b = self.batcher(forward, on_fatal=lambda: exits.append(1), on_head_failed=lambda key, invalid: dropped.append((key, invalid)))
        job = b.submit("t", [1] * 10, head=head, key=("t", "v1"))
        self.assertFalse(b.run_batch(b.take()))
        with self.assertRaisesRegex(RuntimeError, "requires restart"):
            job.result(0)
        self.assertEqual((exits, dropped, head.calls), ([1], [], []))
        self.assertFalse(b.healthy)

    def test_each_router_versions_head_runs_once_per_pass_over_its_rows(self):
        one, two = FakeHead(CONFIG, (1.0, 0.0, 0.0)), FakeHead(CONFIG, (0.0, 2.0, 0.0))

        class Broken(FakeHead):
            def apply(self, features, rows):
                raise RuntimeError("bad head")

        broken = Broken(CONFIG, (0.0, 0.0, 0.0))
        dropped = []
        b = self.batcher(lambda sequences, width: [0.0] * len(sequences), on_head_failed=lambda key, invalid: dropped.append((key, invalid)))
        jobs = [b.submit("t", [1] * 10, head=h, key=("t", f"v{i}")) for i, h in enumerate((one, two, one, broken, one))]
        self.assertTrue(b.run_batch(b.take()))
        self.assertEqual((one.calls, two.calls), ([[0, 2, 4]], [[1]]))
        self.assertEqual([jobs[i].result(0) for i in (0, 1, 2, 4)],
                         [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        with self.assertRaisesRegex(service.HeadUnavailable, "router head failed"):
            jobs[3].result(0)
        self.assertEqual(dropped, [(("t", "v3"), False)], "a RuntimeError may be transient: not invalid")
        self.assertFalse(jobs[3].exception(0).invalid)
        self.assertTrue(b.healthy)

    def test_non_finite_logits_mark_the_version_invalid(self):
        class Overflowing(FakeHead):
            def apply(self, features, rows):
                raise service.HeadOutputInvalid("router head produced non-finite logits")

        dropped = []
        b = self.batcher(lambda sequences, width: [0.0] * len(sequences),
                         on_head_failed=lambda key, invalid: dropped.append((key, invalid)))
        job = b.submit("t", [1] * 10, head=Overflowing(CONFIG, (0.0, 0.0, 0.0)), key=("t", "v1"))
        self.assertTrue(b.run_batch(b.take()))
        self.assertTrue(job.exception(0).invalid)
        self.assertEqual(dropped, [(("t", "v1"), True)])

    def test_non_finite_features_fail_only_their_prompt_and_spare_the_heads(self):
        """A NaN from the backbone for one prompt is not any head's fault: that request fails
        (500), no version is invalidated, and the rest of the pass is answered."""
        def forward(sequences, width):
            return [[float("nan")] if s[0] == 9 else [0.0] for s in sequences]

        head = FakeHead(CONFIG, (1.0, 0.0, 0.0))
        dropped, exits = [], []
        b = self.batcher(forward, on_fatal=lambda: exits.append(1),
                         on_head_failed=lambda key, invalid: dropped.append((key, invalid)))
        bad = b.submit("t", [9] * 10, head=head, key=("t", "v1"))
        good = b.submit("u", [1] * 10, head=head, key=("u", "v1"))
        self.assertTrue(b.run_batch(b.take()))
        with self.assertRaisesRegex(RuntimeError, "non-finite features"):
            bad.result(0)
        self.assertEqual(good.result(0), [1.0, 0.0, 0.0])
        self.assertEqual(([len(rows) for rows in head.calls], dropped, exits), ([1], [], []), "the head saw only the good row")
        self.assertTrue(b.healthy)

    def test_a_forward_error_fails_the_batch_and_the_queue(self):
        exits = []
        b = self.batcher(lambda sequences, width: (_ for _ in ()).throw(RuntimeError("CUDA error")), max_batch=1,
                         on_fatal=lambda: exits.append(1))
        first, second = b.submit("a", [1]), b.submit("b", [2])
        self.assertFalse(b.run_batch(b.take()))
        self.assertEqual(exits, [1])
        for future in (first, second):
            with self.assertRaisesRegex(RuntimeError, "requires restart"):
                future.result(0)
        with self.assertRaisesRegex(RuntimeError, "requires restart"):
            b.submit("a", [1])


def mlp_tensors(hidden, units, count):
    import torch

    return {"norm.weight": 1 + 0.1 * torch.randn(hidden), "norm.bias": 0.1 * torch.randn(hidden),
            "fc1.weight": torch.randn(units, hidden) / hidden ** 0.5, "fc1.bias": 0.1 * torch.randn(units),
            "fc2.weight": torch.randn(count, units) / units ** 0.5, "fc2.bias": 0.1 * torch.randn(count)}


def reference_mlp(tensors, x):
    """The recipe's head written out by hand: LayerNorm (eps 1e-5) -> Linear -> exact GELU -> Linear."""
    import torch

    x = x.double()
    t = {k: v.double() for k, v in tensors.items()}
    mean, var = x.mean(-1, keepdim=True), x.var(-1, unbiased=False, keepdim=True)
    h = (x - mean) / torch.sqrt(var + 1e-5) * t["norm.weight"] + t["norm.bias"]
    h = h @ t["fc1.weight"].T + t["fc1.bias"]
    h = 0.5 * h * (1 + torch.erf(h / 2 ** 0.5))
    return h @ t["fc2.weight"].T + t["fc2.bias"]

def fixture_tensor(entry):
    import numpy
    import torch

    data = entry["f32le"] if "f32le" in entry else entry["features_f32le"]  # feature_parity.json
    raw = numpy.frombuffer(base64.b64decode(data), dtype="<f4").reshape(entry["shape"])
    return torch.from_numpy(raw.copy())


def head_parity_bundle(directory):
    """fixtures/head_parity.json as a bundle on disk, and its backbone spec."""
    from safetensors.torch import save_file

    fixture = json.loads((ROOT / "fixtures/head_parity.json").read_text())
    features = json.loads((ROOT / "fixtures/feature_parity.json").read_text())
    backbone = service.BackboneSpec(BACKBONE.repository, BACKBONE.revision, features["shape"][1], features["layer"])
    candidates = fixture["candidates"]
    config = dict(CONFIG, candidates=candidates, route_order=candidates[:-1], fallback_model=candidates[-1],
                  hidden_size=backbone.hidden_size, layer=backbone.layer, head=fixture["head"],
                  fingerprint=fixture["fingerprint"])
    (directory / "router_config.json").write_text(json.dumps(config))
    save_file({k: fixture_tensor(v) for k, v in fixture["tensors"].items()}, str(directory / "router_head.safetensors"))
    return backbone, fixture_tensor(features), fixture_tensor(fixture["logits"])


class HeadParityTests(unittest.TestCase):
    """fixtures/head_parity.json: a head the recipe's own MLPHead fitted and exported, with the
    trainer's logits on the trainer's features (make_parity_fixture.py)."""

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"), "needs torch")
    def test_the_runtime_reproduces_the_trainers_logits(self):
        import tempfile

        import torch

        with tempfile.TemporaryDirectory() as tmp:
            backbone, features, want = head_parity_bundle(Path(tmp))
            head = service.load_head(Path(tmp), backbone)
            got = torch.tensor(head.apply(features, list(range(len(features)))))
        # The trainer ran on a CUDA GPU and this runs on the CPU, both in float32.
        self.assertTrue(torch.allclose(got.float(), want, atol=1e-4, rtol=1e-4), (got - want).abs().max())


class FastKernelTests(unittest.TestCase):
    """service.fast_kernels reads the implementation transformers picked for Gated DeltaNet."""

    def model(self, implementation, layer_types=("linear_attention", "full_attention")):
        import types

        modeling = types.ModuleType("fake_modeling_qwen3_5")

        def torch_chunk_gated_delta_rule(*args, **kwargs):
            return None

        def make_wrapper(implementation):
            def wrapped(*args, **kwargs):  # like transformers' use_kernel_func_from_hub_with_fallback
                return implementation(*args, **kwargs)
            return wrapped

        modeling.torch_chunk_gated_delta_rule = make_wrapper(implementation or torch_chunk_gated_delta_rule)
        sys.modules[modeling.__name__] = modeling
        self.addCleanup(sys.modules.pop, modeling.__name__, None)
        model_type = type("Qwen3_5TextModel", (), {"__module__": modeling.__name__})
        model = model_type()
        model.config = types.SimpleNamespace(layer_types=list(layer_types))
        return model

    def test_flash_linear_attention_is_detected(self):
        def chunk_gated_delta_rule(*args, **kwargs):
            return None

        chunk_gated_delta_rule.__module__ = "fla.ops.gated_delta_rule.chunk"
        self.assertTrue(service.fast_kernels(self.model(chunk_gated_delta_rule)))

    def test_the_silent_torch_fallback_is_detected(self):
        self.assertFalse(service.fast_kernels(self.model(None)))

    def test_a_model_without_gated_deltanet_needs_no_kernels(self):
        self.assertIsNone(service.fast_kernels(self.model(None, layer_types=("full_attention",))))


class HttpTests(unittest.TestCase):
    def call(self, app, body, *, headers=None, path="/v1/systemone", method="POST"):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        sent = []

        async def receive():
            return {"type": "http.request", "body": raw, "more_body": False}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "path": path, "method": method,
                 "headers": headers if headers is not None else [(b"content-type", b"application/json"),
                                                                  (b"content-length", str(len(raw)).encode())]}
        asyncio.run(app(scope, receive, send))
        return sent[0]["status"], json.loads(sent[1]["body"]) if sent[1]["body"][:1] in (b"{", b"[") else sent[1]["body"]

    def test_answers_and_maps_errors(self):
        eng, _ = engine()
        app = service.App(eng)
        status, body = self.call(app, request())
        self.assertEqual((status, body["answers"]["model"]["choice"]), (200, "cheap"))
        status, body = self.call(app, request(questions={"model": {"type": "choice", "criteria": {"gpt-x": None}}}))
        self.assertEqual(status, 422)
        self.assertIn("unknown candidate gpt-x", body["error"]["message"])
        self.assertEqual(self.call(app, b"{not json")[0], 422)
        self.assertEqual(self.call(app, request(), headers=[])[0], 415)
        self.assertEqual(self.call(app, {}, path="/health", method="GET")[0], 200)
        self.assertEqual(self.call(app, {}, path="/v1/models", method="GET")[1], {"models": [{"id": "gradiated/router-1"}]})
        self.assertEqual(app.active, 0)

    def test_an_unloadable_head_is_503_for_that_version(self):
        store = head_store(lambda ws, v: (_ for _ in ()).throw(OSError("no grant")))
        app = service.App(service.Engine(CharTokenizer(), nothing, store))
        status, body = self.call(app, request())
        self.assertEqual((status, body["error"]["message"]), (503, "this router version could not be loaded"))

    def test_the_qualification_probe_loads_the_head_and_answers_a_canary(self):
        eng, seen = engine()
        app = service.App(eng)
        probe = {"name": VERSION, "workspace_id": WS}
        self.assertEqual(self.call(app, probe, path="/internal/adapters/probe"), (200, {"ready": True}))
        self.assertEqual(len(seen), 1)
        self.assertEqual(self.call(app, {"name": "x", "workspace_id": WS}, path="/internal/adapters/probe")[0], 422)

        def bad_bundle(found, backbone):
            raise ValueError("adapter kind is not frozen_head")

        for loader, fetch, want in [
            (bad_bundle, lambda ws, v: v, (422, {"error": "invalid_adapter"})),
            (lambda found, backbone: found, lambda ws, v: (_ for _ in ()).throw(OSError("no grant")), (503, {"error": "adapter_unavailable"})),
        ]:
            store = head_store(fetch, loader=loader)
            app = service.App(service.Engine(CharTokenizer(), nothing, store))
            self.assertEqual(self.call(app, probe, path="/internal/adapters/probe"), want)

    def test_a_flooding_workspace_is_refused_before_rendering(self):
        eng, _ = engine()
        rendered = []
        prepare = eng.prepare
        eng.prepare = lambda data: rendered.append(data["model"]) or prepare(data)
        eng.batcher.max_queued_per_tenant = 1
        eng.batcher.admit(WS)  # one request from this workspace is already in flight
        app = service.App(eng)
        status, body = self.call(app, request())
        self.assertEqual((status, body["error"]["message"]), (429, "too many requests queued for this workspace"))
        self.assertEqual(rendered, [])
        other = "0193a1b2-0000-7000-8000-000000000002"
        self.assertEqual(self.call(app, request(model=f"{other}/{VERSION}"))[0], 200)
        eng.batcher.withdraw(WS)
        self.assertEqual(self.call(app, request())[0], 200)
        self.assertEqual((dict(eng.batcher.pending), app.renders, app.active), ({}, {}, 0))

    def test_a_client_that_disconnects_cancels_its_queued_job(self):
        release = threading.Event()
        ran = []

        def forward(sequences, width):
            ran.extend(sequences)
            release.wait(5)
            return [[0.0]] * len(sequences)

        head, _ = fake_head()
        eng = service.Engine(CharTokenizer(), forward, head_store(lambda ws, v: None, loader=lambda found, backbone: head))
        blocker = eng.batcher.submit("other", [7, 7, 7])  # holds the GPU thread
        deadline = time.monotonic() + 5
        while not ran and time.monotonic() < deadline:
            time.sleep(0.01)
        app = service.App(eng)
        raw = json.dumps(request()).encode()
        sent, messages = [], [{"type": "http.request", "body": raw, "more_body": False}]

        async def receive():
            if messages:
                return messages.pop(0)
            await asyncio.sleep(0.05)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "path": "/v1/systemone", "method": "POST",
                 "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode())]}
        asyncio.run(app(scope, receive, send))
        self.assertEqual(sent, [], "nobody left to answer")
        self.assertEqual(app.active, 0)
        release.set()
        blocker.result(5)
        deadline = time.monotonic() + 5
        while eng.batcher.queued and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)
        self.assertEqual(ran, [[7, 7, 7]], "the cancelled request never reached the GPU")
        self.assertEqual(dict(eng.batcher.pending), {})

    def test_a_client_that_disconnects_during_a_cold_load_releases_its_place(self):
        fetching, release, ran = threading.Event(), threading.Event(), []
        head, _ = fake_head()

        def fetch(ws, v):
            fetching.set()
            release.wait(5)  # a slow cold fetch
            return None

        def forward(sequences, width):
            ran.extend(sequences)
            return [[0.0]] * len(sequences)

        eng = service.Engine(CharTokenizer(), forward, head_store(fetch, loader=lambda found, backbone: head))
        app = service.App(eng)
        raw = json.dumps(request()).encode()
        sent, messages = [], [{"type": "http.request", "body": raw, "more_body": False}]

        async def receive():
            if messages:
                return messages.pop(0)
            while not fetching.is_set():
                await asyncio.sleep(0.01)
            return {"type": "http.disconnect"}  # leaves while the head is still being fetched

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "path": "/v1/systemone", "method": "POST",
                 "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode())]}
        asyncio.run(app(scope, receive, send))
        self.assertEqual(sent, [])
        self.assertEqual((app.active, dict(eng.batcher.pending)), (0, {}), "admission and the tenant's place are free")
        release.set()
        time.sleep(0.2)
        self.assertEqual((ran, eng.batcher.queued), ([], 0), "the abandoned request never ran")

    def test_a_client_that_leaves_mid_render_keeps_its_render_slot_until_the_render_ends(self):
        """A running render cannot be stopped, so the tenant's slot stays taken until it ends:
        disconnecting and retrying cannot pile abandoned renders onto the shared threads."""
        rendering, release = threading.Event(), threading.Event()
        eng, _ = engine()
        prepare = eng.prepare

        def slow_prepare(data):
            rendering.set()
            release.wait(5)
            return prepare(data)

        eng.prepare = slow_prepare
        app = service.App(eng)
        raw = json.dumps(request()).encode()
        sent, messages = [], [{"type": "http.request", "body": raw, "more_body": False}]

        async def receive():
            if messages:
                return messages.pop(0)
            while not rendering.is_set():
                await asyncio.sleep(0.01)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "path": "/v1/systemone", "method": "POST",
                 "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode())]}

        async def run():
            await app(scope, receive, send)
            held = (app.renders[WS][1], app.renders[WS][0]._value)
            release.set()
            for _ in range(500):
                if not app.renders:
                    break
                await asyncio.sleep(0.01)
            return held

        held = asyncio.run(run())
        self.assertEqual(sent, [])
        self.assertEqual(held, (1, service.RENDERS_PER_TENANT - 1), "the slot outlives the request")
        self.assertEqual((app.renders, app.active, dict(eng.batcher.pending)), ({}, 0, {}))

    def test_busy_slots_are_429_and_auth_is_required(self):
        eng, _ = engine()
        app = service.App(eng, token=b"t" * 16, max_active=1)
        auth = [(b"authorization", b"Bearer " + b"t" * 16), (b"content-type", b"application/json")]
        self.assertEqual(self.call(app, request())[0], 401)
        app.slots.acquire()
        self.assertEqual(self.call(app, request(), headers=auth)[0], 429)
        app.slots.release()
        self.assertEqual(self.call(app, request(), headers=auth + [(b"content-length", b"10")])[0], 200)
        self.assertIn("router_busy_rejections_total 1", self.call(app, {}, path="/metrics", method="GET", headers=auth)[1].decode())
        app.slots.acquire()
        probe = {"name": VERSION, "workspace_id": WS}
        self.assertEqual(self.call(app, probe, path="/internal/adapters/probe", headers=auth)[0], 429)
        app.slots.release()
        self.assertEqual(self.call(app, probe, path="/internal/adapters/probe", headers=auth)[0], 200)
        self.assertEqual(app.active, 0)


class TieBreakTests(unittest.TestCase):
    def test_workspaces_with_one_request_each_all_get_served(self):
        batcher = service.Batcher(forward=None)  # take() only; nothing runs on a GPU
        prompt = [0] * 1200  # six of these fit in one batch
        answered = collections.Counter()
        for n in range(16):
            batcher.submit(f"ws-{n:02d}", prompt)
        for _ in range(100):  # 100 batches
            for job in batcher.take():
                answered[job.tenant] += 1
                batcher.submit(job.tenant, prompt)  # its next request arrives at once
        self.assertEqual(len(answered), 16)


if __name__ == "__main__":
    unittest.main()
