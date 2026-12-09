"""Router heads on one frozen backbone, served as native SystemOne (docs/ROUTER_SERVING.md).

One process per GPU holds the backbone the router recipe is locked to: Qwen3.5-2B cut after
decoder layer L (``backbone.json``), read at the last token's residual stream. Each published
router version adds only its MLP head (``router_head.safetensors``, about 2 MB) and
``router_config.json``, loaded on first use and kept in an LRU bounded by bytes. Requests from
every router and tenant are micro-batched through one backbone forward pass, then each request
gets its own head (``Batcher``). Prompts are rendered by grad's own renderer and the policy is
grad's ``RouterPolicy``, both vendored at one pinned grad commit (``source.json``).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import concurrent.futures
import dataclasses
import functools
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
# The shared head-bundle code (inference/lora): beside service.py in the packaged bundle, two levels up
# in the repository.
for _lora in (HERE / "lora", *(parent / "lora" for parent in HERE.parents[1:2])):
    if (_lora / "head_bundles.py").is_file():
        sys.path.insert(0, str(_lora))
        break

from grad_router import RouterPolicy  # noqa: E402
from grad_trainer.errors import RecipeConfigError, RecipeDataError  # noqa: E402
from grad_trainer.templates import TEMPLATE_REVISIONS, render_chat, tokenize_rendered  # noqa: E402

from head_bundles import BundleCache, HeadStore, HeadUnavailable, bundle_fetcher, local_fetcher  # noqa: E402,F401
from kev_http import HttpError, _object, read_token, respond_error, respond_json, respond_text  # noqa: E402

log = logging.getLogger("router")

SERVED_MODEL = "gradiated/router-1"
MAX_TOKENS = 32768  # The recipe's own cap: a router left-truncates to its max_seq_len, at most this.
MAX_BODY = 8 * 1024 * 1024
BODY_READ_TIMEOUT_SECONDS = 15
# Admission: requests in flight in this process (rendering, queued or on the GPU). More are 429.
MAX_ACTIVE = 256
# The micro-batcher's bounds: queued requests in all and per tenant (workspace), the padded
# tokens and requests in one forward pass, and how long a request may wait for the GPU.
MAX_QUEUED = 192
MAX_QUEUED_PER_TENANT = 48
MAX_BATCH = 64
# Padded tokens per batch; a lone prompt longer than this still runs, alone. On an H100 the
# cut Qwen3.5-2B saturates at about 180k tokens/s from about 4k tokens per pass, so larger
# batches add latency (and a light tenant's wait for the pass ahead of it) without throughput.
MAX_BATCH_TOKENS = 8192
QUEUE_TIMEOUT_SECONDS = 2.0
PAD_MULTIPLE = 64  # padded widths are multiples of this, bounding the shapes the kernels see
LONG_WIDTH = 4096  # ... and above it, of LONG_MULTIPLE
LONG_MULTIPLE = 1024
# A short pass is bound by kernel launches, not compute (an H100 takes about 22 ms for one
# prompt of up to 1k tokens): up to this many padded tokens, a pass is filled up to a power
# of two with copies of a row rather than cut into several passes.
FILL_ROWS_TOKENS = 4096
RENDER_THREADS = 8
RENDERS_PER_TENANT = 2  # a tenant renders at most this many requests at once, so others get threads
MAX_DEPTH = 32
MAX_OPTIONS = 255
MAX_CANDIDATES = 64  # MAX_ROUTER_CANDIDATES in the contracts: publish refuses more.
# The MLP head: LayerNorm(hidden) -> Linear(hidden, head.hidden) -> GELU -> Linear(head.hidden, C).
# On Qwen3.5-2B (2,048 wide) with 256 hidden units it is about 0.53M parameters, 2.1 MB in F32.
# router_bundle format_version 3, which mirrors decision_bundle v3 (grad's ARTIFACT_FORMATS).
FORMAT_VERSION = 3
HEAD_SPEC = {"kind": "mlp", "activation": "gelu_erf", "layer_norm_eps": 1e-5}
MAX_HEAD_HIDDEN = 1024
MAX_HEAD_BYTES = 12 * 1024 * 1024  # within the 16 MiB a router bundle may unpack to
MAX_NAME = 200
# Heads stay on the GPU, least recently used out: about 1,900 routers of 2.1 MB in 4 GiB. An
# evicted head reloads from the verified bundle on disk (MAX_DISK_BUNDLES) in milliseconds.
HEAD_CACHE_BYTES = 4 * 1024 * 1024 * 1024
BUNDLE_FETCH_SECONDS = 10
MAX_BUNDLE_BYTES = 16 * 1024 * 1024  # a router bundle's archive and unpacked payload
HEAD_FILES = ("router_config.json", "router_head.safetensors")
PRIORITIES = (-10, 0, 10)
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
RUNTIME_NAME = re.compile(rf"^({UUID})/({UUID})$")


class InvalidRequest(Exception):
    pass


class ClientGone(Exception):
    """The HTTP client disconnected before its answer was ready."""


class Busy(Exception):
    """The runtime or this tenant's queue is full (429), or a request waited too long (503)."""

    def __init__(self, message, status=429):
        super().__init__(message)
        self.status = status


@dataclasses.dataclass(frozen=True)
class BackboneSpec:
    repository: str
    revision: str
    hidden_size: int
    layer: int | None = None  # decoder layers run; the feature is the residual after the last one


# --------------------------------------------------------------------------- heads


def check_config(cfg, backbone):
    """The bundle must be a frozen-head router trained on exactly this backbone."""
    problems = []
    if cfg.get("format") != "router_bundle" or cfg.get("format_version") != FORMAT_VERSION:
        problems.append(f"not a router_bundle config of format version {FORMAT_VERSION}")
    if (cfg.get("adapter") or {}).get("kind") != "frozen_head":
        problems.append("adapter kind is not frozen_head")
    if cfg.get("base_model_repo") != backbone.repository or cfg.get("base_model_revision") != backbone.revision:
        problems.append(f"trained on {cfg.get('base_model_repo')}@{cfg.get('base_model_revision')}, "
                        f"not {backbone.repository}@{backbone.revision}")
    # This runtime serves the training revision itself (bf16), so the two are one commit.
    if cfg.get("serving_revision") != backbone.revision:
        problems.append(f"serving_revision {cfg.get('serving_revision')} is not this runtime's {backbone.revision}")
    if cfg.get("pooling") != "last_token" or cfg.get("truncation_side") != "left":
        problems.append("pooling or truncation differs from last_token/left")
    # A bundle without `layer` read the full-depth model after its final norm: another feature.
    if cfg.get("layer") != backbone.layer:
        problems.append(f"trained on the residual after layer {cfg.get('layer')}, not {backbone.layer}")
    if cfg.get("hidden_size") != backbone.hidden_size:
        problems.append(f"hidden_size {cfg.get('hidden_size')} is not {backbone.hidden_size}")
    length = cfg.get("max_seq_len")
    if type(length) is not int or not 0 < length <= MAX_TOKENS:
        problems.append(f"max_seq_len must be 1..{MAX_TOKENS}")
    if cfg.get("template_revision") not in TEMPLATE_REVISIONS:
        problems.append(f"template {cfg.get('template_revision')!r} has no renderer here")
    kwargs = cfg.get("chat_template_kwargs") or {}
    if kwargs.get("add_generation_prompt") is not True or kwargs.get("enable_thinking", True) is not True:
        problems.append("chat_template_kwargs differ from the recipe's")
    if cfg.get("head_file") != "router_head.safetensors":
        problems.append("head_file is not router_head.safetensors")
    head = cfg.get("head")
    if (not isinstance(head, dict) or set(head) != {*HEAD_SPEC, "hidden"}
            or any(head.get(k) != v for k, v in HEAD_SPEC.items())
            or type(head.get("hidden")) is not int or not 0 < head["hidden"] <= MAX_HEAD_HIDDEN):
        problems.append(f"head must be {{kind: mlp, hidden: 1..{MAX_HEAD_HIDDEN}, activation: gelu_erf, "
                        f"layer_norm_eps: 1e-5}}, not {head!r}")
    if cfg.get("template_revision") in TEMPLATE_REVISIONS and cfg.get("render_sha256") != render_sha256(cfg):
        problems.append("render_sha256 differs from this runtime's rendering of grad's RENDER_PROBE")
    candidates = cfg.get("candidates")
    if (not isinstance(candidates, list) or not 2 <= len(candidates) <= MAX_CANDIDATES
            or len(set(candidates)) != len(candidates)
            or not all(isinstance(c, str) and 0 < len(c) <= MAX_NAME for c in candidates)):
        problems.append(f"candidates must be 2 to {MAX_CANDIDATES} distinct names")
    elif not problems and head_bytes(cfg["hidden_size"], head["hidden"], len(candidates)) > MAX_HEAD_BYTES:
        problems.append(f"the head exceeds {MAX_HEAD_BYTES // 2**20} MiB")
    if isinstance(candidates, list) and cfg.get("fingerprint") != router_fingerprint(candidates, cfg.get("fallback_model")):
        problems.append("fingerprint does not match the candidates and fallback_model")
    # As the decision bundle's check: calibration must be finite, temperatures positive.
    temperatures = cfg.get("temperatures", {})
    if (not isinstance(temperatures, dict) or (isinstance(candidates, list) and set(temperatures) - set(candidates))
            or not all(_number(t) and t > 0 for t in [cfg.get("temperature", 1.0), *temperatures.values()])):
        problems.append("temperatures must be finite, positive and per candidate")
    if any(cfg.get(key) is not None and not _number(cfg[key]) for key in ("threshold", "lambda")):
        problems.append("threshold and lambda must be finite numbers or null")
    if problems:
        raise ValueError("; ".join(problems))


@functools.lru_cache(maxsize=1)
def render_probe():
    """grad's RENDER_PROBE conversations, read from the vendored recipe (data only: it imports torch)."""
    import ast

    tree = ast.parse((HERE / "vendor/router_recipe.py.txt").read_text())
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else (
            node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
        if isinstance(target, ast.Name) and target.id == "RENDER_PROBE":
            return ast.literal_eval(node.value)
    raise RuntimeError("the vendored router recipe has no RENDER_PROBE")


@functools.lru_cache(maxsize=64)
def _render_sha256(template_revision, thinking, preserve_thinking):
    cfg = {"template_revision": template_revision, "thinking": thinking, "preserve_thinking": preserve_thinking}
    digest = hashlib.sha256()
    for messages in render_probe():
        digest.update(render(cfg, [dict(m) for m in messages]).text.encode() + b"\x1e")
    return digest.hexdigest()


def render_sha256(cfg):
    """SHA-256 of grad's RENDER_PROBE rendered with the bundle's settings, as grad's
    RouterTask.render_sha256 computes it: each prompt's text in UTF-8, then 0x1E. Equal hashes
    mean this runtime renders prompts as the run that trained the head did."""
    try:
        return _render_sha256(cfg["template_revision"], cfg.get("thinking", "auto"),
                              bool(cfg.get("preserve_thinking", False)))
    except InvalidRequest:
        return None


def router_fingerprint(candidates, fallback):
    """grad's router contract fingerprint: SHA-256 of the canonical JSON of the sorted candidates
    and the fallback, which the SDKs compare against a router before routing with it."""
    try:
        body = json.dumps({"candidates": sorted(candidates), "fallback": fallback}, sort_keys=True,
                          separators=(",", ":"), ensure_ascii=False)
    except TypeError:
        return None
    return hashlib.sha256(body.encode()).hexdigest()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def check_published(cfg, adapter):
    """The bundle must be the one the version was published with: same candidates and fallback."""
    if adapter is not None and (list(cfg.get("candidates") or []) != list(adapter.get("candidates") or [])
                                or cfg.get("fallback_model") != adapter.get("fallback_model")):
        raise ValueError("router_config.json does not match the published version's candidates and fallback")


def head_bytes(hidden, units, candidates):
    return 4 * (2 * hidden + units * hidden + units + candidates * units + candidates)


class HeadOutputInvalid(ValueError):
    """A head's own output is unusable for finite features: the version is invalid, not unlucky."""


def finite_rows(features, count):
    """Whether each of the first ``count`` rows of a pass's features is all finite (a tensor, or
    plain lists in tests)."""
    if hasattr(features, "isfinite"):
        return features[:count].isfinite().reshape(count, -1).all(dim=1).tolist()
    return [all(not isinstance(v, float) or math.isfinite(v) for v in (row if isinstance(row, (list, tuple)) else [row]))
            for row in features[:count]]


@dataclasses.dataclass(frozen=True)
class Head:
    """A router version's MLP head, on the backbone's device in F32 and in eval mode (dropout
    is training-only): logits = fc2(gelu(fc1(layer_norm(x)))), with torch's defaults (LayerNorm
    eps 1e-5, exact erf GELU), as grad's recipe trains it."""

    config: dict
    policy: RouterPolicy
    module: object  # torch.nn.Sequential(LayerNorm, Linear, GELU, Linear), eval, no grad
    nbytes: int = 0

    @property
    def candidates(self):
        return self.policy.candidates

    def apply(self, features, rows):
        """Logits (float64 lists) for ``rows`` of a batch's float32 features, in one pass."""
        import torch

        with torch.inference_mode():
            index = torch.tensor(rows, device=features.device)
            logits = self.module(features.index_select(0, index)).double()
            # A head that overflows for some input is this version's fault: raised here, inside the
            # batcher's per-head handler, it invalidates the version instead of failing late.
            if not bool(torch.isfinite(logits).all()):
                raise HeadOutputInvalid("router head produced non-finite logits")
            return logits.cpu().tolist()


def router_heads(fetch, backbone, device="cpu", capacity_bytes=HEAD_CACHE_BYTES, **options):
    """The shared head store (lora/head_bundles.py) holding this runtime's router heads."""
    return HeadStore(fetch, functools.partial(load_head, backbone=backbone, device=device), capacity_bytes,
                     noun="router version", **options)


def load_head(found, backbone, device="cpu"):
    """``found`` is the bundle directory, or ``(directory, adapter)`` with the published version's
    adapter metadata, whose candidates and fallback the bundle must match."""
    directory, expected = found if isinstance(found, tuple) else (found, None)
    try:
        return _parse_head(Path(directory), backbone, expected, device)
    except (ValueError, OSError):
        raise  # ValueError: an unservable bundle (422); OSError: the disk, not the bundle (503).
    except Exception as exc:
        # A malformed bundle (bad safetensors, a config of the wrong JSON type, ...) is
        # unservable, not a transient failure.
        raise ValueError(f"malformed router bundle: {type(exc).__name__}: {exc}") from exc


def _parse_head(directory, backbone, expected, device):
    cfg = json.loads((directory / "router_config.json").read_text(), object_pairs_hook=_object)
    if not isinstance(cfg, dict):
        raise ValueError("router_config.json must be a JSON object")
    check_config(cfg, backbone)
    check_published(cfg, expected)
    policy = RouterPolicy.from_config(cfg)  # validates the policy fields the way grad does

    import torch
    from safetensors.torch import load_file

    if not set(policy.route_order) <= set(policy.candidates):
        raise ValueError("route_order names a model that is not a candidate")
    tensors = load_file(str(directory / "router_head.safetensors"))
    count, hidden, units = len(cfg["candidates"]), backbone.hidden_size, cfg["head"]["hidden"]
    shapes = {"norm.weight": (hidden,), "norm.bias": (hidden,), "fc1.weight": (units, hidden), "fc1.bias": (units,),
              "fc2.weight": (count, units), "fc2.bias": (count,)}
    if (set(tensors) != set(shapes) or any(t.dtype != torch.float32 or tuple(t.shape) != shapes[n]
                                           or not bool(torch.isfinite(t).all()) for n, t in tensors.items())):
        raise ValueError("router_head.safetensors must hold finite F32 norm, fc1 and fc2 weights and biases "
                         f"of shapes {shapes}")
    module = torch.nn.Sequential(collections.OrderedDict([
        ("norm", torch.nn.LayerNorm(hidden, eps=cfg["head"]["layer_norm_eps"])), ("fc1", torch.nn.Linear(hidden, units)),
        ("gelu", torch.nn.GELU()),
        ("fc2", torch.nn.Linear(units, count))]))
    module.load_state_dict(tensors, strict=True)
    module = module.to(device).eval().requires_grad_(False)
    return Head(cfg, policy, module, head_bytes(hidden, units, count))


# --------------------------------------------------------------------------- prompts


def prompt_messages(messages):
    """The conversation up to the trailing assistant turns, as the recipe trains on it. OpenAI's
    ``developer`` role is a system prompt: grad's trace import and trainer endpoint map it so."""
    messages = [dict(m, role="system") if m.get("role") == "developer" else m for m in messages]
    cut = len(messages)
    while cut and messages[cut - 1].get("role") == "assistant":
        cut -= 1
    if not cut:
        raise InvalidRequest("state must contain a non-assistant message")
    return messages[:cut]


def check_text_only(messages):
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(
            not isinstance(part, dict) or part.get("type") != "text" for part in content
        ):
            raise InvalidRequest("routers take text messages only; image, audio and file parts are not supported")


def render(cfg, messages):
    """grad's rendering of the prompt with the bundle's template and the generation header."""
    check_text_only(messages)
    try:
        return render_chat(
            prompt_messages(messages),
            record_id="request",
            train_on="last",
            thinking=cfg.get("thinking", "auto"),
            preserve_thinking=bool(cfg.get("preserve_thinking", False)),
            template_revision=cfg["template_revision"],
            add_generation_prompt=True,
        )
    except (RecipeDataError, RecipeConfigError) as exc:
        raise InvalidRequest(f"messages cannot be rendered: {exc}") from None


def prompt_ids(tokenizer, cfg, messages):
    """Token IDs exactly as RouterTask._encode builds them: the rendered prompt tokenized
    without special tokens, keeping the last max_seq_len tokens."""
    ids = tokenize_rendered(render(cfg, messages), tokenizer).input_ids
    return [int(i) for i in ids[-cfg["max_seq_len"]:]]


# --------------------------------------------------------------------------- micro-batching


def padded_width(length):
    """Prompts pad to multiples of 64 tokens up to 4,096 and of 1,024 above: the kernels
    compile again for some long widths (about 9 s each on an H100), so long passes only use
    the 28 widths the warmup has seen."""
    multiple = PAD_MULTIPLE if length <= LONG_WIDTH else LONG_MULTIPLE
    return -(-length // multiple) * multiple


def exit_soon(delay=1.0):
    """Exit the process after ``delay`` seconds, long enough for the failed requests' errors to be
    sent, so the host's supervisor restarts the runtime with backoff."""
    log.error("runtime_exiting reason=backbone_failed")
    timer = threading.Timer(delay, os._exit, args=(1,))
    timer.daemon = True
    timer.start()


@dataclasses.dataclass(eq=False)
class Job:
    tenant: str
    ids: list
    future: concurrent.futures.Future
    enqueued: float
    head: object = None  # applied to this job's feature row after the shared pass
    key: tuple = None  # (workspace, version) of the head, to drop it if it fails at serving time


def power_of_two_chunks(jobs):
    """Runs of 64, 32, ..., 1 jobs: flash-linear-attention autotunes some kernels per batch
    size (about 0.7 s on an H100 for each new one), so passes only ever use the sizes the
    warmup has seen."""
    chunks, start = [], 0
    while start < len(jobs):
        size = 1 << ((len(jobs) - start).bit_length() - 1)
        chunks.append(jobs[start:start + size])
        start += size
    return chunks


def passes(batch):
    """A batch's forward passes: similar lengths together, each pass a power of two in size,
    or small enough to fill up to one."""
    for group in split_by_length(batch):
        width = padded_width(max(len(j.ids) for j in group))
        if (1 << (len(group) - 1).bit_length()) * width <= FILL_ROWS_TOKENS:
            yield group
        else:
            yield from power_of_two_chunks(group)


def split_by_length(jobs):
    """One batch as forward passes of similar length: sorted, and cut wherever a pass would be
    more than twice the tokens of running each prompt alone at its own padded width. A causal
    model's right padding never changes earlier positions, so how a batch is cut changes cost,
    not features."""
    groups, current, alone = [], [], 0
    for job in sorted(jobs, key=lambda j: len(j.ids)):
        width = padded_width(len(job.ids))
        if current and width * (len(current) + 1) > 2 * (alone + width):
            groups.append(current)
            current, alone = [], 0
        current.append(job)
        alone += width
    return groups + [current] if current else groups


class Batcher:
    """One GPU thread runs the backbone over requests from every router and tenant at once.

    A batch starts as soon as the GPU is free, so a lone request never waits for company. It is
    filled fairly: the tenant (workspace) with the fewest tokens served among those waiting
    goes next, and a tenant that was idle joins at the least-served waiting tenant's count, so
    nobody banks credit. Queues are bounded overall and per tenant (``Busy``, 429), a request
    that waits ``queue_timeout`` for the GPU is answered 503, and a batch holds at most
    ``max_batch`` requests and ``max_batch_tokens`` padded tokens. A forward error fails the
    batch and everything queued, and the runtime then needs a restart.
    """

    def __init__(self, forward, *, max_batch=MAX_BATCH, max_batch_tokens=MAX_BATCH_TOKENS,
                 max_queued=MAX_QUEUED, max_queued_per_tenant=MAX_QUEUED_PER_TENANT,
                 queue_timeout=QUEUE_TIMEOUT_SECONDS, clock=time.monotonic, on_fatal=None,
                 on_head_failed=None):
        self.forward, self.clock = forward, clock
        # A failed forward pass leaves the GPU in an unknown state: the process exits so the host's
        # supervisor (desmond) restarts it with backoff. Tests pass their own.
        self.on_fatal = on_fatal or exit_soon
        self.on_head_failed = on_head_failed or (lambda key, invalid: None)
        self.max_batch, self.max_batch_tokens, self.queue_timeout = max_batch, max_batch_tokens, queue_timeout
        self.max_queued, self.max_queued_per_tenant = max_queued, max_queued_per_tenant
        self.cond = threading.Condition()
        self.queues = {}  # tenant -> deque of Jobs, only while it has some
        # Requests admitted per tenant and not yet taken into a batch: rendering or queued.
        # The bounds apply here, before any rendering, so a flood is refused for the price of
        # parsing its request line.
        self.pending = collections.Counter()
        self.served = {}  # tenant -> tokens served while waiting (start-time fair queueing)
        self.queued = 0
        self.healthy = True
        self.thread = None
        self.stats = collections.Counter()

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="router-gpu", daemon=True)
            self.thread.start()
        return self

    def admit(self, tenant):
        """Reserve a place for a request before it renders; ``submit(..., admitted=True)`` or
        ``withdraw`` ends the reservation."""
        with self.cond:
            if not self.healthy:
                raise RuntimeError("runtime requires restart")
            if sum(self.pending.values()) >= self.max_queued:
                self.stats["rejected_full"] += 1
                raise Busy("runtime busy")
            if self.pending[tenant] >= self.max_queued_per_tenant:
                self.stats["rejected_tenant"] += 1
                raise Busy("too many requests queued for this workspace")
            self.pending[tenant] += 1

    def withdraw(self, tenant):
        with self.cond:
            self._settle(tenant)

    def _settle(self, tenant):
        self.pending[tenant] -= 1
        if self.pending[tenant] <= 0:
            del self.pending[tenant]

    def submit(self, tenant, ids, admitted=False, head=None, key=None):
        """Queue a prompt; the future gives its head's logits, or its feature row without a head."""
        if not admitted:
            self.admit(tenant)
        future = concurrent.futures.Future()
        with self.cond:
            if not self.healthy:
                self._settle(tenant)
                raise RuntimeError("runtime requires restart")
            queue = self.queues.get(tenant)
            if queue is None:
                queue = self.queues[tenant] = collections.deque()
                self.served[tenant] = min(self.served.values(), default=0)
            queue.append(Job(tenant, ids, future, self.clock(), head, key))
            self.queued += 1
            self.cond.notify()
        return future

    def _pop(self, tenant):
        queue = self.queues[tenant]
        job = queue.popleft()
        self.queued -= 1
        self._settle(tenant)
        if not queue:
            del self.queues[tenant], self.served[tenant]
        return job

    def _expire(self):
        now = self.clock()
        for tenant in list(self.queues):
            queue = self.queues.get(tenant)
            while queue and (queue[0].future.cancelled() or now - queue[0].enqueued > self.queue_timeout):
                job = self._pop(tenant)
                if job.future.set_running_or_notify_cancel():
                    self.stats["timeouts"] += 1
                    job.future.set_exception(Busy("the router waited too long for the GPU", 503))
                queue = self.queues.get(tenant)

    def take(self):
        """The next batch, fair by tokens across tenants. Holds the lock."""
        with self.cond:
            self._expire()
            batch, width = [], 0
            while len(batch) < self.max_batch and self.queues:
                for *_, tenant in sorted((served, self.queues[tenant][0].enqueued, tenant) for tenant, served in self.served.items()):
                    grown = max(width, padded_width(len(self.queues[tenant][0].ids)))
                    if not batch or grown * (len(batch) + 1) <= self.max_batch_tokens:
                        break
                else:
                    break
                served = self.served[tenant]
                job = self._pop(tenant)
                if not job.future.set_running_or_notify_cancel():
                    continue  # the client went away while it waited
                if tenant in self.served:
                    self.served[tenant] = served + len(job.ids)
                batch.append(job)
                width = grown
            return batch

    def run_batch(self, batch):
        self.stats["batches"] += 1
        self.stats["requests"] += len(batch)
        for group in passes(batch):
            width = padded_width(max(len(j.ids) for j in group))
            rows = [j.ids for j in group]
            filled = 1 << (len(rows) - 1).bit_length()
            if filled * width <= FILL_ROWS_TOKENS:
                rows += [rows[0]] * (filled - len(rows))
            self.stats["forward_passes"] += 1
            self.stats["real_tokens"] += sum(len(j.ids) for j in group)
            self.stats["padded_tokens"] += width * len(rows)
            try:
                features = self.forward(rows, width)
                # CUDA runs asynchronously: a backbone fault would otherwise surface at the first
                # sync inside a head and be taken for that router's fault. Waiting here charges it
                # to the backbone, which fails the batch and restarts the runtime.
                sync = getattr(self.forward, "sync", None)
                if sync is not None:
                    sync()
                # A prompt whose features came out NaN or infinite fails alone (500), before any
                # head sees them: no head could answer it, and its fault must not be charged to the
                # heads. The check runs on the GPU too, so a fault in it is a backbone fault.
                finite = finite_rows(features, len(group))
            except BaseException as exc:
                self._fail(batch, exc)
                return False
            if not all(finite):
                log.error("backbone_nonfinite rows=%d of %d", finite.count(False), len(group))
            # Each router version's head runs once over its rows of the pass.
            by_head = collections.defaultdict(list)
            for row, job in enumerate(group):
                if finite[row]:
                    by_head[id(job.head)].append(row)
                else:
                    job.future.set_exception(RuntimeError("invalid backbone output: non-finite features"))
            for rows_of_head in by_head.values():
                head = group[rows_of_head[0]].head
                try:
                    results = head.apply(features, rows_of_head) if head is not None else [
                        features[row] for row in rows_of_head]
                except Exception as exc:  # one router's head must not fail the others
                    log.error("head_failed error=%s: %s", type(exc).__name__, exc)
                    # Only non-finite logits from finite features prove the version bad (invalid_adapter
                    # for qualification); anything else, such as a CUDA allocation failure, may pass
                    # and stays retryable.
                    invalid = isinstance(exc, HeadOutputInvalid)
                    # Dropped and remembered as failed, so the version answers 503 at once for a while
                    # and reloads after, instead of failing every batch it joins.
                    if group[rows_of_head[0]].key is not None:
                        self.on_head_failed(group[rows_of_head[0]].key, invalid)
                    for row in rows_of_head:
                        group[row].future.set_exception(HeadUnavailable("router head failed", invalid=invalid))
                    continue
                for row, result in zip(rows_of_head, results):
                    group[row].future.set_result(result)
        return True

    def _fail(self, batch, exc):
        log.error("backbone_failed error=%s: %s", type(exc).__name__, exc)
        error = RuntimeError("inference failed; runtime requires restart")
        with self.cond:
            self.healthy = False
            while self.queues:
                job = self._pop(next(iter(self.queues)))
                if job.future.set_running_or_notify_cancel():
                    job.future.set_exception(error)
        for job in batch:
            if not job.future.done():
                job.future.set_exception(error)
        self.on_fatal()

    def _run(self):
        while self.healthy:
            with self.cond:
                if not self.queued:
                    self.cond.wait(timeout=0.5)
                    continue
            batch = self.take()
            if batch and not self.run_batch(batch):
                return


@dataclasses.dataclass(frozen=True)
class Prepared:
    model: str
    workspace_id: str
    version_id: str
    question: str
    offered: list
    head: Head
    ids: list


# --------------------------------------------------------------------------- requests


class CanaryHead:
    """Answers the runtime's base name, which the gateway forwards only for the platform's own
    replica verification (a targeted request from the verification workspace; #167). The worker
    verifies every new runtime process with a fixed SystemOne request before it is Ready. A
    router has no head for it, so the state's JSON runs through the shared backbone like any
    prompt, and the answer is the first offered option if the features are finite. It is a
    liveness check of the full serving path, not a routing decision."""

    config = {"template_revision": "qwen3.5@1", "thinking": "auto", "max_seq_len": 4096}
    nbytes = 0

    @staticmethod
    def apply(features, rows):
        out = []
        for row in rows:
            value = features[row]
            try:
                out.append(bool(value.isfinite().all()))
            except AttributeError:
                out.append(all(math.isfinite(v) for v in value))
        return out


CANARY = CanaryHead()


def validate_canary(data):
    """A base-name request: any JSON state and one choice question."""
    if not isinstance(data, dict) or set(data) - {"model", "state", "questions", "priority"}:
        raise InvalidRequest("unknown request fields or invalid object")
    questions = data.get("questions")
    if not isinstance(questions, dict) or len(questions) != 1:
        raise InvalidRequest("a router answers exactly one choice question")
    (name, question), = questions.items()
    if not isinstance(question, dict):
        raise InvalidRequest("a router answers a choice question")
    criteria = question.get("criteria")
    if question.get("type") != "choice" or not isinstance(criteria, dict) or not 1 <= len(criteria) <= MAX_OPTIONS:
        raise InvalidRequest("a router answers a choice question")
    state = json.dumps(data.get("state"), sort_keys=True, ensure_ascii=False, allow_nan=False)
    return name, list(criteria), [{"role": "user", "content": state}]


def validate(data):
    """The closed SystemOne envelope for a router: chat messages and one choice question."""
    if not isinstance(data, dict) or set(data) - {"model", "state", "questions", "priority"}:
        raise InvalidRequest("unknown request fields or invalid object")
    match = RUNTIME_NAME.match(data.get("model") or "") if isinstance(data.get("model"), str) else None
    if not match:
        raise InvalidRequest("model must be a router version's runtime name")
    priority = data.get("priority", 0)
    if type(priority) is not int or priority not in PRIORITIES:
        raise InvalidRequest(f"priority must be an integer in {PRIORITIES}")
    state = data.get("state")
    if not isinstance(state, list) or not state or not all(
        isinstance(m, dict) and m.get("role") in ("system", "developer", "user", "assistant", "tool") for m in state
    ):
        raise InvalidRequest("a router's state is the chat messages array, each with a role")
    questions = data.get("questions")
    if not isinstance(questions, dict) or len(questions) != 1:
        raise InvalidRequest("a router answers exactly one choice question")
    (name, question), = questions.items()
    if not 0 < len(name) <= MAX_NAME or not isinstance(question, dict) or set(question) - {"type", "instructions", "criteria"}:
        raise InvalidRequest("invalid question")
    criteria = question.get("criteria")
    if question.get("type") != "choice" or not isinstance(criteria, dict) or not 1 <= len(criteria) <= MAX_OPTIONS:
        raise InvalidRequest("a router answers a choice question whose options are candidate models")
    stack = [(data, 0)]
    while stack:
        value, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise InvalidRequest(f"JSON nesting exceeds {MAX_DEPTH} levels")
        if isinstance(value, dict):
            stack.extend((item, depth + 1) for item in value.values())
        elif isinstance(value, list):
            stack.extend((item, depth + 1) for item in value)
        elif isinstance(value, float) and not math.isfinite(value):
            raise InvalidRequest("JSON numbers must be finite")
    # Instructions and option descriptions are ignored: a router has no text-conditioned question.
    return match.group(1), match.group(2), name, list(criteria), state


class Engine:
    model = SERVED_MODEL

    def __init__(self, tokenizer, forward, heads, **batching):
        self.tokenizer, self.heads = tokenizer, heads
        batching.setdefault("on_head_failed", lambda key, invalid: heads.invalidate(*key, invalid=invalid))
        self.batcher = Batcher(forward, **batching).start()

    @property
    def healthy(self):
        return self.batcher.healthy

    def probe(self, workspace_id, version_id):
        """Qualification: load the version's head and answer a canary over every candidate."""
        head = self.heads.get(workspace_id, version_id)
        out = self.answer({
            "model": f"{workspace_id}/{version_id}",
            "state": [{"role": "user", "content": "Route this qualification request."}],
            "questions": {"model": {"type": "choice", "criteria": {name: None for name in head.candidates}}},
        })
        if out["answers"]["model"]["choice"] not in head.candidates:
            raise RuntimeError("router probe chose an unknown candidate")

    def prepare(self, data):
        """Validate, load the version's head and tokenize (CPU, off the event loop)."""
        if not self.healthy:
            raise RuntimeError("runtime requires restart")
        if isinstance(data, dict) and data.get("model") == SERVED_MODEL:
            name, offered, state = validate_canary(data)
            ids = prompt_ids(self.tokenizer, CANARY.config, state)
            return Prepared(SERVED_MODEL, "", "", name, offered, CANARY, ids)
        workspace_id, version_id, name, offered, state = validate(data)
        # A request never waits on another request's load of the same version (503 at once), as
        # linden-1's decision heads do; the load itself is bounded by the store.
        head = self.heads.get(workspace_id, version_id, wait=False)
        unknown = [m for m in offered if m not in head.candidates]
        if unknown:
            raise InvalidRequest(
                f"unknown candidate {', '.join(unknown)}: this router chooses among {', '.join(head.candidates)}")
        return Prepared(data["model"], workspace_id, version_id, name, offered, head,
                        prompt_ids(self.tokenizer, head.config, state))

    def submit(self, prepared, admitted=False):
        """Queue the prompt for the shared backbone; the future gives its head's logits."""
        key = (prepared.workspace_id, prepared.version_id) if prepared.head is not CANARY else None
        return self.batcher.submit(prepared.workspace_id, prepared.ids, admitted, prepared.head, key)

    @staticmethod
    def finish(prepared, logits, started):
        head = prepared.head
        if head is CANARY:
            if logits is not True:
                raise RuntimeError("invalid backbone output")
            first = prepared.offered[0]
            decision = {"choice": first, "confidence": 1.0,
                        "probabilities": {name: float(name == first) for name in prepared.offered}}
        else:
            decision = head.policy.decide(logits, allowed=prepared.offered)
        values = [decision["confidence"], *decision["probabilities"].values()]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise RuntimeError("invalid router output")
        return {
            "model": prepared.model,
            "answers": {prepared.question: {"type": "choice", **decision}},
            "usage": {"input_tokens": len(prepared.ids), "cached_input_tokens": 0, "output_tokens": 0},
            # Queueing and the batched forward pass.
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }

    def answer(self, data, timeout=None):
        prepared = self.prepare(data)
        started = time.perf_counter()
        return self.finish(prepared, self.submit(prepared).result(timeout), started)


# --------------------------------------------------------------------------- HTTP


class App:
    """Bounded ASGI: up to MAX_ACTIVE requests in flight. They render on a small thread pool,
    then wait without a thread for the engine's micro-batcher."""

    def __init__(self, engine, token=None, max_active=MAX_ACTIVE, render_threads=RENDER_THREADS):
        self.engine = engine
        self.render_pool = concurrent.futures.ThreadPoolExecutor(render_threads, thread_name_prefix="router-render")
        self.renders = {}  # tenant -> [asyncio.Semaphore, requests holding or waiting on it]
        self.token_digest = hashlib.sha256(token).digest() if token is not None else None
        self.slots = threading.BoundedSemaphore(max_active)
        self.max_active = max_active
        self.active = 0
        self.counter = threading.Lock()
        self.busy_rejections = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self._lifespan(receive, send)
        if scope["type"] != "http":
            return
        headers, path, method = scope.get("headers", []), scope["path"], scope["method"]
        if not self._authorized(headers):
            return await respond_error(send, 401, "unauthorized")
        if path == "/health" and method == "GET":
            if not self.engine.healthy:
                return await respond_error(send, 503, "runtime requires restart")
            return await respond_json(send, 200, {"status": "ok", "model": self.engine.model})
        if path == "/v1/models" and method == "GET":
            return await respond_json(send, 200, {"models": [{"id": self.engine.model}]})
        if path == "/metrics" and method == "GET":
            return await respond_text(send, 200, self._metrics())
        if path == "/internal/adapters/probe" and method == "POST":
            # A probe takes a request slot: it loads a head and runs the GPU like a request.
            if not self._admit():
                return await respond_error(send, 429, "runtime busy")
            try:
                return await self._probe(headers, receive, send)
            finally:
                self._release()
        if path != "/v1/systemone":
            return await respond_error(send, 404, "not found")
        if method != "POST":
            return await respond_error(send, 405, "method not allowed")
        if not self._admit():
            return await respond_error(send, 429, "runtime busy")
        try:
            data = await self._read_json(headers, receive)
            if data is not None:
                await self._infer(send, data, receive)
        except HttpError as exc:
            await respond_error(send, exc.status, exc.message)
        finally:
            self._release()

    async def _probe(self, headers, receive, send):
        """The adapter loader's probe contract: {name: version UUID, workspace_id} -> {ready: true}."""
        try:
            body = await self._read_json(headers, receive)
        except HttpError as exc:
            return await respond_error(send, exc.status, exc.message)
        uuid = re.compile(rf"^{UUID}$")
        if (not isinstance(body, dict) or not isinstance(body.get("name"), str) or not uuid.match(body["name"])
                or not isinstance(body.get("workspace_id"), str) or not uuid.match(body["workspace_id"])):
            return await respond_json(send, 422, {"error": "invalid_adapter"})
        try:
            await asyncio.to_thread(self.engine.probe, body["workspace_id"], body["name"])
        except HeadUnavailable as exc:
            return await respond_json(send, 422 if exc.invalid else 503,
                                      {"error": "invalid_adapter" if exc.invalid else "adapter_unavailable"})
        except InvalidRequest:
            return await respond_json(send, 422, {"error": "invalid_adapter"})
        except Exception:
            return await respond_json(send, 503, {"error": "preparation_failed"})
        await respond_json(send, 200, {"ready": True})

    def _admit(self):
        if not self.slots.acquire(blocking=False):
            with self.counter:
                self.busy_rejections += 1
            return False
        with self.counter:
            self.active += 1
        return True

    def _release(self):
        with self.counter:
            self.active -= 1
        self.slots.release()

    async def _lifespan(self, receive, send):
        while True:
            event = await receive()
            if event["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif event["type"] == "lifespan.shutdown":
                self.render_pool.shutdown(wait=False, cancel_futures=True)
                await send({"type": "lifespan.shutdown.complete"})
                return

    def _metrics(self):
        heads, batcher = self.engine.heads, self.engine.batcher
        stats = batcher.stats
        return (
            "# TYPE router_active gauge\n"
            f"router_active {self.active}\n"
            "# TYPE router_busy gauge\n"
            f"router_busy {int(self.active >= self.max_active)}\n"
            "# TYPE router_busy_rejections_total counter\n"
            f"router_busy_rejections_total {self.busy_rejections}\n"
            "# TYPE router_heads gauge\n"
            f"router_heads {len(heads.heads)}\n"
            "# TYPE router_head_loads_total counter\n"
            f"router_head_loads_total {heads.loads}\n"
            "# TYPE router_head_load_failures_total counter\n"
            f"router_head_load_failures_total {heads.failures}\n"
            "# TYPE router_head_bytes gauge\n"
            f"router_head_bytes {heads.bytes}\n"
            "# TYPE router_queued gauge\n"
            f"router_queued {batcher.queued}\n"
            "# TYPE router_queued_tenants gauge\n"
            f"router_queued_tenants {len(batcher.queues)}\n"
            "# TYPE router_queue_rejections_total counter\n"
            f"router_queue_rejections_total{{reason=\"full\"}} {stats['rejected_full']}\n"
            f"router_queue_rejections_total{{reason=\"tenant\"}} {stats['rejected_tenant']}\n"
            "# TYPE router_queue_timeouts_total counter\n"
            f"router_queue_timeouts_total {stats['timeouts']}\n"
            "# TYPE router_batches_total counter\n"
            f"router_batches_total {stats['batches']}\n"
            "# TYPE router_batched_requests_total counter\n"
            f"router_batched_requests_total {stats['requests']}\n"
            "# TYPE router_forward_passes_total counter\n"
            f"router_forward_passes_total {stats['forward_passes']}\n"
            "# TYPE router_tokens_total counter\n"
            f"router_tokens_total{{kind=\"real\"}} {stats['real_tokens']}\n"
            f"router_tokens_total{{kind=\"padded\"}} {stats['padded_tokens']}\n"
        )

    def _authorized(self, headers):
        if self.token_digest is None:
            return True
        values = [v for k, v in headers if k.lower() == b"authorization"]
        value = values[0] if len(values) == 1 else b""
        provided = value[7:] if value.startswith(b"Bearer ") else b""
        return hmac.compare_digest(hashlib.sha256(provided).digest(), self.token_digest)

    async def _read_json(self, headers, receive):
        header_map = dict(headers)
        if header_map.get(b"content-type", b"").split(b";", 1)[0].strip() != b"application/json":
            raise HttpError(415, "application/json required")
        length = header_map.get(b"content-length", b"0")
        if not length.isdigit():
            raise HttpError(400, "invalid content-length")
        if int(length) > MAX_BODY:
            raise HttpError(413, "body exceeds 8 MiB")
        body = bytearray()
        try:
            async with asyncio.timeout(BODY_READ_TIMEOUT_SECONDS):
                while True:
                    event = await receive()
                    if event["type"] == "http.disconnect":
                        return None
                    body.extend(event.get("body", b""))
                    if len(body) > MAX_BODY:
                        raise HttpError(413, "body exceeds 8 MiB")
                    if not event.get("more_body", False):
                        break
        except TimeoutError:
            raise HttpError(408, "body read timeout") from None
        try:
            return json.loads(body, object_pairs_hook=_object)
        except Exception:
            raise HttpError(422, "invalid request") from None

    async def _infer(self, send, data, receive=None):
        loop = asyncio.get_running_loop()
        model = data.get("model") if isinstance(data, dict) else None
        match = RUNTIME_NAME.match(model) if isinstance(model, str) else None
        tenant = match.group(1) if match else ""
        batcher = self.engine.batcher
        try:
            batcher.admit(tenant)  # per-tenant bounds before any rendering
        except Busy as exc:
            return await respond_error(send, exc.status, str(exc))
        except Exception:
            return await respond_error(send, 500, "inference failed")
        submitted = False

        async def render_and_run():
            nonlocal submitted
            release = await self._render_slot(tenant)
            try:
                work = self.render_pool.submit(self.engine.prepare, data)
            except BaseException:
                release()
                raise
            # The slot is held until the render thread is done, even when the client leaves first:
            # cancelling this await only cancels a render that has not started.
            work.add_done_callback(lambda _: loop.call_soon_threadsafe(release))
            prepared = await asyncio.wrap_future(work, loop=loop)
            started = time.perf_counter()
            submitted = True  # from here the batcher owns the reservation, even if submit fails
            future = self.engine.submit(prepared, admitted=True)
            # Cancelling this await cancels the queued job: the batcher skips a cancelled future.
            return prepared, await asyncio.wrap_future(future), started

        try:
            # The client may leave while waiting for a render slot, during a cold fetch, or while
            # queued: any of these cancels the work, and the reservation is released below.
            prepared, logits, started = await self._unless_disconnected(render_and_run(), receive)
            result = self.engine.finish(prepared, logits, started)
        except ClientGone:
            return  # its queued job is cancelled, so the batcher skips it; nobody to answer
        except InvalidRequest as exc:
            return await respond_error(send, 422, str(exc))
        except HeadUnavailable as exc:
            return await respond_error(send, 503, str(exc))
        except Busy as exc:
            return await respond_error(send, exc.status, str(exc))
        except Exception as exc:
            log.error("inference_failed error=%s", type(exc).__name__)
            return await respond_error(send, 500, "inference failed")
        finally:
            if not submitted:
                batcher.withdraw(tenant)
        await respond_json(send, 200, result)

    @staticmethod
    async def _unless_disconnected(work, receive):
        """``work``'s result, unless the client disconnects first: then ``work`` is cancelled, which
        cancels the queued job (the batcher skips a cancelled future), and ClientGone is raised.
        The body has been read, so the next ASGI message is the disconnect."""
        work = asyncio.ensure_future(work)
        if receive is None:
            return await work

        async def disconnected():
            # One message: the disconnect, or (unexpected after the whole body) anything else,
            # after which there is nothing more to learn from this connection.
            if (await receive())["type"] != "http.disconnect":
                await asyncio.Event().wait()

        watch = asyncio.ensure_future(disconnected())
        try:
            done, _ = await asyncio.wait({work, watch}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            watch.cancel()
        if work in done:
            return work.result()
        work.cancel()
        raise ClientGone()

    async def _render_slot(self, tenant):
        """At most RENDERS_PER_TENANT renders per tenant: one tenant's burst waits here, on the
        event loop, instead of filling the render threads ahead of everyone else. Returns the
        release, to call on the event loop exactly once."""
        slot = self.renders.setdefault(tenant, [asyncio.Semaphore(RENDERS_PER_TENANT), 0])
        slot[1] += 1

        def leave():
            slot[1] -= 1
            if not slot[1]:
                del self.renders[tenant]

        try:
            await slot[0].acquire()
        except BaseException:
            leave()
            raise

        def release():
            slot[0].release()
            leave()

        return release


# --------------------------------------------------------------------------- production loading


def load_backbone(repository, revision, layer, device, dtype_name, cache, require_fast_kernels=True):
    """The pinned backbone cut after decoder layer ``layer``, as the router recipe builds it.

    Qwen3.5 is published as a multimodal checkpoint: the text config keeps its first ``layer``
    decoder layers (and their layer types), the vision tower and LM head are dropped, and the
    final norm is replaced by the identity, so the feature is the raw residual stream after
    layer ``layer`` (Hugging Face ``hidden_states[layer]``) at the last real token. Gated
    DeltaNet layers run on flash-linear-attention's kernels; without them the runtime refuses
    to start unless ``require_fast_kernels`` is off (the torch fallback is many times slower).

    Returns the spec, the tokenizer and ``forward(sequences, width)``: right-padded batches,
    as the recipe encodes them, giving one float32 feature row per sequence on the device."""
    import torch
    from huggingface_hub import snapshot_download
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    path = snapshot_download(repository, revision=revision, cache_dir=cache,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "merges.txt"])
    tokenizer = AutoTokenizer.from_pretrained(path)
    config = AutoConfig.from_pretrained(path)
    text = config.get_text_config()
    if not 0 < layer <= text.num_hidden_layers:
        raise ValueError(f"layer {layer} is outside 1..{text.num_hidden_layers}")
    text.num_hidden_layers = layer
    if getattr(text, "layer_types", None):
        text.layer_types = list(text.layer_types)[:layer]
    # As grad's torch_common.load_text_prefix: the checkpoint's own architecture with the cut
    # config, so weights of layers past the cut are never materialized.
    multimodal = text is not config
    model = getattr(transformers, config.architectures[0]).from_pretrained(
        path, config=config, dtype=getattr(torch, dtype_name),
        attn_implementation={"text_config": "sdpa"} if multimodal else "sdpa")
    lm = model.model.language_model if multimodal else model.model
    lm.norm = torch.nn.Identity()
    lm.config.use_cache = False
    del model
    lm = lm.to(device).eval().requires_grad_(False)
    fast = fast_kernels(lm)
    if fast is False and require_fast_kernels:
        raise RuntimeError("Gated DeltaNet layers would run on the torch fallback: install fla-core")
    hidden = int(text.hidden_size)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    log.info("backbone_loaded repository=%s revision=%s layer=%d fast_kernels=%s", repository, revision, layer, fast)

    @torch.inference_mode()
    def forward(sequences, width):
        ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(sequences), width), dtype=torch.long)
        for row, seq in enumerate(sequences):
            ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[row, : len(seq)] = 1
        ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        states = lm(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        last = torch.tensor([len(seq) - 1 for seq in sequences], device=device)
        # Float32 on the device, as RouterTask.pooled hands features to the head.
        return states[torch.arange(len(sequences), device=device), last].float()

    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import fast_forward  # beside this file: the four changes, and ROUTER_FAST_FORWARD to pick them

    forward = fast_forward.build(lm, pad_id, device) or forward
    forward.sync = (lambda: torch.cuda.synchronize(device)) if str(device).startswith("cuda") else (lambda: None)
    return BackboneSpec(repository, revision, hidden, layer), tokenizer, forward


def fast_kernels(lm):
    """Whether the Gated DeltaNet layers run flash-linear-attention's kernel (None: the model has none).

    Transformers (5.23) selects the implementation once, when its modeling module is imported: the
    module-level ``torch_chunk_gated_delta_rule`` wraps fla's ``chunk_gated_delta_rule`` if fla
    imports, else falls back to the PyTorch path, silently. The choice lives in the wrapper's
    closure (``implementation``), not on the layers, so that is what is checked."""
    import inspect

    if "linear_attention" not in (getattr(lm.config, "layer_types", None) or ()):
        return None
    modeling = sys.modules.get(type(lm).__module__)
    wrapper = getattr(modeling, "torch_chunk_gated_delta_rule", None)
    if wrapper is None:
        return False
    try:
        implementation = inspect.getclosurevars(wrapper).nonlocals.get("implementation")
    except TypeError:
        return False
    return getattr(implementation, "__module__", "").startswith("fla.")


WARMUP = [{"role": "system", "content": "You route requests."}, {"role": "user", "content": "Warm up the backbone."}]


def warmup_shapes(max_batch=MAX_BATCH, max_batch_tokens=MAX_BATCH_TOKENS):
    """Every (rows, width) class a pass can have, so no request waits for a kernel to compile
    or autotune: power-of-two row counts at power-of-two widths within the batch budget, and
    each long width alone (and in pairs within the budget)."""
    shapes, rows = [], 1
    while rows <= max_batch:
        width = PAD_MULTIPLE
        while width <= LONG_WIDTH and rows * width <= max(max_batch_tokens, FILL_ROWS_TOKENS):
            shapes.append((rows, width))
            width *= 2
        rows *= 2
    for width in range(LONG_WIDTH + LONG_MULTIPLE, MAX_TOKENS + 1, LONG_MULTIPLE):
        shapes.append((1, width))
        if 2 * width <= max_batch_tokens:
            shapes.append((2, width))
    return shapes


def warm(tokenizer, forward, backbone, template_revision="qwen3.5@1", shapes=None,
         max_batch=MAX_BATCH, max_batch_tokens=MAX_BATCH_TOKENS):
    """Forward passes over every shape class traffic can bring (compiled kernels are cached on
    disk, so this is slow only on a fresh host), and a finite feature for a real prompt."""
    import torch

    cfg = {"template_revision": template_revision, "thinking": "auto", "max_seq_len": 512}
    ids = prompt_ids(tokenizer, cfg, WARMUP)
    started = time.monotonic()
    shapes = shapes or warmup_shapes(max_batch, max_batch_tokens)
    if hasattr(forward, "graph_count"):  # a graph is per exact shape: capture every class before serving
        import fast_forward

        shapes = fast_forward.graph_classes(shapes, max_batch, max_batch_tokens, PAD_MULTIPLE, LONG_WIDTH,
                                            FILL_ROWS_TOKENS)
    for count, width in shapes:
        forward([(ids * (width // len(ids) + 1))[:width]] * count, width)
    features = forward([ids], padded_width(len(ids)))[0]
    if tuple(features.shape) != (backbone.hidden_size,) or not bool(torch.isfinite(features).all()):
        raise RuntimeError("backbone warmup produced invalid features")
    log.info("backbone_warm seconds=%.1f", time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--backbone", help="Hugging Face repository of the frozen backbone")
    parser.add_argument("--backbone-revision")
    parser.add_argument("--layer", type=int, help="decoder layers to run; the feature is the residual after them")
    parser.add_argument("--backbone-file", type=Path,
                        help="JSON {repository, revision, layer}: the bundle's pinned backbone (instead of the flags)")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument("--allow-slow-kernels", action="store_true",
                        help="Start without flash-linear-attention (CPU tests only)")
    parser.add_argument("--max-active", type=int, default=MAX_ACTIVE)
    parser.add_argument("--max-batch", type=int, default=MAX_BATCH)
    parser.add_argument("--max-batch-tokens", type=int, default=MAX_BATCH_TOKENS)
    parser.add_argument("--max-queued", type=int, default=MAX_QUEUED)
    parser.add_argument("--max-queued-per-tenant", type=int, default=MAX_QUEUED_PER_TENANT)
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--local-bundles", type=Path,
                        help="Test only: read <dir>/<version UUID>/ instead of fetching grants")
    args = parser.parse_args()
    if args.backbone_file:
        pinned = json.loads(args.backbone_file.read_text())
        args.backbone, args.backbone_revision, args.layer = pinned["repository"], pinned["revision"], pinned["layer"]
    if (not args.backbone or not re.fullmatch(r"[0-9a-f]{40}", args.backbone_revision or "")
            or type(args.layer) is not int or args.layer < 1):
        parser.error("pass --backbone, a 40-hex --backbone-revision and --layer, or --backbone-file")
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    token = read_token(args.token_file) if args.token_file else None
    cache = os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))
    backbone, tokenizer, forward = load_backbone(args.backbone, args.backbone_revision, args.layer, args.device,
                                                 args.dtype, cache, require_fast_kernels=not args.allow_slow_kernels)
    if args.local_bundles:
        fetch = local_fetcher(args.local_bundles)
    else:
        hosts = frozenset(h for h in os.environ.get("LORA_DOWNLOAD_HOSTS", "").split(",") if h)
        # The host agent makes only the allocation's lora/ directory writable by the runtime user.
        bundle_dir = args.bundle_dir or Path(os.environ.get("GRADIATED_RUNTIME_DIR", ".")) / "lora" / "router-1"
        fetch = bundle_fetcher(os.environ["GRADIATED_API_BASE_URL"], bundle_dir, hosts, adapter_format="router_bundle",
                               payload=HEAD_FILES, max_bytes=MAX_BUNDLE_BYTES, deadline_seconds=BUNDLE_FETCH_SECONDS)
    warm(tokenizer, forward, backbone, max_batch=args.max_batch, max_batch_tokens=args.max_batch_tokens)
    heads = router_heads(fetch, backbone, args.device)
    engine = Engine(tokenizer, forward, heads, max_batch=args.max_batch,
                    max_batch_tokens=args.max_batch_tokens, max_queued=args.max_queued,
                    max_queued_per_tenant=args.max_queued_per_tenant)
    import uvicorn

    uvicorn.run(App(engine, token, max_active=args.max_active), host=args.host, port=args.port, workers=1,
                limit_concurrency=args.max_active + 64, timeout_keep_alive=5, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
