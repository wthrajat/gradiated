# Router runtime

Native SystemOne serving for routers trained with grad's router recipe
(`router_bundle`). One process per GPU holds one frozen backbone: Qwen3.5-2B cut
after decoder layer L (`bundles/router-1/backbone.json`, L = 12, 2,048 wide).
Each published router version adds only its MLP head (about 2 MB) and config,
loaded on first use. Requests from every router and every customer share the
backbone through one micro-batcher. The design is
[docs/ROUTER_SERVING.md](../../../../docs/ROUTER_SERVING.md). The rollout, and what
each step restarts, is in [docs/ROUTER_ROLLOUT.md](../../../../docs/ROUTER_ROLLOUT.md).

## Request

The gateway sends `POST /v1/systemone` with `model` set to the version's runtime
name, `<workspace UUID>/<version UUID>`:

- `state` is the chat `messages` array as the developer will send it to their
  LLM. Trailing assistant turns are dropped, as the recipe does. OpenAI's
  `developer` role is rendered as `system`, as grad's trace import maps it. Only text
  content is accepted: string content, or `{"type": "text"}` parts.
- `questions` holds exactly one `choice` question. Its option names are candidate
  models and must be a subset of the bundle's trained `candidates`; an unknown
  option is `422` naming the trained ones. Instructions and option descriptions
  are ignored.

The base name `gradiated/router-1` answers only the worker's replica
verification. The gateway forwards it only as a targeted request from the platform's
verification workspace. Its state's JSON runs through the shared backbone, and the
answer is the first offered option if the features are finite (`CanaryHead`). It
checks liveness and is not a routing decision.

The answer is `{type: "choice", choice, confidence, probabilities}` from grad's
`RouterPolicy.decide` with the bundle's `router_config.json`. `probabilities`
are independent calibrated success probabilities and do not sum to one.
`confidence` is the chosen candidate's. A subset restricts the policy as the
design describes. Usage counts the tokens forwarded; there is no cache and no
output.

## Training parity

- **Rendering:** grad's renderer (`grad_trainer.templates`) and policy
  (`grad.router`) are vendored under `vendor/` at the grad commit in
  `source.json`, verified by SHA-256 (`python vendor.py`). Refresh them with
  `python vendor.py --update <grad commit>`.
- **Tokens:** `fixtures/render_parity.json` holds the rendered text and token IDs
  that the recipe's own `RouterTask._encode` produced (`make_parity_fixture.py`).
  The tests check that the runtime renders the same text. With
  `ROUTER_TOKENIZER` set to that tokenizer they also check the token IDs.
- **Policy:** `vendor/router_policy.json` holds grad's shared policy cases, which
  grad's Python and TypeScript `RouterPolicy` and the recipe also pass.
- **Features:** the backbone loads like grad's `load_text_prefix`. The
  checkpoint's own architecture (`Qwen3_5ForConditionalGeneration`) is loaded with its
  text config cut to the first L layers and their `layer_types`, so later layers are
  never materialized. Only the language model is kept, with its final norm replaced by
  the identity, in BF16 with SDPA. The feature is the raw residual stream after layer L
  (Hugging Face `hidden_states[L]`) at the last real token of a right-padded batch, as
  the recipe encodes it. Gated DeltaNet layers run on flash-linear-attention
  (`fla-core`); without it the runtime refuses to start. Features stay on the GPU in
  float32, as `RouterTask.pooled` hands them to the head.
- **Feature fixture:** `fixtures/feature_parity.json` holds features that grad's
  encoder computed on an H100. `test_gpu_parity.py` checks the runtime's own, alone and
  in mixed batches, against them. bf16 batch shapes differ slightly, so the check has a
  tolerance: measured 0.015 relative L2, within grad's own 0.016 between batched and
  alone.
- **Head fixture:** `fixtures/head_parity.json` holds a head that the recipe's own
  `MLPHead` fitted and exported, plus the trainer's logits.
  - On the trainer's features, the runtime reproduces them: `HeadParityTests` checks
    fp32 tolerance on the CPU, and on an H100 they are bit-exact.
  - End to end from the runtime's own backbone (`test_gpu_parity.py`), logits differ
    by at most 0.006 and success probabilities by at most 0.0015.

## Bundles and heads

The runtime accepts a bundle only if it is a `frozen_head` router trained on the
runtime's exact backbone repository and revision, with:

- the same `layer` (a bundle without one read the full-depth model and is refused);
- last-token pooling, left truncation and the same `hidden_size`;
- `max_seq_len` of at most 32,768;
- a template the vendored renderer knows;
- `format_version` 3, which mirrors `decision_bundle` v3:
  - `serving_revision` must equal the runtime's revision; it serves the training
    weights, bf16;
  - `render_sha256` must equal the runtime's own hash of grad's `RENDER_PROBE`
    (`service.render_sha256`), rendered with the bundle's template and thinking
    settings. `RENDER_PROBE` is read from the vendored recipe;
- the recipe's MLP head: `head: {kind: "mlp", hidden: H, activation: "gelu_erf",
layer_norm_eps: 1e-5}`, with H at most 1,024. `router_head.safetensors` must hold
  exactly `norm.weight` and `norm.bias` [2048], `fc1.weight` [H, 2048], `fc1.bias` [H],
  `fc2.weight` [C, H] and `fc2.bias` [C]: finite F32, at most 12 MiB. It runs as
  `LayerNorm → Linear → GELU → Linear` with torch's defaults (eps 1e-5, exact GELU),
  in eval mode, so the training dropout is off.

The bundle's candidates and fallback must also match the version's published adapter. Anything else is a `503` for that version only. A failed load is remembered for 30 seconds, so the version answers `503` at once instead of being fetched again; requests wait at most 5 seconds for another request's load of the same version.

Bundles are fetched, verified, cached and kept in the byte-bounded LRU by the shared
`lora/head_bundles.py`, the same code the linden-1 runtime uses for `decision_bundle`
heads. The validation follows the same checklist as the decision bundle's:

- the repository and pinned revision, which is also the serving revision since routers
  run the bf16 checkpoint, plus `layer`;
- the render identity: `template_revision` and the hash-pinned vendored renderer;
- the exact tensor set and shapes, finite F32;
- positive, finite temperatures.

Qualification uses the same probe contract. Bundles come through the adapter grant path. The runtime asks
`GRADIATED_API_BASE_URL` for a grant for the version and downloads from a
`LORA_DOWNLOAD_HOSTS` host. It then verifies the archive's size and SHA-256 and
every file against `manifest.json` (`lora/artifacts.py`), and caches the files
under `${GRADIATED_RUNTIME_DIR}/lora/router-1/<version UUID>-<sha256>`, the directory the host agent makes writable for the runtime user (the archive itself is deleted; at most 2,048 versions stay on disk, least recently used out). Heads stay in an LRU bounded at 512 MiB, and each
version loads once per process.

## Many customers on one backbone

Heads are about 2 MB, so one GPU serves every published router version.

- **Admission:** up to 256 requests are in flight per process. More are `429` with
  `Retry-After: 1`.
- **Rendering:** requests render and tokenize on 8 threads, at most 2 at a time per
  tenant, then wait for the GPU without holding a thread.
- **Micro-batching:** one GPU thread runs the backbone. Whenever it is free, it takes
  what is queued and runs it in one batch, so a lone request never waits for company.
  A batch holds at most 64 requests and 8,192 padded tokens; a longer prompt runs
  alone. On an H100 the backbone saturates at about 180k tokens/s from about 4k tokens
  per pass, so bigger batches only add latency. The batch is cut into forward passes
  of similar length (sorted, with each pass at most twice the cost of running its
  prompts alone).
- **Heads:** after each pass, each router version's head runs once over its rows, on
  the GPU. Measured on an H100: 0.10 ms for one row, 0.14 ms for 64 rows of one head,
  and 5.8 ms for 64 different routers in one batch. A head that fails fails only its
  own requests.
- **Head cache:** heads stay resident in GPU memory in an LRU bounded at 4 GiB, about
  2,000 routers at 2.0 MiB each. An evicted head reloads from its verified bundle on
  disk (2,048 kept). Each version loads once at a time, and a failed load is
  remembered for 30 seconds.
- **Bounded shapes:** flash-linear-attention autotunes some kernels per batch size
  (about 0.7 s on an H100), and compiles again for some long widths (about 9 s). So a
  pass only ever has a shape the warmup ran:
  - power-of-two rows: a short pass is filled up to one with copies of a row, and a
    long one is cut into power-of-two runs;
  - widths in multiples of 64 tokens up to 4,096, and of 1,024 above.

  The warmup runs every such class before `/health` turns ready. On a fresh host it
  takes about 2 minutes; after that, Triton's disk cache makes it about 8 seconds. On
  an H100, 200 random batches after warmup (prompts up to 32k tokens) showed no
  compile stall.

- **Fairness:** a batch is filled by start-time fair queueing over tenants
  (workspaces), weighted by tokens. The waiting tenant with the fewest tokens served
  goes next, and a tenant that was idle joins at the least-served waiting tenant's
  count, so it banks no credit. A tenant flooding the runtime gets its share of each
  batch, not all of it.
- **Bounds:** at most 192 requests are admitted and not yet on the GPU (rendering or
  queued), and at most 48 per tenant (`429`). The bounds are checked before rendering,
  so a flood costs little more than parsing its request. A request that waited 2
  seconds for the GPU is `503`. A client that goes away is dropped from the queue.
- **GPU errors:** an error in a forward pass fails that batch and everything queued,
  and health fails until restart.

## Admission and health

- The body limit is 8 MiB, with a 15-second body deadline.
- Optional bearer authentication applies to all routes, and the server binds to
  loopback.
- `/health` turns ready after the backbone loads and the warmup runs.
  A GPU error fails health until restart.
- `/metrics` reports:
  - active requests, busy rejections, cached heads and their bytes, head loads and
    head load failures;
  - queued requests and tenants, queue rejections by reason, queue timeouts;
  - batches, batched requests, forward passes, and real vs padded tokens.
- `POST /internal/adapters/probe` follows the adapter loader's qualification
  contract: given `{name: <version UUID>, workspace_id}`, it loads the head and
  answers a canary over every candidate. Success returns `{ready: true}`; a bundle
  this runtime cannot serve returns `422 invalid_adapter`, and an unreachable one
  `503 adapter_unavailable`.

## Running

Start through `bundles/router-1/entrypoint` with the fleet-assigned GPU,
`GRADIATED_RUNTIME_ROOT`, `RUNTIME_PORT`, `GRADIATED_API_BASE_URL` and
`LORA_DOWNLOAD_HOSTS`. The backbone is pinned in the bundle's `backbone.json`
(repository, revision and layer). It must match the API's `GRAD_ROUTER_BACKBONES`,
for example
`{"qwen/qwen3.5-2b": {"model_id": "gradiated/router-1", "repository": "Qwen/Qwen3.5-2B", "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc", "layer": 12}}`.
Publishing refuses a router trained at another layer. Locally, without the grant path:

```sh
python service.py --port 8019 --backbone-file ../../bundles/router-1/backbone.json \
  --local-bundles ./bundles   # ./bundles/<version UUID>/router_config.json, router_head.safetensors
```

On a CPU, add `--device cpu --dtype float32 --allow-slow-kernels`.

## Tests

```sh
PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python 3.12 \
  --with fastapi --with httpx --with pytest --with numpy \
  python -m pytest -p no:cacheprovider product/inference/runtimes/router -q
```

CI runs these without torch. They cover:

- request validation, rendering parity and the vendored policy;
- the head cache and HTTP;
- the micro-batcher: fairness, bounds, timeouts, cancellation, length cuts, heads
  per router version, and failure;
- the verification canary.

Head loading (against a hand-written reference MLP) and token-ID parity run where
torch and the tokenizer are installed.
Feature parity and the benchmark need a GPU; see `test_gpu_parity.py`.

## Measured (one H100, bf16, HTTP end to end)

64 router versions across 16 workspaces, with MLP heads:

| Prompt      | Concurrency | p50    | p99    | Requests/s                       |
| ----------- | ----------- | ------ | ------ | -------------------------------- |
| 1.2k tokens | 1           | 24 ms  | 57 ms  | 40                               |
| 1.2k tokens | 8           | 78 ms  | 115 ms | 99                               |
| 1.2k tokens | 32          | 257 ms | 860 ms | 101                              |
| 1.2k tokens | 128         | 1.2 s  | 2.0 s  | 101 (2% `503` after waiting 2 s) |
| 4.9k tokens | 1           | 48 ms  | 50 ms  | 20                               |
| 4.9k tokens | 8           | 109 ms | 1.0 s  | 29                               |
| 4.9k tokens | 32          | 0.94 s | 2.0 s  | 29                               |

- **Backbone forward alone, single prompt:** 16.6 ms at 1k tokens, 23 ms at 4k,
  45 ms at 8k.
- **Fairness:** one workspace floods with 128 concurrent 4.9k prompts. Another
  workspace's 1.2k prompts go from p50 27 ms alone to p50 92 ms during the flood
  (p99 1.1 s, 40 samples). The flood is refused (`429`) beyond its 48 places.

`bench/` regenerates these numbers (2026-12-03, Nebius `gpu-h100-sxm`).

## Faster forward

`fast_forward.py` makes the backbone forward faster without changing its
features. It's on by default on a CUDA device. `ROUTER_FAST_FORWARD=off` keeps
the stock forward, and a comma list such as `nomask,lastlayer` turns on only
some of the four changes:

- **nomask:** no padding mask, so attention takes its flash path. Padding comes
  after the last real token and every layer is causal, so real tokens never see it.
- **lastlayer:** the last layer runs its query, attention and MLP for the last
  token only, the one position the feature reads.
- **fusedconv:** the Gated DeltaNet short convolution runs as one CUDA kernel
  (`gdn_conv.py`) with PyTorch's exact arithmetic, instead of a chain of copies
  and a generic kernel.
- **graphs:** one CUDA graph per batch shape up to 8,192 padded tokens, captured
  during warmup, so Python launches one graph instead of every kernel.

Measured with `bench/forward_bench.py` on Modal, in this bundle as the Dockerfile builds it, with
the entrypoint's settings and the rollout allocation (8 CPUs, 48 GiB). Median across fresh
machines; "stock" is `ROUTER_FAST_FORWARD=off` and main, three runs per machine:

| Prompts x tokens | B300 (3 hosts)          | H100 (2 hosts)          |
| ---------------- | ----------------------- | ----------------------- |
| 1 x 128          | 13.1 -> 2.1 ms (6.1x)   | 13.4 -> 2.4 ms (5.6x)   |
| 1 x 1024         | 13.1 -> 3.8 ms (3.5x)   | 13.2 -> 5.0 ms (2.6x)   |
| 8 x 1024         | 28.1 -> 18.5 ms (1.5x)  | 48.5 -> 33.4 ms (1.5x)  |
| 16 x 4096        | 216 -> 148 ms (1.5x)    | 371 -> 260 ms (1.4x)    |

- `test_gpu_parity.py` passes 4/4 on H100. On B300 its three feature checks pass; its batched
  check can hit the 2 s queue limit there, for the stock forward too.
- `bench/shape_check.py` finds no slow pass after warm(); warm() takes 23-28 s longer, because it
  captures a graph for every batch shape.
- Under load (http_bench's client, 1.2k-token prompts), peak requests/s go from about 120 to about
  200 on B300 and from about 107 to about 167 on H100, and p99 at 16 in flight stays under 300 ms.

Every run, the method and the harness are in
[router-bench](https://github.com/wthrajat/router-bench). Write-up:
[making gradiated's router faster](https://www.wthrajat.com/blogs/router-1/).
