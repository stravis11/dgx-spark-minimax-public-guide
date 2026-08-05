# Deploy MiniMax M3 on Two NVIDIA DGX Spark Nodes

A practical guide for serving `Sebesky/MiniMax-M3-W4A16-GPTQ` across two
NVIDIA DGX Spark (GB10) systems with an OpenAI-compatible vLLM endpoint.

This is an experimental, community-supported deployment. It uses the tested
MiniMax M3 branch of `spark-vllm-docker`, not the older MiniMax M2.7 recipe or
a stock stable vLLM image.

## What this deploys

- Two DGX Spark nodes, one GB10 GPU and 128 GB unified memory per node
- MiniMax M3 W4A16 GPTQ at tensor parallelism 2
- Text inference with MiniMax M3 reasoning and tool-call parsing
- One OpenAI-compatible API on the head node, port `8000`
- A choice of three KV-cache/attention configurations

Recommended starting configuration:

- Model: `Sebesky/MiniMax-M3-W4A16-GPTQ`
- Recipe: `minimax-m3-w4a16-gptq-kvarn`
- Context: 131,072 tokens
- Thinking mode: enabled

> **Scope:** The deployment package is validated for text serving. MiniMax M3
> is natively multimodal, but vision is not enabled or validated in this
> two-Spark configuration and would substantially reduce available text
> context.

## Why a special M3 package is required

MiniMax M3 has roughly 428 billion total parameters. The official BF16 model
and standard deployment recipes target much larger GPU systems. Two DGX Spark
nodes need a 4-bit weight checkpoint and GB10-specific runtime work to fit the
model plus its KV cache.

The deployment used here provides:

- A calibrated W4A16 GPTQ checkpoint
- A pinned vLLM build with MiniMax M3 support
- GB10/SM121 attention and KV-cache integrations
- MiniMax M3 reasoning-parser and tool-parser fixes
- Optional EAGLE3 speculative decoding
- Multi-node launch and model-copy tooling

Upstream references:

- [MiniMax M3 official repository](https://github.com/MiniMax-AI/MiniMax-M3)
- [Official vLLM MiniMax M3 recipe](https://recipes.vllm.ai/MiniMaxAI/MiniMax-M3)
- [Two-DGX-Spark deployment branch](https://github.com/a3refaat/spark-vllm-docker/tree/minimax-m3-4bit-w4a16)
- [Model checkpoint](https://huggingface.co/Sebesky/MiniMax-M3-W4A16-GPTQ)

## Architecture

- **Head node**: API server, launcher, model build, and one TP shard
- **Worker node**: second TP shard
- **Direct ConnectX/RoCE link**: NCCL traffic and model distribution
- **Clients**: connect only to the head node

The worker is not a second API endpoint.

## Prerequisites

On both nodes:

- NVIDIA DGX Spark with current system software
- Docker and the NVIDIA container runtime
- A working high-speed ConnectX/RoCE link between the nodes
- At least 250 GB of free NVMe storage per node
- Internet access for the initial image build and model downloads

From the head node:

- Passwordless SSH to the worker
- A Hugging Face account and token with access to the model repositories
- `git`, `curl`, and standard Linux administration tools

Validate SSH before doing anything else:

```bash
ssh <worker-user>@<worker-ip> "hostname && whoami"
```

If this prompts for a password or fails, fix SSH first.

## 1. Clone the tested MiniMax M3 branch

Run on the head node:

```bash
git clone --branch minimax-m3-4bit-w4a16 \
  https://github.com/a3refaat/spark-vllm-docker.git
cd spark-vllm-docker
```

Do not use the default branch from `eugr/spark-vllm-docker` for these exact
commands. At the time of writing, the M3 package, recipes, mods, and
`build-deploy.sh` live on the branch above.

## 2. Configure the two-node cluster

The easiest path is the included discovery helper:

```bash
./autodiscover.sh
```

Review the generated `.env`. It should identify:

- the head-node ConnectX IP
- the worker-node ConnectX IP
- the worker in `PEER_NODES` and/or `COPY_HOSTS`
- the correct Ethernet/RDMA interfaces

If discovery does not produce the right addresses, follow the deployment
repo's [networking guide](https://github.com/a3refaat/spark-vllm-docker/blob/minimax-m3-4bit-w4a16/docs/NETWORKING.md)
and correct `.env` before continuing.

Confirm the direct path from the head:

```bash
ping -c 3 <worker-ip>
ssh <worker-user>@<worker-ip> "ip address"
```

## 3. Export the Hugging Face token

On the head node:

```bash
export HF_TOKEN="<your-hugging-face-token>"
```

Do not commit this token to `.env`, a recipe, or Git.

## 4. Build and distribute the M3 image

From the repository root on the head node:

```bash
./build-deploy.sh -c <worker-ip>
```

This builds the pinned M3 runtime and the GB10-specific b12x layer, then copies
the resulting image to the worker. A cold source build can take one to two
hours; subsequent builds are faster because the build cache is reused.

Verify the image on both nodes:

```bash
docker images | grep minimax-m3
ssh <worker-user>@<worker-ip> "docker images | grep minimax-m3"
```

## 5. Download and copy the model

Download the model once on the head, then copy it over the direct link:

```bash
./hf-download.sh Sebesky/MiniMax-M3-W4A16-GPTQ \
  -c <worker-ip> --copy-parallel
```

The two b12x recipes also require the validated EAGLE3 drafter:

```bash
./hf-download.sh Sebesky/MiniMax-M3-EAGLE3-RTN-INT4 \
  -c <worker-ip> --copy-parallel
```

The serving containers run offline, so the drafter must already exist in the
host Hugging Face cache on both nodes before a b12x launch.

## 6. Prepare both nodes before launch

MiniMax M3 runs close to the unified-memory limit. Drop filesystem page caches
on **both nodes before** launching:

```bash
sync
echo 3 | sudo tee /proc/sys/vm/drop_caches
```

Run the same command on the worker, or invoke it from the head:

```bash
ssh <worker-user>@<worker-ip> \
  'sync && echo 3 | sudo tee /proc/sys/vm/drop_caches'
```

Never drop caches during or after model loading. Doing so can cause severe
memory thrashing and may require a power cycle.

## 7. Choose and launch a recipe

### Recommended first run: KVarN

KVarN provides the densest KV cache and avoids downloading or loading the
EAGLE3 drafter:

```bash
./run-recipe.sh --no-ray \
  -d recipes/minimax-m3-w4a16-gptq-kvarn.yaml
```

### Faster decode: b12x with FP8 KV and EAGLE3

```bash
./run-recipe.sh --no-ray \
  -d recipes/minimax-m3-w4a16-gptq-b12x-fp8-eagle3.yaml
```

### Longer b12x context: NVFP4 KV and EAGLE3

```bash
./run-recipe.sh --no-ray \
  -d recipes/minimax-m3-w4a16-gptq-b12x-nvfp4-eagle3.yaml
```

The recipes use vLLM's multiprocessing distributed backend across the two
nodes. Do not add Ray unless you are deliberately developing a different
topology.

Wait several minutes for model loading, kernel compilation, and warmup.

## 8. Verify health and model registration

On the head node:

```bash
curl --fail http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
```

Expected model ID:

```text
Sebesky/MiniMax-M3-W4A16-GPTQ
```

If `/health` is not ready, inspect the head and worker container logs before
retrying. Model loading and first-time kernel compilation are not instant.

## 9. Test the OpenAI-compatible endpoint

```bash
curl http://<head-reachable-ip>:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
    "model": "Sebesky/MiniMax-M3-W4A16-GPTQ",
    "messages": [
      {"role": "user", "content": "Reply with exactly: hello_ok"}
    ],
    "temperature": 1.0,
    "top_p": 0.95,
    "max_tokens": 64,
    "chat_template_kwargs": {"thinking_mode": "enabled"}
  }'
```

MiniMax recommends `temperature=1.0` and `top_p=0.95`.

### Thinking modes

M3 supports these per-request values in `chat_template_kwargs`:

- `enabled`: reasons before every response; recommended for agents and tools
- `adaptive`: lets the model choose whether to reason
- `disabled`: lowest-latency direct responses

For multi-turn tool use, explicitly choose `enabled` so reasoning remains
consistent after tool results.

## Client configuration

For OpenCode, OpenClaw, or another OpenAI-compatible client:

- Provider: OpenAI-compatible
- Base URL: `http://<head-reachable-ip>:8000/v1`
- API key: any non-empty value, unless you add real authentication
- Model: `Sebesky/MiniMax-M3-W4A16-GPTQ`

Only expose port `8000` to networks you trust. This setup does not configure
TLS, authentication, or a public reverse proxy.

## Switching recipes

Stop the running cluster before launching another recipe:

```bash
./launch-cluster.sh stop
```

Each recipe applies a different mod stack to a fresh container. Stacking b12x
and KVarN modifications in the same running container is unsupported.

## Safe tuning

Start with the recipe defaults. The most useful overrides are:

```bash
./run-recipe.sh --no-ray \
  --max-model-len 131072 \
  --gpu-mem 0.93 \
  -d recipes/minimax-m3-w4a16-gptq-kvarn.yaml
```

- Keep GPU memory utilization at `0.93` for initial validation.
- Reduce `max_model_len` if startup reports insufficient KV-cache capacity.
- Raising `max_num_batched_tokens` can improve prefill throughput but consumes
  memory that would otherwise hold KV cache.
- Do not override the profiled GPU-block count upward.
- `--block-size 128` is mandatory for MiniMax M3 sparse attention.

The configured context ceiling is not the same as cold-prompt latency. Very
large uncached prompts can take minutes to prefill on GB10 memory bandwidth;
prefix-cache hits can return much faster.

## Troubleshooting

### Startup fails a memory check

1. Stop the cluster.
2. Remove stale containers and shared-memory segments.
3. Drop page caches on both nodes.
4. Retry with `--gpu-mem 0.93` and a smaller context.

Cleanup after a failed launch:

```bash
docker rm -f vllm_node 2>/dev/null || true
sudo find /dev/shm -name 'psm_*' -delete
```

Run cleanup on the worker too. Only delete `psm_*` segments after the failed
containers are stopped; never do this to a live server.

### A node becomes unresponsive during loading

This usually indicates unified-memory overcommit and NVMe-backed page
thrashing. Do not increase profiled block counts or memory utilization. After
recovery, clean stale containers, drop caches before launch, and reduce the
context ceiling.

### The b12x recipe cannot find the draft model

Prefetch the exact validated drafter on both nodes:

```text
Sebesky/MiniMax-M3-EAGLE3-RTN-INT4
```

Do not substitute a BF16 or slim/shared-embedding drafter.

### Tool calls or reasoning are malformed

Confirm the active recipe includes:

```text
--tool-call-parser minimax_m3
--reasoning-parser minimax_m3
--enable-auto-tool-choice
```

Also verify the client is not applying an incompatible chat template.

### The client reaches an old model

Check the client's base URL and model ID, then restart the client integration.
The correct API is on the head node only.

## Validation checklist

- Passwordless SSH works from head to worker
- The ConnectX/RoCE path is selected in `.env`
- The M3 image exists on both nodes
- The target model exists in both Hugging Face caches
- The EAGLE3 drafter exists on both nodes when using b12x
- Page caches were dropped before launch on both nodes
- `/health` returns HTTP 200 on the head
- `/v1/models` reports `Sebesky/MiniMax-M3-W4A16-GPTQ`
- A chat completion succeeds with `thinking_mode=enabled`
- Clients use the head-node URL only

## Important caveats

- This is experimental community software, not an NVIDIA or MiniMax-supported
  reference architecture.
- The model, runtime, recipes, and patches evolve quickly. Pin known-working
  revisions before using this in production.
- The default deployment is text-only.
- It runs close to the two-node memory limit; background workloads can make a
  previously successful configuration fail to start.
- Add authentication, firewall rules, and TLS before exposing the endpoint
  outside a trusted LAN.

## Legacy MiniMax M2.7 guide

This repository originally documented `cyankiwi/MiniMax-M2.7-AWQ-4bit` with
the TF5 `spark-vllm-docker` path. That version remains available in the Git
history at commit [`20e95a2`](https://github.com/stravis11/dgx-spark-minimax-public-guide/tree/20e95a2).
