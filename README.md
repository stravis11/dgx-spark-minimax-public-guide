# Deploy MiniMax M2.7 AWQ on a 2-Node DGX Spark Cluster

A practical guide for deploying `cyankiwi/MiniMax-M2.7-AWQ-4bit` on a dual-node NVIDIA DGX Spark cluster with `eugr/spark-vllm-docker`, exposing a single OpenAI-compatible endpoint from the head node.

This guide is aimed at engineers and IT practitioners who are comfortable with Linux, Docker, SSH, and basic network troubleshooting.

## Overview

This setup uses:

- **2 DGX Spark nodes**
- **`eugr/spark-vllm-docker`** for Spark-aware clustered serving
- **vLLM** with Ray distributed execution
- **Tensor parallelism across both nodes**
- **OpenAI-compatible API serving on the head node**

Recommended model:

- `cyankiwi/MiniMax-M2.7-AWQ-4bit`

## High-level architecture

- **Head node**
  - API endpoint
  - Ray head
  - vLLM server process
- **Worker node**
  - Ray worker
  - distributed model worker
- **Clients**
  - connect only to the **head node**

The worker node is not a client-facing API endpoint.

---

## Prerequisites

Before starting, confirm the following on both machines:

- Docker is installed and functioning
- The two nodes can reach each other over the high-speed direct interconnect
- Passwordless SSH works from the head node to the worker node
- You know the correct:
  - head-node direct-link IP
  - worker-node direct-link IP
  - SSH username used from head -> worker
  - bootstrap TCP interface name
  - RDMA/RoCE interface names for NCCL

Test SSH first from the head node:

```bash
ssh <worker-user>@<worker-direct-ip> "hostname && whoami"
```

If that command does not work cleanly, fix SSH before continuing.

---

## Step 1: Clone the Spark deployment repo

On the head node:

```bash
git clone https://github.com/eugr/spark-vllm-docker.git
cd spark-vllm-docker
```

---

## Step 2: Create the cluster environment file

Create a `.env` file in the repo root.

Example:

```env
CLUSTER_NODES=<head-direct-ip>,<worker-direct-ip>
COPY_HOSTS=<worker-direct-ip>
LOCAL_IP=<head-direct-ip>
MASTER_PORT=29501
ETH_IF=<tcp-bootstrap-interface>
IB_IF=<rdma-or-roce-interface-list>
CONTAINER_NCCL_SOCKET_IFNAME=<tcp-bootstrap-interface>
CONTAINER_NCCL_IB_HCA=<rdma-or-roce-interface-list>
CONTAINER_NCCL_IB_DISABLE=0
CONTAINER_NCCL_IGNORE_CPU_AFFINITY=1
CONTAINER_OMP_NUM_THREADS=8
```

### Notes

- `CLUSTER_NODES` should list the head node first
- `COPY_HOSTS` should typically be the worker node
- `ETH_IF` is the TCP bootstrap/control interface
- `IB_IF` is the RDMA/RoCE device list for NCCL
- Interface names vary by system, so verify them on your hardware

---

## Step 3: Create a MiniMax recipe

Create `recipes/minimax-m2.7-awq.yaml` with the following content:

```yaml
recipe_version: "1"
name: MiniMax-M2.7-AWQ
description: vLLM serving MiniMax-M2.7-AWQ with Ray distributed backend

model: cyankiwi/MiniMax-M2.7-AWQ-4bit
container: vllm-node-tf5
cluster_only: true
mods: []

defaults:
  port: 8000
  host: 0.0.0.0
  tensor_parallel: 2
  gpu_memory_utilization: 0.85
  max_model_len: 196608

env: {}

command: |
  vllm serve cyankiwi/MiniMax-M2.7-AWQ-4bit \
      --trust-remote-code \
      --port {port} \
      --host {host} \
      --gpu-memory-utilization {gpu_memory_utilization} \
      -tp {tensor_parallel} \
      --distributed-executor-backend ray \
      --max-model-len {max_model_len} \
      --load-format fastsafetensors \
      --enable-auto-tool-choice \
      --tool-call-parser minimax_m2 \
      --reasoning-parser minimax_m2_append_think
```

### Important

If you build the TF5 image, the recipe must use:

```yaml
container: vllm-node-tf5
```

If the recipe points to `vllm-node`, launch may fail because the expected image name does not exist.

---

## Step 4: Build and copy the image

From the head node:

```bash
./build-and-copy.sh --tf5 -u <ssh-user> -c
```

Depending on repo revision, you may need to specify the copy target explicitly:

```bash
./build-and-copy.sh --tf5 -u <ssh-user> -c <worker-direct-ip>
```

### Why `--tf5`

This path is the working one for this deployment because:

- it uses the TF5 / Transformers 5 stack needed for the MiniMax setup
- it avoids the more failure-prone local rebuild flow
- it produces the `vllm-node-tf5` image used by the recipe

Verify the image exists on both nodes:

```bash
docker images | grep vllm-node-tf5
```

---

## Step 5: Clean up old test containers

If you previously experimented with other vLLM images or earlier layouts, remove them before launch.

On the head node:

```bash
docker stop vllm-head vllm_node 2>/dev/null || true
docker rm vllm-head vllm_node 2>/dev/null || true
```

On the worker node:

```bash
docker stop vllm-worker vllm_node 2>/dev/null || true
docker rm vllm-worker vllm_node 2>/dev/null || true
```

---

## Step 6: Launch the model

From the head node:

```bash
./run-recipe.sh minimax-m2.7-awq --config .env
```

What should happen:

- head container starts
- worker container starts
- Ray head and worker join
- the model downloads if not already cached
- vLLM serves on port 8000 on the head node

First startup may take a while because the model can be large and needs time to download and load.

---

## Step 7: Verify the endpoint

On the head node:

```bash
curl http://127.0.0.1:8000/v1/models
```

Expected model ID:

```text
cyankiwi/MiniMax-M2.7-AWQ-4bit
```

For remote clients, use the head node address only:

```text
http://<head-reachable-ip>:8000/v1
```

Do not point clients at the worker node.

---

## Step 8: Test with an OpenAI-compatible client

Example request:

```bash
curl http://<head-reachable-ip>:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
    "model": "cyankiwi/MiniMax-M2.7-AWQ-4bit",
    "messages": [
      {"role": "user", "content": "Reply with exactly: hello_ok"}
    ]
  }'
```

If your local stack does not enforce auth, the API key can be any non-empty string.

---

## Client configuration

For OpenCode or any OpenAI-compatible desktop client, use:

- **Provider type**: OpenAI-compatible
- **Base URL**: `http://<head-reachable-ip>:8000/v1`
- **API key**: any non-empty value
- **Model**: `cyankiwi/MiniMax-M2.7-AWQ-4bit`

---

## Troubleshooting

### Image copy fails to the worker node

Common causes:

- wrong SSH username
- host key issues
- head -> worker SSH not actually working passwordlessly

Fix by validating SSH manually and using the correct `-u <ssh-user>` value.

### Launch says the image does not exist

Check the recipe image name.

If you built with `--tf5`, you want:

```yaml
container: vllm-node-tf5
```

### `/v1/models` is not ready yet

If containers are up but the API is not responding yet, the model may still be downloading or loading.

Wait longer and verify processes are still active.

### Client still appears to use an old model

In many cases the cluster is healthy, but the application is still pointed at an old backend.

Check:

- base URL
- model name
- local app config
- service restart status

### Worker node used as API endpoint

This setup is not intended for clients to call the worker directly.

Always route clients to the head node.

---

## Recommended validation checklist

- `vllm-node-tf5` exists on both nodes
- containers are running on both nodes
- Ray cluster is joined
- `curl http://127.0.0.1:8000/v1/models` works on the head node
- remote clients can use `http://<head-reachable-ip>:8000/v1`

---

## Summary

The most reliable path for this deployment is:

1. Use `eugr/spark-vllm-docker`
2. Configure the direct cluster fabric correctly
3. Build with `--tf5`
4. Use the correct SSH user for head -> worker copy
5. Ensure the recipe uses `vllm-node-tf5`
6. Launch from the head node
7. Expose only the head node to clients

With those pieces in place, a dual-node DGX Spark cluster can serve `cyankiwi/MiniMax-M2.7-AWQ-4bit` as a working OpenAI-compatible endpoint.
