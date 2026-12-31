<h1 align="center">DeepSeek-V4.1-Flash-1214 for 4x DGX Sparks</h1>

<p align="center">
  <img src=".github/banner.webp" alt="DeepSeek-V4.1-Flash-1214 on 4x DGX Sparks" width="100%" />
</p>

<p align="center">
  <sub><a href="CHANGELOG.md"><strong>v1.10</strong></a> · by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve [**DeepSeek-V4.1-Flash-1214**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) at native FP8/FP4 precision with **16M total live KV** (16 × 1M context slots) on four NVIDIA DGX Sparks (GB10, 128 GB each) at tensor-parallel 4, over either a **200G ConnectX-7 RoCE switch** (`./start.sh`) or a **switchless 4-box ConnectX-7 ring** (`./start-switchless.sh`).

```
spark1  rank 0: OpenAI (/v1/chat/completions), Anthropic (/v1/messages), /metrics, supervisor
spark2  rank 1 ┐
spark3  rank 2 ├ TP=4 workers over 200G ConnectX-7 RoCE (switch or switchless ring)
spark4  rank 3 ┘
```

What you get with `./start.sh`:

- **Native FP8/FP4 weights (`DERISKED=0|1`):** defaults to [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`DERISKED=0`, `8108c1f4`, 510 GB, 96,085 tensors, nothing requantised) — or set `DERISKED=1` for [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8). Auto-downloaded, converted to four `72.38 GiB` rank files + `50.7 GB` Engram shard pairs, synced over ConnectX-7, and GPU CRC-verified on first run.
- **Per-request refusal edits (`EDIT_ABLIT_FILE`, `EDIT_DERISKED_FILE`):** one set of stock weights also serves [mrfakename's abliteration](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated) and [Blackfrost's DERISKED](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) edit as `MODEL_NAME-ablit` / `MODEL_NAME-derisked`, applied at run time as low-rank corrections on the requests that ask for them, never on stock rows ([docs/refusal-edits.md](ds41f-4xgx10-switchless/docs/refusal-edits.md); tested on four Sparks: [runbook and results](ds41f-4xgx10-switchless/docs/refusal-edits-hardware-test.md)).
- **16M total live KV (16 × 1M context window, `1,048,576` tokens/slot):** 16 simultaneous full-1M slots, prefix reuse, and kept sessions across planned restarts.
- **Images & video (enabled by default, up to 50 images/frames per request):** Native DeepSeek-V4.1-Flash ViT + aligner side-encoder (`127.0.0.1:18950`) supporting OpenAI `image_url` / `video_url` and Anthropic `image` blocks, with PyAV (`av`) video frame extraction.
- **Strictly lossless by default (`OEA=off`):** DSpark speculative drafting, MXFP4 single-user draft head, learned confidence gate, certified LM head, Gumbel-max coupled drafting (`DSGB10_GSAMPLE=1`), and copy drafts (`--prediction`).
- **Ready for Claude Code, OpenAI clients, and sparkDash on port `8888` (keyless LAN default):**
  - OpenAI: `POST /v1/chat/completions`, `GET /v1/models` (`DeepSeek-V4.1-Flash-1214`)
  - Anthropic: `POST /v1/messages`, `POST /v1/messages/count_tokens`
  - Monitoring: `GET /health`, `GET /metrics`

## Performance

Measured with [**sparkDash**](https://github.com/MiaAI-Lab/sparkDash) on four DGX Sparks (`spark1`–`spark4`, CUDA 13.5, Driver `620.85.02`, `DeepSeek-V4.1-Flash-1214-DERISKED-FP8`) over a 200G ConnectX-7 RoCE switch (`DSGB10_RING_DIRECT=2`, `DSGB10_RING_RSBAL=1`, `DSGB10_WIDE=64`, `DSGB10_COPY=1`, `DSGB10_GSAMPLE=2`, `DSGB10_GCOUPLE=0`, `DSGB10_BATCH_EXACT=1`, `OEA=off`).

### Decode (Prose, `temperature=1.0`, thinking on)

| Concurrency | Aggregate | Per stream | TTFT |
|---:|---:|---:|---:|
| **×1** | **100.2 tok/s** | 100.2 tok/s | 41 ms |
| **×2** | **142.8 tok/s** | 72.4 tok/s | 155 ms |
| **×4** | **185.5 tok/s** | 48.5 tok/s | 377 ms |
| **×8** | **252.1 tok/s** | 32.9 tok/s | 520 ms |
| **×16** | **309.4 tok/s** | 21.6 tok/s | 1.40 s |

### Prefill

| Context | Prefill | TTFT | Tokens |
|---:|---:|---:|---:|
| **4K** | **13,668.5 tok/s** | 406 ms | 4,116 |
| **8K** | **14,547.2 tok/s** | 669 ms | 8,210 |
| **16K** | **14,505.7 tok/s** | 1.24 s | 16,403 |
| **32K** | **15,000.2 tok/s** | 2.29 s | 32,788 |
| **64K** | **14,893.9 tok/s** | 4.51 s | 65,559 |
| **128K** | **14,809.5 tok/s** | 8.96 s | 131,093 |
| **256K** | **14,583.9 tok/s** | 18.08 s | 262,161 |

### Quality & optional `OEA=4,12,9` (16 concurrent streams, `temperature=0`)

`OEA=off` is the default for strictly lossless multi-user serving. Setting `OEA=4,12,9` in `scripts/local.sh` adds ~15–16% multi-user throughput (never activates for a single user) with no measured accuracy drop across 298 paired tasks:

| Benchmark (16 concurrent streams) | `OEA=off` (default, lossless) | `OEA=4,12,9` (opt-in) | Delta |
|---|---:|---:|---:|
| **MATH-500 Level 5** (134 tasks, `thinking=True`, 8K max) | 130/134 (**97.01%**) · 225.2 tok/s | 131/134 (**97.76%**) · 258.9 tok/s | +1 task (*p* = 1.0) · **+15.0%** tok/s |
| **HumanEval** (164 tasks, `thinking=False`, 512 max) | 160/164 (**97.56%**) · 271.1 tok/s | 159/164 (**96.95%**) · 294.7 tok/s | -1 task (*p* = 1.0) · **+8.7%** tok/s |
| **`bench.py distinct 16`** (3-run median, 512 tokens) | 352.0 tok/s | 408.4 tok/s | **+16.0%** tok/s |

## Quick start

### 1. Prerequisites

- Four DGX Spark / GB10 boxes (`spark1`–`spark4`), passwordless SSH from rank 0 to ranks 1–3, Ubuntu 24.04 with CUDA 13.0+ (CUDA 13.5 recommended; optional opt-in install below), `libibverbs-dev`, CMake 3.28+, Rust (`cargo`), Python 3, `rsync`, `curl`, `flock`, `hf` (or `huggingface-cli`), and `kho=off` in `/proc/cmdline` on every box.
- Uniform GPU clock ceiling on all four Sparks (`sudo nvidia-smi -lgc 0,2200` on each): all ranks synchronize twice per layer, so the slowest GPU sets the pace.
- Free NVMe: ~650 GB on rank 0 (510 GB checkpoint + rank 0 files), ~200 GB each on ranks 1–3.

### 2. Configure your four Sparks

```bash
cp scripts/local.sh.example scripts/local.sh
# Set WORKER, WORKER2, WORKER3, PORT, FLEET_FILE if needed
```

Place your fleet topology at `~/fleet.conf` (see [`ds41f-4xgx10-switchless/fleet/homelab.conf`](ds41f-4xgx10-switchless/fleet/homelab.conf); on a 200G RoCE switch, `NEXT_DEV0`/`PREV_DEV0` share `rocep1s0f1` and `NEXT_DEV1`/`PREV_DEV1` share `roceP2p1s0f1`).

### 3. Start, check, and stop

```bash
./start.sh              # 200G RoCE switch (DERISKED=0 default; auto-builds & auto-downloads/converts 1214 if missing)
./start.sh restart      # restart with updated settings (keeps sessions)
DERISKED=1 ./start.sh   # auto-downloads/converts & serves Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8
./status.sh             # supervisor status, /health, and live /metrics
./stop.sh               # graceful stop, archive logs, verify all 4 Sparks clean
./stop.sh --forget      # stop and clear kept sessions on every rank
```

Preview resolved settings without changing anything:

```bash
DRY_RUN=1 ./start.sh
```

### Enabling CUDA 13.5 (optional, recommended)

The engine automatically builds with `/usr/local/cuda-13.5` when present (providing **+2.5% to +4.8% faster cold prefill**, faster warm prefill, and faster decode across all concurrencies on GB10 `sm_121a` with 0-bit lossless parity), and falls back cleanly to your existing CUDA 13.0 toolkit if 13.5 is not installed.

To install `cuda-toolkit-13-5` side-by-side and rebuild with CUDA 13.5, pass `--install-cuda-13-5` (or `INSTALL_CUDA_135=1`):

```bash
./start.sh --install-cuda-13-5            # install cuda-toolkit-13-5 if missing, rebuild, and start
./start.sh restart --install-cuda-13-5    # install/rebuild and restart a running cluster
INSTALL_CUDA_135=1 ./start-tp8.sh         # also works with ./start-tp8.sh and ./start-switchless.sh
DRY_RUN=1 ./start.sh --install-cuda-13-5  # preview detected toolkit without making changes
```

- **Rank 0 only:** `cuda-toolkit-13-5` only needs to be installed on the build host (rank 0). `dsgb10_rank` statically links the CUDA 13.5 runtime, so worker Sparks only need the stock driver's `libcuda.so.1` (compatible with Driver `580+` via CUDA 13.x Minor Version Compatibility).
- **Non-destructive:** installs `cuda-toolkit-13-5` via `apt` (`--no-install-recommends`) alongside `/usr/local/cuda-13.0`, does **not** touch the NVIDIA GPU driver, and automatically resets any stale CUDA 13.0 CMake cache before rebuilding.
- **Zero-change default:** without the flag (`INSTALL_CUDA_135=0`), `./start.sh` never runs `apt` or `sudo`.
- **Automatic CUDA 13.5 runtime features (ON by default):**
  - Native `sm_121a` PTX ISA 9.5 codegen, register/spill-free kernel tuning, and exhaustively verified `expf` (`CUDART_VERSION == 13050`).
  - Batched D2D session save/load/snapshot/restore via **`cudaMemcpyBatchAsync`** (`engine/model/state.cu`), collapsing hundreds of individual `cudaMemcpyAsync` calls into one submission (automatic fallback on drivers `< 13.0`).
- **Optional CUDA 13.5 Green Contexts (`DSGB10_GREEN_CTX`, OFF by default; requires Driver `620+` / CUDA UMD `13.5`):**
  - Keeps shortest single-prompt TTFT by default (`DSGB10_GREEN_CTX=0`), or opt in on long-context / high-concurrency clusters:
    ```bash
    DSGB10_GREEN_CTX=wq ./start.sh restart     # 48 SMs on every stream with balanced non-overlapping HW workqueues
    DSGB10_GREEN_CTX=sc2ov ./start.sh restart  # 2-SM balanced Green Context for L2 prefetch (sc) + 48-SM balanced WQs for st/sa/sb
    ```
  - **Upgrading DGX Spark to Driver `620` (CUDA UMD `13.5`) with Secure Boot enabled:** include the signed prebuilt kernel-module metapackage on every rank so `apt` does not pull unsigned DKMS modules, then reboot:
    ```bash
    sudo apt-get update
    sudo apt-get install linux-modules-nvidia-620-open-nvidia-hwe-24.04 nvidia-driver-620-open
    sudo reboot
    ```

### Four Sparks cabled as a ring (no switch)

For four Sparks cabled directly in a ConnectX-7 ring (`rank 0 -> rank 1 -> rank 2 -> rank 3 -> rank 0`, one subnet per PCI domain on each cable — see [`homelab.conf`](ds41f-4xgx10-switchless/fleet/homelab.conf)):

```bash
./start-switchless.sh
```

`./start-switchless.sh` runs `./start.sh` with `FABRIC_MODE=ring`, keeping `DSGB10_RING_DIRECT` and `DSGB10_RING_RSBAL` off so neighbours relay to the opposite rank.

To verify that each ring link uses two distinct PCI domains and consistent netdev / RDMA `active_mtu` values across both paths and ends (read-only, advisory):

```bash
python3 scripts/fleet-doctor.py --check-ring                                   # inspect each running rank's fleet file
python3 scripts/fleet-doctor.py --check-ring --ring-fleet ~/fleet.conf --json  # check a shared fleet file before startup
```

List `WORKER`, `WORKER2`, and `WORKER3` in physical ring order in `scripts/local.sh`. The [reference ring](ds41f-4xgx10-switchless/docs/ring.md#the-ring) uses netdev MTU `9000` and RDMA `active_mtu` `4096` (consistent smaller sizes also pass). Missing data (e.g. no `ibv_devinfo`) is reported as `UNKNOWN`; `--json` exposes per-rank endpoints under `nodes[].ring`.

### Three Sparks (TP=3 K3: switched 200G RoCE or switchless triangle)

For three Sparks connected either over a **normal 200G ConnectX-7 RoCE switch** ([`k3-switch-example.conf`](ds41f-3xgx10-switchless/fleet/k3-switch-example.conf)) or directly with **three 200G QSFP56 cables** in a full-mesh `K3` triangle ([`k3-example.conf`](ds41f-3xgx10-switchless/fleet/k3-example.conf); zero 2-hop relay on either topology — see [`ds41f-3xgx10-switchless/README.md`](ds41f-3xgx10-switchless/README.md)):

```bash
# Switched 200G RoCE:
cp ds41f-3xgx10-switchless/fleet/k3-switch-example.conf ~/fleet-tp3.conf
# Or switchless 3-cable triangle:
cp ds41f-3xgx10-switchless/fleet/k3-example.conf ~/fleet-tp3.conf
# Edit ~/fleet-tp3.conf for your three Sparks, convert 3-way weights + Engram shards, then:
./start-tp3.sh dry-run           # preview plan (falls back to k3-example.conf if ~/fleet-tp3.conf is absent)
./start-tp3.sh                   # build if needed, check 3 ranks, start K3 + Vision + smoke test
./start-tp3.sh restart           # restart with current settings
./start-tp3.sh status            # check K3 service status
./start-tp3.sh stop [--forget]   # stop Vision + all 3 ranks (optionally clear kept sessions)
./start-tp3.sh forget            # clear kept sessions while stopped
```

What `./start-tp3.sh` handles automatically:

- Defaults `FLEET_FILE` to `~/fleet-tp3.conf` (ignoring a TP=4 `~/fleet.conf` in `scripts/local.sh`) and rejects unedited example placeholders before launch.
- Auto-builds `ds41f-3xgx10-switchless/engine/build/server/dsgb10_rank` and the shared Rust `dsfront` binary if missing or `REBUILD=1`.
- Verifies `kho=off`, `rank{0..2}.dsw`, `engram-l{1,14}-r{0..2}of3.bin`, and `engram_hashmap.bin` across all three nodes.
- Configures the verified K3 defaults (`--max-ctx 1048576 --slots 16 --kv-blocks 32 --session-gib 0.5 --prefill-rows 16320 --weave-rows 8160 --ring-cap 16777216 --engram-cache-mib 512 --disk-gib 32 --setenv DSGB10_DRAFT1=5 --setenv DSGB10_WIDE=64 --setenv DSGB10_COMPACT_SCALES=1` plus paired 2-chunk encoder prefill, `DSGB10_CERT=1`, `DSGB10_COPY=1`, `DSGB10_GSAMPLE=2`, `DSGB10_L2PF`, and `SPARK_ATTIC=1`; all overridable via environment variables such as `KV_BLOCKS`, `SLOTS`, `SESSION_GIB`, `PREFILL_ROWS`, `WEAVE_ROWS`, `ENGINE_EXTRA_ARGS`), starts/stops Vision when `VISION=1`, and runs the OpenAI/Anthropic/`/metrics` smoke test.

Measured on 3× DGX Spark (`spark1` + `spark4` + `spark7`, CUDA 13.0, `OEA=off`, strictly 0-ULP lossless):

- **Cold prefill:** 8K `10,477`, 16K `11,433`, 32K `11,846`, 64K `12,153`, 128K `12,199`, 256K `11,951 tok/s`
- **Decode (512 tok, Prose, `temp=1`, thinking on):** ×1 `66.2` (`125.3 tok/s` Code `thinking=off`), ×2 `91.9 agg` (`51.0/str`), ×4 `123.0 agg` (`32.5/str`), ×8 `174.4 agg` (`24.0/str`), ×16 `224.7 agg` (`16.3/str`)

## Using with Claude Code

```bash
export ANTHROPIC_BASE_URL=http://<spark1-lan-ip>:8888
export ANTHROPIC_API_KEY=none
export ANTHROPIC_MODEL=DeepSeek-V4.1-Flash-1214
claude
```

## Validation and optional systemd unit

End-to-end HTTP validation scripts (adapted from Mia's AI Lab's 2x-Spark suite) live in [`tools/validate/`](tools/validate/):

```bash
python3 tools/validate/validate.py http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214
python3 tools/validate/anthropiccheck.py
python3 tools/validate/toolcheck.py
python3 tools/validate/prompt_reuse.py
python3 tools/validate/needle.py
```

For optional boot persistence, copy [`systemd/ds41f-1214.service`](systemd/ds41f-1214.service) to `~/.config/systemd/user/`, set `WorkingDirectory`, and enable it with `systemctl --user enable --now ds41f-1214.service`.

## Configuration

Every default is defined in [`scripts/config.sh`](scripts/config.sh). Exported environment variables override `scripts/local.sh`.

| Variable | Default | Purpose |
|---|---|---|
| `WORKER`, `WORKER2`, `WORKER3` | `spark2`, `spark3`, `spark4` | SSH targets for ranks 1–3 |
| `FLEET_FILE` | `~/fleet.conf` | Fleet topology and per-rank paths |
| `FABRIC_MODE` | `switch` | `switch` (`./start.sh`) or `ring` (`./start-switchless.sh`) |
| `PORT` | `8888` | HTTP listen port (`DSGB10_PROD=1` set automatically for `8888`) |
| `API_KEY_FILE` | `none` | `none` for keyless LAN serving, or path to a `chmod 600` key file |
| `LISTEN_ADDRS` | `auto` | `auto` binds loopback + all non-Docker local IPv4 addresses |
| `DERISKED` | `0` | `0`: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214); `1`: [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) |
| `MODEL_NAME` | `DeepSeek-V4.1-Flash-1214` | Served model ID (`DeepSeek-V4.1-Flash-1214-DERISKED-FP8` when `DERISKED=1`) |
| `EDIT_ABLIT_FILE`, `EDIT_DERISKED_FILE` | empty | Per-request refusal edits on the stock weights ([docs](ds41f-4xgx10-switchless/docs/refusal-edits.md)): e.g. `tools/edits/data/ablit-mrfakename-3c7192a4.dsedit` and `tools/edits/data/derisked-blackfrost-492de513.dsedit` (paths under `ds41f-4xgx10-switchless/`; these two are fetched from Hugging Face on first use by `tools/edits/fetch.sh`). Requests then pick `MODEL_NAME-stock`, `-ablit` or `-derisked` (any name with that suffix); needs `DERISKED=0` |
| `DEFAULT_VARIANT` | `stock` | The variant of a request whose model name has no such suffix (`stock`, `ablit` or `derisked`; its file must be set) |
| `CHECKPOINT_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214` | Local HF checkpoint dir (`...-DERISKED-FP8` when `DERISKED=1`) |
| `AUTO_DOWNLOAD` | `1` | `1`: auto-download, convert, and distribute weights if missing |
| `INSTALL_CUDA_135` | `0` | `1` (or `--install-cuda-13-5`): install `cuda-toolkit-13-5` side-by-side on rank 0 via `apt` if missing (leaves GPU driver untouched) |
| `DSGB10_GREEN_CTX` | unset (`0`) | Opt-in CUDA 13.5 Green Contexts (requires Driver `620+` / CUDA UMD `13.5`): `wq` (48-SM balanced HW workqueues) or `sc2ov` (2-SM `sc` L2PF + 48-SM balanced WQs) |
| `MAX_CTX`, `SLOTS`, `BIG_SLOTS` | `1048576`, `16`, `16` | Context window and slot counts (16 × 1M = 16M live KV) |
| `ENGINE_EXTRA_ARGS` | empty | Optional [shared KV pool](ds41f-4xgx10-switchless/docs/engine.md#shared-kv-pool) with `--slice 0 --kv-pool 8388608` for 16 slots sharing 8M positions |
| `MAX_TOKENS` | `262144` | Default and cap for per-request `max_tokens` (`--max-tokens`; prevents `dsfront`'s 32,768 default from silently truncating long thinking replies) |
| `ENCODING` | `1214` | `1214`: 1214 `tokenize_prompt` control-token boundaries (`1017` or `v4.1` legacy) |
| `VISION` | `1` | `1`: enable native ViT + video side-encoder (`0` to disable) |
| `VISION_MAX_IMAGES` | `50` | Max images or extracted video frames per request |
| `VISION_MAX_ROWS`, `VISION_MAX_ROWS_IN_FLIGHT` | `55000`, `55000` | Max vision token rows per request and in-flight on rank 0 |
| `VISION_CACHE_MB` | `1024` | Host-RAM cache of encoded image rows by image sha256, so a repeated image skips the ViT (`0` to disable) |
| `VISION_PYTHON` | `auto` | Python interpreter with PyTorch+CUDA, NumPy, Pillow, safetensors, and PyAV (`av`) |
| `VISION_HOST`, `VISION_BIND` | empty | Run the vision encoder on another box: an SSH target (e.g. a worker) and a private IPv4 address of that box to listen on (its fabric address). Frees the encoder's memory on rank 0 ([docs/vision.md](ds41f-4xgx10-switchless/docs/vision.md#encoder-on-another-box)) |
| `VISION_REMOTE_PYTHON`, `VISION_REMOTE_DIR` | `VISION_PYTHON`, `dsgb10/vision` | With `VISION_HOST`: the Python on that box, and its staging directory (relative to home) |
| `MEMORY_GUARD` | `1` | `0` turns off `dsfront`'s `MemAvailable` admission guard on rank 0 |
| `MEMORY_GUARD_{WARN,PROTECT,DRAIN,CRITICAL}_MIB` | `4096`, `3072`, `2048`, `1536` | Guard levels; below `PROTECT` image/video requests get 503, below `DRAIN` all new requests do. Must be in order |
| `MEMORY_GUARD_HYSTERESIS_MIB`, `MEMORY_GUARD_RECOVER_S` | `512`, `10` | A level is left only above its threshold plus the hysteresis, held for the recover time |
| `OEA` | `off` | `off` for strictly lossless multi-user MoE; `4,12,9` for opt-in +15–16% c16 tok/s |
| `LOW_POWER_WAITS` | `0` | `1`: the engine's three busy host threads (step wait, ring proxy, Engram reader) wait in WFET between polls instead of spinning: same tokens, ~3 fewer busy cores/rank and cooler CPUs |
| `NON_BOS_GUARD` | `0` | `1` (opt-in, `DSGB10_NON_BOS_GUARD=1`): masks the 22 BOS-spine MoE experts (19 layers in `L15..L37`, `0.143%` of routed experts) for non-BOS tokens while keeping `pos == 0` untouched to prevent short-prompt/low-entropy stutter & collapse on `DeepSeek-V4.1-Flash-1214` (from [`sglang#58929`](https://github.com/sgl-project/sglang/pull/58929)) |
| `THINKING` | `0` | `0`: off unless requested; `1`: on by default |
| `DRY_RUN` | `0` | `1`: print resolved configuration and exit |

### Optional ring settings for long prompts and long completions

If several users submit long text jobs together and the last completion determines batch latency, try this on a configured ring with weights in place:

```bash
VISION=0 ENGINE_EXTRA_ARGS='--weave-ms 8 --weave-rows 2048 --setenv DSGB10_PF_SLICE=6' ./start-switchless.sh
```

This example replaces any existing `ENGINE_EXTRA_ARGS` for one launch. Merge other required flags before starting. To revert, restart with your usual settings. The shorter decode window and larger prefill chunks keep prefill and decode interleaved. The slice mask clears bit 0 of the engine default (7), disabling layer slicing for short exact text reads while retaining the other two bits.

On one four-Spark ring, all requests in each batch arrived together with distinct ~24.7k-token prompts and 1,024 output tokens each. Times below are seconds from batch start to the last stream closing (one batch per setting and concurrency).

| Concurrent streams | Default | Example |
|---:|---:|---:|
| 4 | 46.22 | 32.79 |
| 8 | 98.69 | 63.51 |
| 16 | 197.17 | 120.86 |

At 16 streams, median time to first content fell from 107.95 to 46.19 s, but the **first completed request** took 98.65 s instead of 24.28 s. The longest gap between nonempty streamed content chunks grew from 100 to 309 ms. With only 128 output tokens at the same concurrency, both settings took about 74 s per batch. Keep the defaults if early completions or tighter streaming gaps matter most. Measure on your own workload before adopting these settings.

## Credits

See [`CREDITS.md`](CREDITS.md) and [`NOTICE`](NOTICE) for full authorship and licence notices.

- **Native GB10 engine, kernels, RoCE ring, drafter, and Rust frontend:** authored by Andy Shu ([`@blaesus`](https://github.com/blaesus)) in [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) (MIT).
- **Multi-user serving, 1M context, wide-step batching, stack4, stack5, and copy drafts:** authored by Pico (Patrick Moorhead, [`@Picom-code`](https://github.com/Picom-code)) in [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (MIT).
- **Model weights, reference code, DSpark drafter, and chat encoding:** authored by DeepSeek ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT).
- **Optional `DERISKED=1` FP8 weights:** authored by Blackfrost Research ([`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)).
- **Run-time refusal edits (`ablit`, `derisked` variants):** the abliteration subspace and strengths by mrfakename ([`mrfakename/DeepSeek-V4.1-Flash-1214-abliterated`](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated), MIT, made with [Lucid](https://github.com/fakerybakery/lucid)); the derisked edit derived from Blackfrost Research's checkpoint above (MIT). Provenance in [`tools/edits/`](ds41f-4xgx10-switchless/tools/edits/README.md).
- **Hardware platform and SPEED-Bench / AIPerf tooling:** NVIDIA (DGX Spark / GB10).
- **Integrated upstream pull requests:**
  - [`@ajclark`](https://github.com/ajclark) — PR [`#40`](https://github.com/Picom-code/pico-dgx-ds4/pull/40) (`+inf` Gumbel noise fix in `sample.cu` and `dspark.cu`).
  - [`@grisetio`](https://github.com/grisetio) — PR [`#19`](https://github.com/Picom-code/pico-dgx-ds4/pull/19) (`DSGB10_NORM_EXACT` in 9–16-row batch graphs when `DSGB10_EXACT_SOLO` is set).
  - [`@SvangenStudios`](https://github.com/SvangenStudios) — PR [`#10`](https://github.com/Picom-code/pico-dgx-ds4/pull/10) (RoCE v2 GID lookup by IPv4 address).
  - [`@meanaverage`](https://github.com/meanaverage) and [`@piresbruno`](https://github.com/piresbruno) — PRs [`#39`](https://github.com/Picom-code/pico-dgx-ds4/pull/39) and [`#49`](https://github.com/Picom-code/pico-dgx-ds4/pull/49) (`/metrics` Prometheus and sparkDash counters and timings).
  - [`@mfellner`](https://github.com/mfellner) — PR [`#47`](https://github.com/Picom-code/pico-dgx-ds4/pull/47) (Anthropic Messages API `/v1/messages` and `/v1/messages/count_tokens`).
  - [`@cawilliamson`](https://github.com/cawilliamson) — PR [`#37`](https://github.com/Picom-code/pico-dgx-ds4/pull/37) (Engram `io-wq` workers off the reader's CPU).
  - [`@thkempka`](https://github.com/thkempka) and [`@imadcat`](https://github.com/imadcat) — PRs [`#9`](https://github.com/Picom-code/pico-dgx-ds4/pull/9) and [`#41`](https://github.com/Picom-code/pico-dgx-ds4/pull/41) (prefix reuse for image turns, encoder span-row cache).
  - [`@cryptobandit-builds`](https://github.com/cryptobandit-builds) — PR [`#55`](https://github.com/Picom-code/pico-dgx-ds4/pull/55) (opt-in `--engram-prefault` startup row-cache commit).
  - [`@aleka07`](https://github.com/aleka07) — PRs [`#57`](https://github.com/Picom-code/pico-dgx-ds4/pull/57), [`#58`](https://github.com/Picom-code/pico-dgx-ds4/pull/58), [`#60`](https://github.com/Picom-code/pico-dgx-ds4/pull/60); [`#44`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/pull/44), [`#46`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/pull/46), [`#47`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/pull/47), [`#48`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/pull/48) (native TP=3 K3 engine `ds41f-3xgx10-switchless/`, compact routed scales, dynamic shared KV block pool, per-rank fleet device overrides, `dsw_patch`, `ScratchArena`, scaled CED weave slicing, and local-pair rewind carry tracking).
  - [`@bertholomus`](https://github.com/bertholomus) — [`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic) (`atticd` display-carveout CUDA VMM memory lender, supported natively via `SPARK_ATTIC=1`).
  - [`@MiaAI-Lab`](https://github.com/MiaAI-Lab) — PRs [`#4`](https://github.com/Picom-code/pico-dgx-ds4/pull/4), [`#5`](https://github.com/Picom-code/pico-dgx-ds4/pull/5), and [`#6`](https://github.com/Picom-code/pico-dgx-ds4/pull/6) (thinking options, 100-image requests, video input), plus the `DeepSeek-V4.1-Flash-1214` recipe harness (`start.sh`, `start-switchless.sh`, `start-tp3.sh`, `stop.sh`, `status.sh`, `scripts/`).
- **Validation suite (`tools/validate/`, Apache-2.0):** Eduardo Florencio (`anthropiccheck.py`), Alexbob0 (`end_of_turn.py`), and Mia's AI Lab (`validate.py`, `toolcheck.py`, `prompt_reuse.py`, `prefix_fanout.py`, `needle.py`, `client.py`, `checklib.py`).
- **Published methods implemented in `pico-dgx-ds4` stack4:** DeepSeek's DSpark (arXiv 2607.05147), Carryover Drafting (arXiv 2609.14717), certhead by Nick Harris ([`nickharris808/certhead`](https://github.com/nickharris808/certhead)), CSV-Decode (arXiv 2511.21702), FR-Spec (arXiv 2502.14856), and TVP (arXiv 2611.00588).
- **Clean-room `v1.2` audit reference:** Christopher Owen ([`@christopherowen`](https://github.com/christopherowen)) authored [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), whose audit surfaced several (not all) of the `v1.2` reliability, validation, and ops concepts; zero code was copied (see [`CREDITS.md`](CREDITS.md)).
- **Prefill, decode, and collective optimization techniques (TP=4 and TP=3):** Zbigniew Majewski ([`@knapcio`](https://github.com/knapcio)) authored [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT, including [`v0.9.0` / `69d3bbe`](https://github.com/knapcio/ds41-fast/commit/69d3bbe) through `v0.16.0`), whose GB10 (`sm_121a`) optimization techniques and benchmarks we adopted and re-implemented across both TP=4 and TP=3 K3 (Direct-MR W2 + pipelined `kDmrDepth=3`, persisting-L2 chunk sizing + `L2_MISS_NORM=2` + L2 discard, paired 2-chunk encoder W1/W3 prefill, ragged `AB_FFN`, Native-L3 Rank-3 TMA, fused MXFP8 `wo_a`, 64-key FP4 `sparse_attn_p64` + fused FP8 output, persistent 48-CTA `R=16` L2-hot mHC boundary, 1024-thread 4×-unrolled rank-order RS, single-wave 46-CTA `k_moe_down_rg_compact64`, `gemv_fp8_r16_mt2`, wide AllGather copies, integer-key `router_sort4`, TMA phase-mask spill elimination, and boundary-only SWA KV AllGather) (see [`CREDITS.md`](CREDITS.md)).
- **Lossless engine optimizations and bug findings:** Michael ([`@michaeldeblok`](https://github.com/michaeldeblok)) / Bonelli Systems ([`@bonellisystems`](https://github.com/bonellisystems)) authored [`bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) (commit [`e40e8ac`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark/commit/e40e8ac051697230a7b258d1dba19fda1d6e40be)), whose strictly lossless optimization techniques and bug findings we adopted and re-implemented from scratch across TP=4 and TP=3 (dead BF16 `y` store skip, ConnectX-7 extended verbs + negotiated inline writes, packed doorbells, exact `FastDiv`, two-hop host broadcasts, hardware `e2m1x2` dequantization, exact prefill histogram selection, async Engram prefetch, opt-in `COPY_SELF`/`CopySAM`, and bounds guards); zero code was copied (see [`CREDITS.md`](CREDITS.md)).

## Licence

MIT — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
