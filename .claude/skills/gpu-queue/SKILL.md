---
name: gpu-queue
description: Run GPU jobs (training, inference, benchmarks) on Pickle or Potato through the gpu_queue MCP tools (one queue for both GPUs). Use when asked to run, queue, reorder, cancel or inspect GPU jobs; push or pull volume data; restore deleted volume files; or check which GPU is free.
---

# gpu_queue: one queue for Potato and Pickle

One coordinator on Pickle (`http://pickle:8795`, dashboard `http://queue.bam`) queues jobs
for every GPU and picks the machine; you don't choose a host URL. Use the
`mcp__gpu_queue__*` tools (Claude Code and pi both have them registered). The full
reference is `/services/gpu_queue/README.md` and `/services/gpu_queue/docs/mcp.md`.

| Runner | GPU | Takes |
| --- | --- | --- |
| `potato` (work machine) | RTX 4070, 12 GB, faster | `academic` (preferred there) and `personal` jobs; never `consulting` or untagged |
| `pickle` | RTX 2000 Ada, 16 GB, more RAM | anything |

**Tag every pdf2latex job `personal`** (the owner's decision, 2026-12-05). It may then run
on Potato when Pickle is busy, though it prefers Pickle. Never tag it `academic`. Pin a host
with `"runner": "pickle"` when you must (an image that exists only there, more RAM).

**Don't start GPU work outside the queue** (e.g. a training run straight on the host):
the queue can't see it and would put another job on the same GPU. Wrap it as a job
instead (an image with the environment, the code and data pushed to a volume).

## Volumes (pdf2latex's layout, the owner's decision 2026-12-06)

A volume is a block you'd version or delete together:

| Volume | Holds | Written by |
| --- | --- | --- |
| `pdf2latex-data` | training and test sets at `state/` (mounted read-only at `/data/state`) | `queue-train.py stage` only |
| `pdf2latex-code` | the code: `train/` (reader), `render/` (set builders) | each stage, `--replace` |
| `pdf2latex-<run>` | one run: each chunk's output at `/<step>`, a locally trained run's checkpoints at `/local`, scores at `/scores` | its chunk and score jobs |
| `pdf2latex-sets` | synthetic equation sets built on the queue, one folder per set | `queue-sets.py` jobs |

A run mounts the data and code read-only, its previous chunk (or another run's chunk, for `--init`) read-only,
and writes only its own volume, so a bad run goes by deleting its volume. Chaining works across volumes: a job
waits on any volume path an unfinished job writes. `scripts/queue-train.py` and `scripts/queue-sets.py` build
these specs; prefer them to hand-written ones. The old single `pdf2latex` volume holds earlier runs until the
owner says which to keep (ask before deleting any; deletes go to recovery).

## The loop

1. `gpu_status`: who is online, free, busy (and with what), and the queue length.
2. `push` the inputs from local paths into their volume (see **Volumes** below). Only changed content is
   sent; don't push `.git`, credentials or caches.
3. `submit_job` with a spec like the one below.
4. `show_job` / `job_logs` / `job_status` (runs the spec's `status` hook in the container).
5. `pull` the outputs to a local directory once the job has `completed`.

```json
{
  "name": "pdf2latex run16 to step 2000",
  "image": "docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime",
  "command": ["sh", "-c", "cd /code && python scripts/equation-reader.py train --out /out --stop-at 2000"],
  "tags": ["personal"],
  "mounts": [
    {"volume": "pdf2latex-code", "path": "train", "target": "/code"},
    {"volume": "pdf2latex-data", "path": "state", "target": "/data/state"},
    {"volume": "pdf2latex-run16", "path": "1000", "target": "/prev"},
    {"volume": "pdf2latex-run16", "path": "2000", "target": "/out", "output": true}
  ],
  "pre": "test -s /in/run.py",
  "post": "echo $GPU_QUEUE_EXIT_CODE > /out/exit.txt",
  "status": ["ls", "-l", "/out"],
  "min_vram_gb": 8
}
```

- **Images** need `/bin/sh` and must exist on the host that runs the job or be pullable.
  Push your own image to the queue's registry on Pickle, which every host pulls from:
  `podman build -t pickle.bam.net:5000/NAME:TAG . && podman push pickle.bam.net:5000/NAME:TAG`
  (a Docker-built image: `docker save IMAGE | podman load`, tag it, push it). A
  `localhost/…` image exists only where it was built. Or `push` the folder (Containerfile and what it
  copies) to a volume and call `build_image`: it builds on Pickle, pushes, and can point a
  profile at the new build (`show_build` follows it). Runners use rootless **Podman**,
  which doesn't see Docker's images.
- **Profiles** (`list_profiles`) hold the defaults a kind of job shares: the image pinned
  to one build, env, `pre`/`post`, `status`, `min_vram_gb`, tags. Submit with
  `"profile": "NAME"` and give only what differs (usually `name`, `command`, `mounts`);
  your fields win, `env` merges, tags add up. Make or update one with `set_profile`;
  saving it again after a push moves its jobs to the new build.
- **Sharing a runner:** a job that declares its size (`cpus`, `min_ram_gb`, and
  `min_vram_gb`, or `"gpu": false` for CPU-only work) may run beside other sized jobs on
  one machine; one that doesn't runs alone. Take the numbers from `show_job`'s `usage` of
  a past run, with some headroom. Small jobs declared this way get through much sooner.
- **Inputs** mount read-only. `verify: true` pins their hash at submission and blocks the
  job if they change before it starts. Reads and pulls never wait for running jobs.
- **Outputs** replace their volume path when the job ends, even when it fails; what was
  there goes to recovery. While a job runs, pushes into its output path are refused.
- **Chaining:** a job whose input is an earlier unfinished job's output waits for it, so
  you can submit a pipeline at once.
- Run a small smoke job before an expensive one. `max_output_gb` caps what a job may
  write; `retry_on_loss` re-queues it if its host goes offline.
- **Holding work back:** `"paused": true` queues a job that waits until `resume_job`;
  `"not_before": "23:00"` starts it tonight; `"window": {"from": "23:00", "until": "07:00"}`
  lets it start only at night. Held jobs keep their place but never block the jobs behind
  them. `pause_job` / `schedule_job` change a queued job.
- Never put secrets in a spec: it is stored and shown on the dashboard.

## Managing the queue

- `list_jobs`; each queued job says why it waits. `reorder_jobs`, `set_job_priority`,
  `set_job_tags`, `cancel_job`.
- `list_files`, `list_volumes`, `delete_path` (to recovery), `list_recovery`, `restore`.
  `purge_recovery` deletes for good: only when the owner asked.
- **Paused jobs.** The queue never pauses a job by itself: a paused job was paused on purpose
  by the owner or an agent (`show_job` gives `paused_by`). Never cancel a job someone else
  paused without asking the owner first; the queue refuses, and `even_if_paused`
  (`gpuq cancel ID --even-if-paused`) is only for after the owner has said yes. If a paused
  job looks unneeded, tell the owner and let them decide.
- `"resumable": true` makes a job save into its output on SIGTERM and carry on from that save
  when it starts again, so `move_job` (`gpuq move ID RUNNER`) can shift it to another machine
  without losing progress (/services/gpu_queue/README.md, "Moving a job to another machine").
- Tags and rules (`list_tags`, `list_rules`, `create_tag`, `set_rule`, …) are the owner's
  placement policy. Don't change them unless asked.

## From a script

`gpuq` is the same client on the command line (`gpuq help`; README.md -> From a script in
/services/gpu_queue): `gpuq push`, `gpuq submit job.json`, `gpuq wait ID`, `gpuq pull`.
