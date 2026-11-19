"""Run PaddleX's vLLM server for PaddleOCR-VL (from /opt/vllm) for the length of a run.

The server takes about a minute to start (Triton compiles kernels) and holds half the GPU's memory while it
runs. Set PADDLE_VL_SERVER to the URL of a server already running to use it instead (start one with
`python3 -m layoutbench.tools.vllm_server`), or to "in-process" to read text with Paddle in the worker,
about nine times slower.
"""
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

SERVER = "/opt/vllm/bin/paddlex_genai_server"
MODEL = "PaddleOCR-VL-1.6-0.9B"
MODEL_DIR = "/opt/models/paddlex/official_models/PaddleOCR-VL-1.6"
# PaddleX's defaults ask for 131,072 batched tokens, whose activations leave no room for the KV cache in
# half of a 16 GB card; 16,384 leaves about 4.9 GB of cache.
CONFIG = {"gpu-memory-utilization": 0.5, "max-num-batched-tokens": 16384}


def up(url):
    try:
        build_opener(ProxyHandler({})).open(f"{url}/models", timeout=5).read()
        return True
    except OSError:
        return False


@contextmanager
def serving(port=8118, timeout=900, log=None):
    """Yield the URL of a running server (None for in-process), starting one if PADDLE_VL_SERVER is unset."""
    given = os.environ.get("PADDLE_VL_SERVER")
    if given:
        yield None if given == "in-process" else given
        return
    url = f"http://127.0.0.1:{port}/v1"
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "vllm.yaml"
        config.write_text("".join(f"{k}: {v}\n" for k, v in CONFIG.items()))
        out = open(log or Path(tmp) / "server.log", "w")
        # Container runs use the host's UID, which has no passwd entry, and vLLM asks for a user name.
        env = {"USER": "pdf2latex", **os.environ, "HF_HUB_OFFLINE": "1"}
        proc = subprocess.Popen([SERVER, "--model_name", MODEL, "--model_dir", MODEL_DIR, "--backend", "vllm",
                                 "--port", str(port), "--backend_config", str(config)],
                                stdout=out, stderr=subprocess.STDOUT, env=env)
        try:
            start = time.monotonic()
            while not up(url):
                if proc.poll() is not None or time.monotonic() - start > timeout:
                    raise RuntimeError(f"vLLM server did not start; see {out.name}")
                time.sleep(3)
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
            out.close()


if __name__ == "__main__":
    with serving(log="/dev/stderr") as url:
        print(f"serving {MODEL} at {url}; Ctrl-C to stop", file=sys.stderr, flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
