"""The coding server on Modal (https://modal.com): the same FastAPI app as `uvicorn main:app`.

Deploy from the repository root (after `pip install modal` and `modal setup`):

    modal deploy server/modal_app.py

Modal builds the container from the image below: CPU PyTorch, server/requirements.txt, and the
four models downloaded from the Hugging Face Hub into the image, so a cold start reads them from
disk instead of downloading them. The server shuts down after SCALEDOWN seconds without a request
and costs nothing while it is down. The first request after that waits for it to start and load
the models.

The LLM steps (incident filter and second death count) need a Modal secret named `satp-hf` with
one key, HF_TOKEN (a fine-grained token that can only call Inference Providers). Without it the
server still runs, with the action rule as the incident filter and no second count. The day's
LLM call count is kept on a Modal Volume, so the daily limit holds across restarts.
"""

from pathlib import Path

import modal

SERVER = Path(__file__).resolve().parent
SCALEDOWN = 300  # seconds without a request before the container stops

# the same repos as classifiers.TASKS and deaths.DEFAULT_SOURCE, listed here because the image is
# built before the server code is added. A repo missing here still works: the server downloads it
# at each start, which only makes cold starts slower.
MODEL_REPOS = [
    "gw-code-satp/satp-conflibert-perpetrator",
    "gw-code-satp/satp-conflibert-action-type",
    "gw-code-satp/satp-conflibert-target-type",
    "gw-code-satp/satp-flan-t5-large-deaths",
]


def download_models():
    from huggingface_hub import snapshot_download
    for repo in MODEL_REPOS:
        snapshot_download(repo)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")  # CPU only: smaller
    .pip_install_from_requirements(str(SERVER / "requirements.txt"))
    .run_function(download_models)
    .add_local_dir(SERVER, "/root/server",
                   ignore=["__pycache__", "tests", "llm_usage.json", "check_*.py", "make_*.py"])
)
usage = modal.Volume.from_name("satp-llm-usage", create_if_missing=True)
app = modal.App("maoist-conflict-monitor", image=image)


@app.function(
    cpu=2, memory=8192,
    secrets=[modal.Secret.from_name("satp-hf")],
    volumes={"/usage": usage},
    env={"SATP_LLM_USAGE_FILE": "/usage/llm_usage.json"},
    scaledown_window=SCALEDOWN,
    max_containers=1,  # one copy of the models, and one daily-limit counter
    timeout=900,       # a batch of 50 reports with LLM calls can take minutes
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def web():
    import sys
    sys.path.insert(0, "/root/server")
    from main import app as fastapi_app
    return fastapi_app
