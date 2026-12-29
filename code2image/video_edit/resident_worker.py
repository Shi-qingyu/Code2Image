"""Serve a single resident model in its own interpreter and CUDA environment."""

import json
import os
import sys
import traceback
from queue import Queue
from threading import Thread


def _infer(module, job, model):
    if module == "video_edit.assets":
        from . import assets

        if model is None:
            model = assets.load_model(job["config"])
        assets.reconstruct(job, model=model)
        return model

    import torch

    torch.manual_seed(job["seed"])
    with torch.inference_mode():
        if module == "video_edit.planning":
            from .. import vlm_worker
            from . import planning

            if model is None:
                if not torch.cuda.is_available():
                    raise RuntimeError("Local Qwen observations require a visible CUDA device")
                model = vlm_worker.load_local(job["model"])
            planning.run(job, loaded=model)
        elif module == "video_edit.tracking":
            from . import tracking

            if model is None:
                model = tracking.load_model(job)
            tracking.run(job, model=model)
        else:
            raise ValueError(f"Unsupported resident module {module}")
    return model


def _receive(fd, requests):
    # Only an explicit null is graceful shutdown. If the parent disappears,
    # release GPU memory even while the inference thread is still running.
    with os.fdopen(fd, "rb") as stream:
        for line in stream:
            if line == b"null\n":
                requests.put(None)
                return
            requests.put(line)
    os._exit(1)


def serve(module, read_job, replies):
    os.set_inheritable(read_job, False)
    os.set_inheritable(replies.fileno(), False)
    requests = Queue()
    Thread(target=_receive, args=(read_job, requests), daemon=True).start()
    if module != "video_edit.assets":
        import torch

        torch.set_num_threads(2)
    model = None
    while (line := requests.get()) is not None:
        try:
            model = _infer(module, json.loads(line), model)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - propagate worker errors to the coordinator
            traceback.print_exc()
            error = f"{type(exc).__name__}: {exc}"
            replies.write(json.dumps({"ok": False, "error": error}).encode() + b"\n")
            replies.flush()
            return
        replies.write(b'{"ok":true}\n')
        replies.flush()


if __name__ == "__main__":
    with os.fdopen(int(sys.argv[3]), "wb") as responses:
        serve(sys.argv[1], int(sys.argv[2]), responses)
