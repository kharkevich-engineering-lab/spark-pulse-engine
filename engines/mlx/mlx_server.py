"""mlx_lm.server for one run: one model, and ready once it is loaded.

Frozen into a program with PyInstaller (see README, "MLX on a Mac"). Upstream's
server is a development server for whoever sits at the Mac, and differs from an
engine Spark Pulse can run in three ways, each changed here:

* it answers before its model is loaded, so a 40 GB model reads as ready within
  a second. `/health` is 503 here until the load is done;
* a model that cannot be loaded leaves it up and useless. Here it exits, and
  its log says why;
* it loads whatever model a request names, dropping its own. Here a request for
  any other model, or for an adapter, is a 404, and only this one is listed.

It reaches into mlx_lm.server's classes, which upstream does not promise to
keep. requirements.txt pins the version, and smoke_test.py checks each point.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import threading

# The model is on the Mac before the run starts. Read when the hub's library is
# imported, so it is set first.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from mlx_lm import server  # noqa: E402

_loaded = threading.Event()


class OneModel(server.ModelProvider):
    def load(self, model_path, adapter_path=None, draft_model_path=None):
        if not _loaded.is_set():  # the server's own first load
            try:
                answer = super().load(model_path, adapter_path, draft_model_path)
            except BaseException:
                logging.exception("could not load %s", self.cli_args.model)
                logging.shutdown()
                # From a thread, with the HTTP server in the main one.
                os._exit(1)
            _loaded.set()
            logging.info("Loaded %s", self.cli_args.model)
            return answer
        if model_path not in ("default_model", self.cli_args.model) or adapter_path:
            raise ValueError(f"this server has one model, {self.cli_args.model}")
        if draft_model_path not in (None, "default_model", self.cli_args.draft_model):
            raise ValueError("this server loads no other draft model")
        return super().load("default_model", None, "default_model")


def _is_healthy(self) -> bool:
    return _loaded.is_set() and self.generation_available()


def _models(self) -> None:
    self._set_completion_headers(200)
    self.end_headers()
    model = self.response_generator.cli_args.model
    listed = [{"id": model, "object": "model", "created": self.created}]
    self.wfile.write(json.dumps({"object": "list", "data": listed}).encode())
    self.wfile.flush()


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    server.ModelProvider = OneModel
    server.ResponseGenerator.is_healthy = property(_is_healthy)
    server.APIHandler.handle_models_request = _models
    server.main()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
