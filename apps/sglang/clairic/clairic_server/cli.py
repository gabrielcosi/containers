"""Command-line launcher for the Clairic HTTP server."""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import tempfile
from pathlib import Path

SERVER_ARGS = {"model_path", "runtime_archive", "port", "pool_size", "max_length"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="clairic-server",
        description="Serve Cloudflare's clairic-flash checkpoint on SGLang.",
    )
    p.add_argument("--model-path", required=True, help="Directory holding the model weights and Clairic head.")
    p.add_argument(
        "--runtime-archive",
        required=True,
        help="Tar archive holding clairic_runtime and clairic_model.py, unpacked to a temporary directory at startup.",
    )
    p.add_argument("--port", type=int, required=True, help="HTTP bind port.")
    p.add_argument(
        "--pool-size",
        type=int,
        required=True,
        help="Requests served at once; each takes one frontend slot on the shared engine.",
    )
    p.add_argument("--max-length", type=int, required=True, help="Longest accepted request in tokens; keep it below --context-length.")
    engine = p.add_argument_group("SGLang engine", "Passed to sglang.Engine; SGLang's defaults apply when omitted.")
    engine.add_argument("--mem-fraction-static", type=float, default=argparse.SUPPRESS)
    engine.add_argument("--max-mamba-cache-size", type=int, default=argparse.SUPPRESS)
    engine.add_argument("--max-running-requests", type=int, default=argparse.SUPPRESS)
    engine.add_argument("--max-total-tokens", type=int, default=argparse.SUPPRESS)
    engine.add_argument("--context-length", type=int, default=argparse.SUPPRESS)
    engine.add_argument("--chunked-prefill-size", type=int, default=argparse.SUPPRESS)
    engine.add_argument("--mamba-ssm-dtype", default=argparse.SUPPRESS)
    engine.add_argument("--disable-prefill-cuda-graph", action="store_true", default=argparse.SUPPRESS)
    engine.add_argument("--sleep-on-idle", action="store_true", default=argparse.SUPPRESS)
    return p


def unpack_runtime(archive: str) -> None:
    """Make the archived Clairic runtime importable here and in SGLang's subprocesses."""
    target = tempfile.mkdtemp(prefix="clairic-runtime-")
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    sys.path.insert(0, target)
    existing = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = f"{target}:{existing}" if existing else target


def main() -> None:
    args = vars(build_parser().parse_args())
    unpack_runtime(args["runtime_archive"])

    import uvicorn

    from clairic_server.engine import ClairicConcurrentService, create_fastapi_app

    service = ClairicConcurrentService.create(
        Path(args["model_path"]).resolve(),
        pool_size=args["pool_size"],
        max_length=args["max_length"],
        engine_kwargs={k: v for k, v in args.items() if k not in SERVER_ARGS},
    )
    app = create_fastapi_app(service)
    try:
        uvicorn.run(app, host="0.0.0.0", port=args["port"], log_level="info")
    finally:
        service.close()


if __name__ == "__main__":
    main()
