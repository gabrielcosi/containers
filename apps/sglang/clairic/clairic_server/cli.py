"""Command-line launcher for the Clairic HTTP server."""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import uvicorn

from clairic_server.engine import ClairicConcurrentService, create_fastapi_app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="clairic-server",
        description="Serve a Cloudflare Clairic checkpoint on SGLang.",
    )
    p.add_argument(
        "--model-path",
        required=True,
        help="Local directory or Hugging Face snapshot path containing model weights and Clairic runtime sidecars.",
    )
    p.add_argument(
        "--head-source-path",
        default=None,
        help="Optional directory providing clair_head.safetensors, BF16 lm_head.weight, and clairic_runtime (defaults to --model-path).",
    )
    p.add_argument("--host", default="0.0.0.0", help="HTTP bind address.")
    p.add_argument("--port", type=int, default=8000, help="HTTP bind port.")
    p.add_argument(
        "--pool-size",
        type=int,
        default=24,
        help="Requests served at once; each takes one frontend slot on the shared engine.",
    )
    p.add_argument("--dtype", default="bfloat16", help="SGLang model dtype.")
    p.add_argument("--quantization", default=None, help="Optional explicit SGLang quantization override.")
    p.add_argument(
        "--kv-cache-dtype",
        default="auto",
        help="KV cache dtype.",
    )
    p.add_argument(
        "--mem-fraction-static",
        type=float,
        default=0.80,
        help="Fraction of GPU memory SGLang reserves for weights and caches.",
    )
    p.add_argument(
        "--max-mamba-cache-size",
        type=int,
        default=180,
        help="Gated DeltaNet state slots; a running request with the radix cache uses five.",
    )
    p.add_argument(
        "--max-running-requests",
        type=int,
        default=48,
        help="Maximum concurrent GPU sequences scheduled per continuous-batching step.",
    )
    p.add_argument("--context-length", type=int, default=65536, help="Maximum context length in tokens.")
    p.add_argument(
        "--chunked-prefill-size",
        type=int,
        default=16384,
        help="Maximum prefill tokens processed per scheduling chunk.",
    )
    p.add_argument(
        "--disable-radix-cache",
        action="store_true",
        help="Disable the radix prefix cache.",
    )
    p.add_argument("--disable-prefix-warmup", action="store_true", help="Disable intra-request shared prefix pre-warming.")
    p.add_argument("--max-length", type=int, default=65_273, help="Longest accepted request in tokens; keep it below --context-length.")
    p.add_argument("--max-total-tokens", type=int, default=None, help="KV cache size in tokens.")
    p.add_argument("--mamba-ssm-dtype", default=None, help="Gated DeltaNet recurrent state dtype.")
    p.add_argument("--disable-prefill-cuda-graph", action="store_true", help="Run prefill without CUDA graphs.")
    p.add_argument(
        "--runtime-archive",
        default=None,
        help="Tar archive holding clairic_runtime and clairic_model.py, unpacked to a temporary directory at startup.",
    )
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
    args = build_parser().parse_args()
    if args.runtime_archive:
        unpack_runtime(args.runtime_archive)
    model_dir = Path(args.model_path).resolve()
    head_dir = Path(args.head_source_path).resolve() if args.head_source_path else model_dir

    service = ClairicConcurrentService.create(
        model_dir,
        head_source_path=head_dir,
        pool_size=args.pool_size,
        dtype=args.dtype,
        quantization=args.quantization,
        kv_cache_dtype=args.kv_cache_dtype,
        mem_fraction_static=args.mem_fraction_static,
        max_mamba_cache_size=args.max_mamba_cache_size,
        max_running_requests=args.max_running_requests,
        context_length=args.context_length,
        chunked_prefill_size=args.chunked_prefill_size,
        disable_radix_cache=args.disable_radix_cache,
        enable_prefix_warmup=not (args.disable_prefix_warmup or args.disable_radix_cache),
        disable_prefill_cuda_graph=args.disable_prefill_cuda_graph,
        max_length=args.max_length,
        extra_engine_kwargs={
            k: v
            for k, v in {
                "max_total_tokens": args.max_total_tokens,
                "mamba_ssm_dtype": args.mamba_ssm_dtype,
            }.items()
            if v is not None
        },
    )
    app = create_fastapi_app(service)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        service.close()


if __name__ == "__main__":
    main()
