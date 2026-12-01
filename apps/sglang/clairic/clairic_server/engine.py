"""SGLang serving engine and HTTP application for Cloudflare Clairic checkpoints.

`SGLangClairicEngine` drives `sglang.Engine`. Typed readouts run in the scheduler through the
`clairic_sm120` LogitsProcessor hook (patch 0002), which hands a compact FP32 vector back via
`/dev/shm`. `ClairicConcurrentService` multiplexes Cloudflare's `clairic_runtime` request
orchestrators onto that engine through an `asyncio.Queue` of frontend slots.

Adapted from geudrik/clairic-sm120-serve (Apache-2.0).
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import torch

MAGIC_HI = 248319
MAGIC_LO = 248318
TAG_BASE = 240000
VISION_END_TOKEN_ID = 248054


def _common_prefix_ids(seqs: list[list[int]]) -> list[int]:
    if not seqs:
        return []
    first, last = min(seqs), max(seqs)
    limit = min(len(first), len(last))
    for idx in range(limit):
        if first[idx] != last[idx]:
            return first[:idx]
    return first[:limit]


def _media_digest(media: Any) -> str:
    if not media:
        return "text"
    if isinstance(media, list):
        parts = []
        for item in media:
            if isinstance(item, dict) and "clair_media_digest" in item:
                parts.append(str(item["clair_media_digest"]))
            else:
                parts.append(str(id(item)))
        return "|".join(parts)
    return str(id(media))


class SGLangClairicEngine:
    """Concurrent SGLang backend implementing `clairic_runtime`'s complete engine contract."""

    def __init__(
        self,
        sgl_engine: Any,
        head_config: dict[str, Any],
        tokenizer: Any,
        *,
        enable_prefix_warmup: bool = True,
    ) -> None:
        self.sgl_engine = sgl_engine
        self.head_config = head_config
        self.tokenizer = tokenizer
        self.backbone = None
        self.head = None
        self.device = torch.device("cuda")
        self.eos = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.enable_prefix_warmup = enable_prefix_warmup

        self._slot_counter = itertools.count(1000)
        self._warmed_prefixes: OrderedDict[tuple[Any, ...], bool] = OrderedDict()
        self._warmup_locks: dict[tuple[Any, ...], asyncio.Lock] = {}
        self.warmup_hits = 0
        self.warmup_runs = 0
        self.read_typed_calls = 0
        self.read_typed_compact_bytes_min = 0
        self.read_typed_compact_bytes_max = 0
        self.read_typed_compact_bytes_total = 0

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        head_source_path: str | Path | None = None,
        dtype: str = "bfloat16",
        quantization: str | None = None,
        kv_cache_dtype: str = "auto",
        mem_fraction_static: float = 0.80,
        max_mamba_cache_size: int | None = 180,
        max_running_requests: int | None = 48,
        context_length: int = 65536,
        chunked_prefill_size: int = 16384,
        disable_prefill_cuda_graph: bool = False,
        disable_radix_cache: bool = False,
        speculative_algorithm: str | None = None,
        speculative_num_steps: int | None = None,
        speculative_eagle_topk: int | None = None,
        speculative_num_draft_tokens: int | None = None,
        enable_prefix_warmup: bool = True,
        extra_engine_kwargs: dict[str, Any] | None = None,
    ) -> SGLangClairicEngine:
        import sglang as sgl
        from transformers import AutoTokenizer

        model_dir = Path(model_path).resolve()
        head_dir = Path(head_source_path).resolve() if head_source_path else model_dir
        import importlib.util

        if importlib.util.find_spec("sglang.srt.layers.clairic_sm120") is None:
            raise RuntimeError("SGLang lacks the clairic_sm120 readout hook")
        # The scheduler process imports clairic_runtime from the head directory.
        os.environ["CLAIRIC_HEAD_DIR"] = str(head_dir)
        existing_py = os.environ.get("PYTHONPATH", "")
        if str(head_dir) not in existing_py.split(":"):
            os.environ["PYTHONPATH"] = f"{head_dir}:{existing_py}" if existing_py else str(head_dir)

        tokenizer = AutoTokenizer.from_pretrained(head_dir, local_files_only=True)
        head_config = json.loads((head_dir / "clair_head_config.json").read_text())

        engine_kwargs: dict[str, Any] = {
            "model_path": str(model_dir),
            "dtype": dtype,
            "kv_cache_dtype": kv_cache_dtype,
            "mem_fraction_static": mem_fraction_static,
            "context_length": context_length,
            "chunked_prefill_size": chunked_prefill_size,
            "disable_prefill_cuda_graph": disable_prefill_cuda_graph,
            "disable_radix_cache": disable_radix_cache,
            "trust_remote_code": False,
            "log_level": "warning",
        }
        if quantization is not None:
            engine_kwargs["quantization"] = quantization
        if max_mamba_cache_size is not None:
            engine_kwargs["max_mamba_cache_size"] = max_mamba_cache_size
        if max_running_requests is not None:
            engine_kwargs["max_running_requests"] = max_running_requests
        if speculative_algorithm is not None:
            engine_kwargs["speculative_algorithm"] = speculative_algorithm
            if speculative_num_steps is not None:
                engine_kwargs["speculative_num_steps"] = speculative_num_steps
            if speculative_eagle_topk is not None:
                engine_kwargs["speculative_eagle_topk"] = speculative_eagle_topk
            if speculative_num_draft_tokens is not None:
                engine_kwargs["speculative_num_draft_tokens"] = speculative_num_draft_tokens
        if extra_engine_kwargs:
            engine_kwargs.update(extra_engine_kwargs)

        sgl_engine = sgl.Engine(**engine_kwargs)
        return cls(
            sgl_engine,
            head_config,
            tokenizer,
            enable_prefix_warmup=enable_prefix_warmup and (not disable_radix_cache),
        )

    def begin_request(self) -> None:
        return None

    async def end_request(self) -> None:
        return None

    async def _maybe_warmup_prefixes(
        self,
        sequences: list[list[int]],
        media_list: list[Any],
        salts: list[str] | None,
    ) -> None:
        if not self.enable_prefix_warmup or len(sequences) < 2 or not salts:
            return

        groups: dict[tuple[str, str], list[int]] = {}
        for idx, seq in enumerate(sequences):
            salt = salts[idx]
            mdig = _media_digest(media_list[idx] if media_list else None)
            groups.setdefault((salt, mdig), []).append(idx)

        warmup_coros = []
        for (salt, mdig), indices in groups.items():
            if len(indices) < 2:
                continue
            group_seqs = [sequences[i] for i in indices]
            prefix = _common_prefix_ids(group_seqs)
            min_len = min(len(s) for s in group_seqs)
            warm_len = min(len(prefix), min_len - 1)
            if warm_len < 128:
                continue
            sample_media = media_list[indices[0]] if media_list else None
            if sample_media:
                # Never truncate inside `<|vision_start|>...<|vision_end|>`
                last_vis_end = -1
                for pos in range(warm_len - 1, -1, -1):
                    if prefix[pos] == VISION_END_TOKEN_ID:
                        last_vis_end = pos + 1
                        break
                # Ensure all vision_end tokens present in full sequence are inside prefix[:warm_len]
                total_vis_ends = group_seqs[0].count(VISION_END_TOKEN_ID)
                prefix_vis_ends = prefix[:warm_len].count(VISION_END_TOKEN_ID)
                if prefix_vis_ends < total_vis_ends or last_vis_end <= 0:
                    continue

            warm_ids = prefix[:warm_len]
            key = (salt, mdig, warm_len, hash(tuple(warm_ids[:: max(1, warm_len // 32)])))
            if key in self._warmed_prefixes:
                self._warmed_prefixes.move_to_end(key)
                self.warmup_hits += 1
                continue

            async def _run_one(
                w_key: tuple[Any, ...],
                w_ids: list[int],
                w_media: Any,
                w_salt: str,
            ) -> None:
                lock = self._warmup_locks.setdefault(w_key, asyncio.Lock())
                async with lock:
                    if w_key in self._warmed_prefixes:
                        self.warmup_hits += 1
                        return
                    await self.sgl_engine.async_generate(
                        input_ids=[w_ids],
                        image_data=[w_media] if w_media else None,
                        sampling_params=[
                            {
                                "temperature": 0,
                                "max_new_tokens": 1,
                                "stop_token_ids": [self.eos],
                            }
                        ],
                        return_logprob=False,
                        cache_salt=[w_salt],
                    )
                    self._warmed_prefixes[w_key] = True
                    while len(self._warmed_prefixes) > 512:
                        evicted, _ = self._warmed_prefixes.popitem(last=False)
                        self._warmup_locks.pop(evicted, None)
                    self.warmup_runs += 1

            warmup_coros.append(_run_one(key, warm_ids, sample_media, salt))

        if warmup_coros:
            await asyncio.gather(*warmup_coros)

    async def async_generate(
        self,
        *,
        input_ids: list[int] | list[list[int]],
        image_data: Any = None,
        sampling_params: dict[str, Any] | list[dict[str, Any]],
        rid: Any = None,
        cache_salt: str | list[str] | None = None,
        return_logprob: bool = True,
        logprob_start_len: int = -1,
        token_ids_logprob: list[int] | None = None,
        **kwargs: Any,
    ) -> Any:
        if not input_ids:
            return []
        single = isinstance(input_ids[0], int)
        sequences: list[list[int]] = [input_ids] if single else input_ids  # type: ignore[list-item]
        size = len(sequences)
        if size == 0:
            return []

        params_list = (
            [sampling_params] * size
            if isinstance(sampling_params, dict)
            else list(sampling_params)
        )
        media_list = (
            [image_data]
            if single
            else (list(image_data) if image_data is not None else [None] * size)
        )
        has_any_media = any(bool(m) for m in media_list)
        rids_list = [rid] if single else (list(rid) if rid is not None else None)
        salts_list = (
            [cache_salt] * size
            if isinstance(cache_salt, str)
            else (list(cache_salt) if cache_salt is not None else None)
        )

        await self._maybe_warmup_prefixes(sequences, media_list, salts_list)

        # Broadcast token_ids_logprob explicitly to List[List[int]] of length `size`
        # so batch size N=1 or N=2 is never ambiguous with List[int].
        per_seq_token_ids_lp = (
            [list(token_ids_logprob) for _ in range(size)]
            if token_ids_logprob is not None
            else None
        )

        gen_kwargs: dict[str, Any] = {
            "input_ids": sequences,
            "sampling_params": params_list,
            "return_logprob": return_logprob,
            "logprob_start_len": logprob_start_len,
        }
        if has_any_media:
            gen_kwargs["image_data"] = [m if m is not None else [] for m in media_list]
        if rids_list is not None:
            gen_kwargs["rid"] = rids_list
        if per_seq_token_ids_lp is not None:
            gen_kwargs["token_ids_logprob"] = per_seq_token_ids_lp
        if salts_list is not None:
            gen_kwargs["cache_salt"] = salts_list

        outputs = await self.sgl_engine.async_generate(**gen_kwargs)
        return outputs[0] if single else outputs

    async def read_typed(self, item: Any, media: Any = None) -> dict[str, dict[str, Any]]:
        from clairic_runtime import model as cm

        # Full 16-bit PID namespace (max 65535 * 800,000 + 799,999 = 52.43e9 < 240000**2 = 57.6e9)
        slot_tag = ((os.getpid() & 0xFFFF) * 800_000) + (next(self._slot_counter) % 800_000)
        tag_tokens = [MAGIC_HI, MAGIC_LO, slot_tag // TAG_BASE, slot_tag % TAG_BASE]
        req_path = Path(f"/dev/shm/clairic_head_{slot_tag}.json")
        out_path = Path(f"/dev/shm/clairic_head_{slot_tag}.pt")
        layout = cm.prediction_layout(item)
        req_path.write_text(json.dumps(layout))
        try:
            gen_kwargs: dict[str, Any] = {
                "input_ids": [list(item.input_ids)],
                "sampling_params": [
                    {
                        "temperature": 0,
                        "max_new_tokens": 1,
                        "stop_token_ids": [self.eos],
                    }
                ],
                "return_logprob": True,
                "logprob_start_len": -1,
                "token_ids_logprob": [tag_tokens],
                "cache_salt": [f"typed-{slot_tag}"],
            }
            if media:
                gen_kwargs["image_data"] = [media]
            await self.sgl_engine.async_generate(**gen_kwargs)

            if not out_path.exists():
                raise RuntimeError(
                    f"SGLang worker hook did not materialize ClairicHead output for tag {slot_tag}"
                )
            compact = torch.load(out_path, map_location="cpu", weights_only=True)
            c_bytes = int(compact.numel() * compact.element_size())
            self.read_typed_calls += 1
            self.read_typed_compact_bytes_total += c_bytes
            if self.read_typed_compact_bytes_min == 0 or c_bytes < self.read_typed_compact_bytes_min:
                self.read_typed_compact_bytes_min = c_bytes
            if c_bytes > self.read_typed_compact_bytes_max:
                self.read_typed_compact_bytes_max = c_bytes
            expanded = cm.expand_output(
                compact,
                item,
                bins=int(self.head_config.get("bins", 256)),
                estimate_lexical=bool(self.head_config.get("estimate_lexical", False)),
                span_trim=bool(self.head_config.get("span_trim", False)),
                number_groups=bool(self.head_config.get("number_groups", False)),
                number_pointer=bool(self.head_config.get("number_pointer", False)),
            )
            return cm.decode_record(expanded, item, self.tokenizer)
        finally:
            req_path.unlink(missing_ok=True)
            out_path.unlink(missing_ok=True)

    def shutdown(self) -> None:
        if self.sgl_engine is not None:
            self.sgl_engine.shutdown()
            self.sgl_engine = None


class ClairicConcurrentService:
    """Clairic frontend slots sharing one SGLang engine."""

    def __init__(
        self,
        engine: SGLangClairicEngine,
        slots: list[Any],
        public_name: str = "clairic",
        model_id: str = "clairic-27b",
    ) -> None:
        self.engine = engine
        self.slots = slots
        self.public_name = public_name
        self._queue: asyncio.Queue[Any] | None = None
        self.in_flight = 0
        self._model_selectors = {
            public_name,
            model_id,
            f"@cf/cloudflare/{public_name}",
            f"@cf/cloudflare/{model_id}",
        }

    def _get_queue(self) -> asyncio.Queue[Any]:
        if self._queue is None:
            self._queue = asyncio.Queue()
            for s in self.slots:
                self._queue.put_nowait(s)
        return self._queue

    @classmethod
    def create(
        cls,
        model_path: str | Path,
        *,
        head_source_path: str | Path | None = None,
        pool_size: int = 32,
        max_length: int = 65_273,
        **engine_kwargs: Any,
    ) -> ClairicConcurrentService:
        from transformers import AutoProcessor, AutoTokenizer

        head_dir = Path(head_source_path).resolve() if head_source_path else Path(model_path).resolve()
        if str(head_dir) not in sys.path:
            sys.path.insert(0, str(head_dir))

        from clairic_runtime import model as cm
        from clairic_runtime.backend import validate_eos
        from clairic_runtime.large import Clairic27BModel, ClairicFlashModel
        from clairic_runtime.settings import RuntimeSettings

        validate_eos(head_dir, AutoTokenizer.from_pretrained(head_dir, local_files_only=True))
        engine = SGLangClairicEngine.load(
            model_path,
            head_source_path=head_dir,
            **engine_kwargs,
        )
        head_config = engine.head_config
        large = int(head_config["hidden_size"]) == 5120
        model_id = "clairic-27b" if large else "clairic-flash"
        implementation = Clairic27BModel if large else ClairicFlashModel
        settings = RuntimeSettings(
            model_path=str(head_dir),
            version="1",
            model_id=model_id,
            max_length=max_length,
            max_concurrency=1,  # 1 per isolated frontend slot preserves 27B list-gating & PO views!
        )

        # Instantiate a dedicated Rust tokenizer & processor per frontend slot so concurrent
        # slot._encoder worker threads share zero mutable tokenizer or image-processor state.
        slots = []
        for _ in range(pool_size):
            slot_tokenizer = AutoTokenizer.from_pretrained(head_dir, local_files_only=True)
            slot_processor = AutoProcessor.from_pretrained(head_dir, local_files_only=True)
            slot_processor.tokenizer = slot_tokenizer
            cm.configure_image_processor(slot_processor, 1600000)
            if getattr(slot_processor, "image_token_id", None) is None:
                slot_processor.image_token_id = slot_tokenizer.convert_tokens_to_ids(
                    slot_processor.image_token
                )
            slot = implementation(
                engine,
                slot_tokenizer,
                slot_processor,
                settings,
                head_config,
            )
            slots.append(slot)

        return cls(engine, slots, public_name="clairic" if large else "clairic-flash", model_id=model_id)

    async def predict_async(self, request: Mapping[str, Any] | Any) -> dict[str, Any]:
        from clairic_model import _request
        from clairic_runtime.api import serialize_response
        from clairic_runtime.errors import ClairRequestError

        validated = _request(request)
        if validated.model is not None and validated.model not in self._model_selectors:
            raise ClairRequestError(
                f"Unsupported model '{validated.model}'. Use '{self.public_name}'."
            )
        self.in_flight += 1
        try:
            q = self._get_queue()
            slot = await q.get()
            try:
                output = await slot.predict_async(validated)
                return serialize_response(validated, output, self.public_name)
            finally:
                q.put_nowait(slot)
        finally:
            self.in_flight -= 1

    def close(self) -> None:
        for slot in self.slots:
            slot._encoder.shutdown(wait=False, cancel_futures=True)
        self.engine.shutdown()


def create_fastapi_app(service: ClairicConcurrentService) -> Any:
    """Create a production ASGI HTTP application exposing `/v1/extract`, `/systemone`, `/health`, and `/idle`."""
    from fastapi import FastAPI, HTTPException, Response

    app = FastAPI(title="Clairic server")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": service.public_name,
            "pool_size": len(service.slots),
            "prefix_warmup_runs": service.engine.warmup_runs,
            "prefix_warmup_dedup_key_hits": service.engine.warmup_hits,
            "prefix_warmup_hits": service.engine.warmup_hits,
        }

    @app.get("/idle")
    async def idle() -> Response:
        return Response(status_code=200 if service.in_flight == 0 else 503)

    @app.post("/v1/extract")
    @app.post("/systemone")
    async def extract_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        from pydantic import ValidationError
        from clairic_runtime.errors import ClairInferenceError, ClairRequestError

        try:
            return await service.predict_async(payload)
        except (ClairRequestError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ClairInferenceError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app
