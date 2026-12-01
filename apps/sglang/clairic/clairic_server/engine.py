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
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import torch
from fastapi import Request

MAGIC_HI = 248319
MAGIC_LO = 248318
TAG_BASE = 240000
VISION_END_TOKEN_ID = 248054


class UnsupportedModelError(ValueError):
    """The request names a model this server does not serve."""


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate object key")
    return obj


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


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
    ) -> None:
        self.sgl_engine = sgl_engine
        self.head_config = head_config
        self.tokenizer = tokenizer
        self.eos = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))

        self._slot_counter = itertools.count(1000)
        self._warmed_prefixes: OrderedDict[tuple[Any, ...], bool] = OrderedDict()
        self._warmup_locks: dict[tuple[Any, ...], asyncio.Lock] = {}
        self.warmup_hits = 0
        self.warmup_runs = 0

    @classmethod
    def load(cls, model_dir: Path, engine_kwargs: dict[str, Any]) -> SGLangClairicEngine:
        import importlib.util

        import sglang as sgl
        from transformers import AutoTokenizer

        if importlib.util.find_spec("sglang.srt.layers.clairic_sm120") is None:
            raise RuntimeError("SGLang lacks the clairic_sm120 readout hook")
        # The scheduler's readout hook loads the head weights from here.
        os.environ["CLAIRIC_HEAD_DIR"] = str(model_dir)

        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        head_config = json.loads((model_dir / "clair_head_config.json").read_text())
        sgl_engine = sgl.Engine(
            model_path=str(model_dir),
            dtype="bfloat16",
            log_level="warning",
            **{**engine_kwargs, "enable_metrics": True},
        )
        return cls(sgl_engine, head_config, tokenizer)

    def begin_request(self) -> None:
        return None

    async def end_request(self) -> None:
        return None

    async def _maybe_warmup_prefixes(
        self,
        sequences: list[list[int]],
        media_list: list[Any],
        salts: list[str],
    ) -> None:
        if len(sequences) < 2:
            return

        groups: dict[tuple[str, str], list[int]] = {}
        for idx, seq in enumerate(sequences):
            salt = salts[idx]
            mdig = _media_digest(media_list[idx])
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
            sample_media = media_list[indices[0]]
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
        input_ids: list[list[int]],
        image_data: list[Any],
        sampling_params: list[dict[str, Any]],
        rid: list[str],
        cache_salt: list[str],
        return_logprob: bool,
        logprob_start_len: int,
        token_ids_logprob: list[int],
    ) -> list[Any]:
        """Takes the batched keyword arguments `clairic_runtime.batch_completion` passes."""
        if not input_ids:
            return []
        await self._maybe_warmup_prefixes(input_ids, image_data, cache_salt)
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "sampling_params": sampling_params,
            "rid": rid,
            "cache_salt": cache_salt,
            "return_logprob": return_logprob,
            "logprob_start_len": logprob_start_len,
            # One list per sequence, so a batch of one is not read as a flat List[int].
            "token_ids_logprob": [list(token_ids_logprob) for _ in input_ids],
        }
        if any(image_data):
            gen_kwargs["image_data"] = [m if m is not None else [] for m in image_data]
        return await self.sgl_engine.async_generate(**gen_kwargs)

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
            expanded = cm.expand_output(
                compact,
                item,
                bins=self.head_config["bins"],
                estimate_lexical=self.head_config["estimate_lexical"],
                span_trim=self.head_config["span_trim"],
                number_groups=self.head_config["number_groups"],
                number_pointer=self.head_config["number_pointer"],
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

    public_name = "clairic-flash"
    _model_selectors = {public_name, f"@cf/cloudflare/{public_name}"}

    def __init__(self, engine: SGLangClairicEngine, slots: list[Any]) -> None:
        self.engine = engine
        self.slots = slots
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        for slot in slots:
            self._queue.put_nowait(slot)
        self.in_flight = 0

    @classmethod
    def create(
        cls,
        model_dir: Path,
        *,
        pool_size: int,
        max_length: int,
        engine_kwargs: dict[str, Any],
    ) -> ClairicConcurrentService:
        from transformers import AutoProcessor, AutoTokenizer

        from clairic_runtime import model as cm
        from clairic_runtime.backend import ClairicFlashModel, validate_eos
        from clairic_runtime.settings import RuntimeSettings

        validate_eos(model_dir, AutoTokenizer.from_pretrained(model_dir, local_files_only=True))
        engine = SGLangClairicEngine.load(model_dir, engine_kwargs)
        settings = RuntimeSettings(
            model_path=str(model_dir),
            version="1",
            model_id=cls.public_name,
            max_length=max_length,
            max_concurrency=1,
        )

        # Instantiate a dedicated Rust tokenizer & processor per frontend slot so concurrent
        # slot._encoder worker threads share zero mutable tokenizer or image-processor state.
        slots = []
        for _ in range(pool_size):
            slot_tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            slot_processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
            slot_processor.tokenizer = slot_tokenizer
            cm.configure_image_processor(slot_processor, 1600000)
            if getattr(slot_processor, "image_token_id", None) is None:
                slot_processor.image_token_id = slot_tokenizer.convert_tokens_to_ids(
                    slot_processor.image_token
                )
            slots.append(
                ClairicFlashModel(engine, slot_tokenizer, slot_processor, settings, engine.head_config)
            )

        return cls(engine, slots)

    async def predict_async(self, request: Mapping[str, Any] | Any) -> dict[str, Any]:
        from clairic_model import _request
        from clairic_runtime.api import serialize_response

        validated = _request(request)
        if validated.model is not None and validated.model not in self._model_selectors:
            raise UnsupportedModelError(
                f"Unsupported model '{validated.model}'. Use '{self.public_name}'."
            )
        self.in_flight += 1
        try:
            slot = await self._queue.get()
            try:
                output = await slot.predict_async(validated)
                return serialize_response(validated, output, self.public_name)
            finally:
                self._queue.put_nowait(slot)
        finally:
            self.in_flight -= 1

    def close(self) -> None:
        for slot in self.slots:
            slot._encoder.shutdown(wait=False, cancel_futures=True)
        self.engine.shutdown()


def create_fastapi_app(service: ClairicConcurrentService) -> Any:
    """Create a production ASGI HTTP application exposing System One extraction at `/v1/systemone`, plus `/health`, `/idle`, and `/metrics`.

    Errors use System One's envelope and `X-System-One-Error-Code` header; every response carries `X-Request-Id`.
    """
    from fastapi import FastAPI, Response
    from fastapi.responses import JSONResponse
    from sglang.srt.entrypoints.server_utils import add_prometheus_middleware
    from starlette.exceptions import HTTPException

    app = FastAPI(title="Clairic server", docs_url=None, redoc_url=None, openapi_url=None)

    def error(request: Request, status: int, code: str, message: str, headers: Mapping[str, str] | None = None) -> JSONResponse:
        rid = request.state.request_id
        return JSONResponse(
            {"error": {"code": code, "message": message, "request_id": rid}, "request_id": rid},
            status_code=status,
            headers={**(headers or {}), "X-System-One-Error-Code": code, "X-Request-Id": rid},
        )

    @app.middleware("http")
    async def request_id(request: Request, call_next: Any) -> Response:
        request.state.request_id = uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-Id"] = request.state.request_id
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "internal_error")
        return error(request, exc.status_code, code, str(exc.detail), exc.headers)

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:
        return error(request, 500, "internal_error", "Internal server error.")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": service.public_name,
            "pool_size": len(service.slots),
            "prefix_warmup_runs": service.engine.warmup_runs,
            "prefix_warmup_hits": service.engine.warmup_hits,
        }

    @app.get("/idle")
    async def idle() -> Response:
        return Response(status_code=200 if service.in_flight == 0 else 503)

    @app.post("/v1/systemone")
    async def extract_endpoint(request: Request) -> Any:
        try:
            payload = json.loads(
                (await request.body()).decode("utf-8"),
                object_pairs_hook=_unique_keys,
                parse_constant=_reject_constant,
            )
        except (ValueError, RecursionError):
            payload = None
        if not isinstance(payload, dict):
            return error(request, 400, "invalid_json", "Request body must be a JSON object.")

        from pydantic import ValidationError
        from clairic_runtime.errors import ClairInferenceError, ClairRequestError

        try:
            return await service.predict_async(payload)
        except UnsupportedModelError as exc:
            return error(request, 422, "unsupported_model", str(exc))
        except (ClairRequestError, ValidationError) as exc:
            return error(request, 422, "invalid_request", str(exc))
        except ClairInferenceError as exc:
            return error(request, 500, "internal_error", str(exc))

    add_prometheus_middleware(app)
    return app
