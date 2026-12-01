package main

import (
	"context"
	"testing"

	"github.com/gabrielcosi/containers/testhelpers"
)

func Test(t *testing.T) {
	ctx := context.Background()
	image := testhelpers.GetTestImage("ghcr.io/gabrielcosi/containers/sglang:rolling")

	t.Run("clairic_server CLI starts", func(t *testing.T) {
		testhelpers.TestCommandSucceeds(t, ctx, image, nil, "python3", "-m", "clairic_server.cli", "--help")
	})

	t.Run("clairic_server passes --sleep-on-idle to SGLang only when set", func(t *testing.T) {
		testhelpers.TestCommandSucceeds(t, ctx, image, nil, "python3", "-c", `
from clairic_server.cli import build_parser
required = ["--model-path", "m", "--runtime-archive", "r", "--port", "1", "--pool-size", "1", "--max-length", "1"]
assert vars(build_parser().parse_args(required + ["--sleep-on-idle"]))["sleep_on_idle"] is True
assert "sleep_on_idle" not in vars(build_parser().parse_args(required))
`)
	})

	t.Run("Server, patched SGLang layers and pypdfium2 import", func(t *testing.T) {
		testhelpers.TestCommandSucceeds(t, ctx, image, nil, "python3", "-c", "import clairic_server.engine, sglang.srt.layers.host_embedding, sglang.srt.layers.clairic_sm120, pypdfium2")
	})

	t.Run("clairic_server serves SGLang metrics", func(t *testing.T) {
		testhelpers.TestCommandSucceeds(t, ctx, image, &testhelpers.ContainerConfig{Env: map[string]string{"PROMETHEUS_MULTIPROC_DIR": "/tmp"}}, "python3", "-c", "from fastapi.testclient import TestClient; from clairic_server.engine import create_fastapi_app; r = TestClient(create_fastapi_app(None)).get('/metrics'); assert r.status_code == 200, r.status_code")
	})

	t.Run("clairic_server answers with System One errors", func(t *testing.T) {
		testhelpers.TestCommandSucceeds(t, ctx, image, &testhelpers.ContainerConfig{Env: map[string]string{"PROMETHEUS_MULTIPROC_DIR": "/tmp"}}, "python3", "-c", `
import sys, types, pydantic
from fastapi.testclient import TestClient
from clairic_server.engine import UnsupportedModelError, create_fastapi_app
errors = types.ModuleType("clairic_runtime.errors")
errors.ClairRequestError = type("ClairRequestError", (Exception,), {})
errors.ClairInferenceError = type("ClairInferenceError", (Exception,), {})
sys.modules.update({"clairic_runtime": types.ModuleType("clairic_runtime"), "clairic_runtime.errors": errors})
ok = {"result": {"answer": 1}}
class Service:
    in_flight = 0
    async def predict_async(self, payload):
        model = payload.get("model")
        if model == "other":
            raise UnsupportedModelError("other")
        if model == "bad":
            pydantic.TypeAdapter(int).validate_python("x")
        if model == "boom":
            raise RuntimeError("boom")
        return ok
c = TestClient(create_fastapi_app(Service()), raise_server_exceptions=False)
app_json = {"Content-Type": "application/json"}
for method, path, headers, body, status, code in [
    ("POST", "/v1/systemone", app_json, b"{", 400, "invalid_json"),
    ("POST", "/v1/systemone", app_json, '{"text": "a"}'.encode("utf-16"), 400, "invalid_json"),
    ("POST", "/v1/systemone", app_json, b'{"model": "ok", "model": "ok"}', 400, "invalid_json"),
    ("POST", "/v1/systemone", app_json, b'{"x": NaN}', 400, "invalid_json"),
    ("POST", "/v1/systemone", app_json, b"[]", 400, "invalid_json"),
    ("POST", "/v1/systemone", app_json, b'{"model": "bad"}', 422, "invalid_request"),
    ("POST", "/v1/systemone", app_json, b'{"model": "other"}', 422, "unsupported_model"),
    ("POST", "/v1/systemone", app_json, b'{"model": "boom"}', 500, "internal_error"),
    ("GET", "/v1/systemone", {}, None, 405, "method_not_allowed"),
    ("POST", "/systemone", app_json, b"{}", 404, "not_found"),
    ("GET", "/docs", {}, None, 404, "not_found"),
    ("GET", "/redoc", {}, None, 404, "not_found"),
    ("GET", "/openapi.json", {}, None, 404, "not_found"),
]:
    r = c.request(method, path, headers=headers, content=body)
    assert (r.status_code, r.json()["error"]["code"], r.headers.get("X-System-One-Error-Code")) == (status, code, code), (path, r.status_code, r.text)
    assert r.headers.get("X-Request-Id") == r.json()["request_id"], r.headers
assert c.get("/v1/systemone").headers.get("Allow") == "POST"
r = c.post("/v1/systemone", json={"model": "ok"})
assert (r.status_code, r.json()) == (200, ok), r.text
assert c.get("/metrics").headers.get("X-Request-Id")
`)
	})
}
