# llama-server

Upstream [llama.cpp](https://github.com/ggml-org/llama.cpp)'s CUDA `server` image (`.devops/cuda.Dockerfile`) without the web UI, plus the patches in [`patches/`](patches). It runs `/app/llama-server`. Tested only on the GPUs and models in my [LLMKube models](https://git.xcd.dev/gabrielcosi/home-ops/src/branch/main/kubernetes/apps/ai/llmkube/models); the patches can change with any update. [Issues](https://github.com/gabrielcosi/containers/issues) welcome.

## Patches

- `0001`: `GGML_CUDA_MMVQ_MAX_NVFP4=<n>` sets the largest batch size that uses the MMVQ kernel for NVFP4.
- `0002`: when a request would save a context checkpoint it already holds (same tokens and positions, such as the one it just restored), keeps that one instead of saving the same state again.
