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

	t.Run("Server, patched SGLang layers and pypdfium2 import", func(t *testing.T) {
		testhelpers.TestCommandSucceeds(t, ctx, image, nil, "python3", "-c", "import clairic_server.engine, sglang.srt.layers.host_embedding, sglang.srt.layers.clairic_sm120, pypdfium2")
	})
}
