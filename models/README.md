# ONNX Model Weights

Download `shadow_removal_sd7k_hybrid.onnx` (~106.6 MB) from the [GitHub Releases](https://github.com/devreonid/DocShadowCleaner/releases) page and place it here:

```text
models/shadow_removal_sd7k_hybrid.onnx
```

Because the ONNX checkpoint exceeds GitHub's 100 MB standard push limit, `*.onnx` files are excluded by `.gitignore`. You can also set the `DOCSHADOW_ONNX_PATH` environment variable to point to a custom model path.
