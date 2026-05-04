import torch
import torch.nn as nn
import numpy as np
from model import MNISTNet

# ── Load trained global model ─────────────────────────────────────────────
print("Loading global_model.pth...")
model = MNISTNet()
model.load_state_dict(torch.load("global_model.pth", map_location="cpu"))
model.eval()
print("Model loaded successfully")

# ── Define Part 1: Conv layers only ──────────────────────────────────────
class MNISTNetPart1(nn.Module):
    """Feature extraction — runs on Pi 1"""
    def __init__(self, full_model):
        super().__init__()
        self.conv_layers = full_model.conv_layers

    def forward(self, x):
        return self.conv_layers(x)

# ── Define Part 2: FC layers only ────────────────────────────────────────
class MNISTNetPart2(nn.Module):
    """Classification — runs on Pi 2"""
    def __init__(self, full_model):
        super().__init__()
        self.fc_layers = full_model.fc_layers

    def forward(self, x):
        return self.fc_layers(x)

# ── Create split models ───────────────────────────────────────────────────
part1 = MNISTNetPart1(model)
part2 = MNISTNetPart2(model)
part1.eval()
part2.eval()

# ── Verify split works correctly ──────────────────────────────────────────
print("\nVerifying split model output matches full model...")
dummy_input = torch.randn(1, 1, 28, 28)

with torch.no_grad():
    full_output    = model(dummy_input)
    part1_output   = part1(dummy_input)
    part2_output   = part2(part1_output)

match = torch.allclose(full_output, part2_output, atol=1e-5)
print(f"  Full model output : {full_output.argmax().item()}")
print(f"  Split model output: {part2_output.argmax().item()}")
print(f"  Outputs match     : {match}")

if not match:
    print("WARNING: outputs don't match — check model split!")
else:
    print("Split verified correctly!")

# ── Export Part 1 to ONNX ────────────────────────────────────────────────
print("\nExporting part1.onnx (conv layers for Pi 1)...")
dummy_input_part1 = torch.randn(1, 1, 28, 28)
torch.onnx.export(
    part1,
    dummy_input_part1,
    "part1.onnx",
    export_params=True,
    opset_version=11,
    input_names=["input"],
    output_names=["feature_maps"],
    dynamic_axes={
        "input":        {0: "batch_size"},
        "feature_maps": {0: "batch_size"}
    }
)
print("part1.onnx saved")

# ── Export Part 2 to ONNX ────────────────────────────────────────────────
print("Exporting part2.onnx (fc layers for Pi 2)...")
dummy_input_part2 = part1(dummy_input_part1).detach()
torch.onnx.export(
    part2,
    dummy_input_part2,
    "part2.onnx",
    export_params=True,
    opset_version=11,
    input_names=["feature_maps"],
    output_names=["predictions"],
    dynamic_axes={
        "feature_maps": {0: "batch_size"},
        "predictions":  {0: "batch_size"}
    }
)
print("part2.onnx saved")

# ── Verify ONNX models with ONNX Runtime ─────────────────────────────────
print("\nVerifying ONNX models with ONNX Runtime...")
import onnxruntime as ort

sess1 = ort.InferenceSession("part1.onnx")
sess2 = ort.InferenceSession("part2.onnx")

test_input = np.random.randn(1, 1, 28, 28).astype(np.float32)
feature_maps = sess1.run(None, {"input": test_input})[0]
predictions  = sess2.run(None, {"feature_maps": feature_maps})[0]

print(f"  Part 1 output shape : {feature_maps.shape}")
print(f"  Part 2 output shape : {predictions.shape}")
print(f"  Predicted digit     : {predictions.argmax()}")

# ── Print file sizes ──────────────────────────────────────────────────────
import os
p1_size = os.path.getsize("part1.onnx") / 1024
p2_size = os.path.getsize("part2.onnx") / 1024
print(f"\n  part1.onnx size : {p1_size:.1f} KB")
print(f"  part2.onnx size : {p2_size:.1f} KB")
print(f"  Feature map size: {feature_maps.nbytes / 1024:.3f} KB per image")
print(f"\nConversion complete!")
print(f"Next: copy part1.onnx to Pi 1, part2.onnx to Pi 2")