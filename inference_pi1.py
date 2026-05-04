import socket
import numpy as np
import onnxruntime as ort
import time
import struct
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ── Config ────────────────────────────────────────────────────────────────
PI2_IP        = "192.168.137.250"   # Pi 2's IP — update if network changes
PI2_PORT      = 9999
PART1_MODEL   = "part1.onnx"
NUM_IMAGES    = 100
BATCH_SIZE    = 1

# ── Load Part 1 model ─────────────────────────────────────────────────────
print("Loading part1.onnx (conv layers)...")
sess1 = ort.InferenceSession(PART1_MODEL)
print("Model loaded")

# ── Load MNIST test data (all 10 classes) ─────────────────────────────────
print("Loading MNIST test set...")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
test_dataset = datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)
print(f"Test set loaded: {len(test_dataset)} images\n")

# ── Connect to Pi 2 ───────────────────────────────────────────────────────
print(f"Connecting to Pi 2 at {PI2_IP}:{PI2_PORT}...")
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect((PI2_IP, PI2_PORT))
print("Connected to Pi 2!\n")

# ── Tracking ──────────────────────────────────────────────────────────────
conv_times      = []
transfer_times  = []
total_times     = []
correct         = 0
total           = 0

def recv_exactly(sock, n):
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("Connection closed")
        data += chunk
    return data

print(f"Running split inference on {NUM_IMAGES} images...\n")
print(f"{'Image':<8} {'Label':<8} {'Pred':<8} {'Conv(ms)':<12} {'Transfer(ms)':<15} {'Total(ms)':<10}")
print("-" * 65)

data_iter = iter(test_loader)

for i in range(NUM_IMAGES):
    images, labels = next(data_iter)
    image = images[0:1].numpy().astype(np.float32)
    label = int(labels[0].item())

    # ── Part 1: Run conv layers on Pi 1 ──────────────────────────────────
    t_conv_start  = time.perf_counter()
    feature_maps  = sess1.run(None, {"input": image})[0]
    t_conv_end    = time.perf_counter()
    conv_ms       = (t_conv_end - t_conv_start) * 1000

    # ── Transfer: Send feature maps to Pi 2 ──────────────────────────────
    t_transfer_start = time.perf_counter()

    # Send label
    sock.sendall(struct.pack("!I", label))

    # Send feature map
    feature_bytes = feature_maps.astype(np.float32).tobytes()
    data_size     = len(feature_bytes)
    sock.sendall(struct.pack("!I", data_size))
    sock.sendall(feature_bytes)

    # Wait for prediction from Pi 2
    pred_bytes = recv_exactly(sock, 4)
    pred       = struct.unpack("!I", pred_bytes)[0]

    t_transfer_end = time.perf_counter()
    transfer_ms    = (t_transfer_end - t_transfer_start) * 1000
    total_ms       = conv_ms + transfer_ms

    conv_times.append(conv_ms)
    transfer_times.append(transfer_ms)
    total_times.append(total_ms)

    is_correct = (pred == label)
    if is_correct:
        correct += 1
    total += 1

    print(f"{i+1:<8} {label:<8} {pred:<8} {conv_ms:<12.2f} {transfer_ms:<15.2f} {total_ms:<10.2f}")

# ── Close connection ──────────────────────────────────────────────────────
sock.close()

accuracy       = correct / total * 100
avg_conv_ms    = np.mean(conv_times)
avg_transfer   = np.mean(transfer_times)
avg_total      = np.mean(total_times)
feature_kb     = feature_maps.nbytes / 1024

print(f"\n========== Pi 1 Inference Summary ==========")
print(f"  Images processed      : {total}")
print(f"  Accuracy              : {accuracy:.2f}%")
print(f"  Avg conv time (Pi 1)  : {avg_conv_ms:.3f} ms")
print(f"  Avg transfer time     : {avg_transfer:.3f} ms")
print(f"  Avg total time        : {avg_total:.3f} ms")
print(f"  Feature map size      : {feature_kb:.3f} KB per image")
print(f"============================================")

# Save stats for comparison graph
np.save("mp_pi1_stats.npy", {
    "conv_times":     conv_times,
    "transfer_times": transfer_times,
    "total_times":    total_times,
    "accuracy":       accuracy,
    "feature_kb":     feature_kb,
})
print("Stats saved as mp_pi1_stats.npy")
