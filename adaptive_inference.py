import onnxruntime as ort
import numpy as np
import socket
import struct
import time
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import MNISTNet

# ── Config ────────────────────────────────────────────────────────────────
PI2_IP        = "192.168.137.250"   # Pi 2's IP — update if network changes
PI2_PORT      = 9999
NUM_SPLIT     = 50    # images to run in split mode (Pi 2 active)
NUM_LOCAL     = 50    # images to run in local mode (Pi 2 stopped)

# ── Load test data ────────────────────────────────────────────────────────
print("Loading MNIST test set...")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=True)
data_iter    = iter(test_loader)

# ── Load models ───────────────────────────────────────────────────────────
print("Loading part1.onnx...")
sess1 = ort.InferenceSession("part1.onnx")

print("Loading full model for local fallback...")
full_model = MNISTNet()
full_model.load_state_dict(torch.load("global_model.pth", map_location="cpu"))
full_model.eval()

# ── Tracking ──────────────────────────────────────────────────────────────
all_latencies  = []
all_modes      = []
all_correct    = []
split_correct  = 0
local_correct  = 0

def recv_exactly(sock, n):
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("Connection closed")
        data += chunk
    return data

# ═══════════════════════════════════════════════════════════════════════════
# PHASE A — Split inference (Pi 2 running)
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*55}")
print(f"  PHASE A: Split Inference ({NUM_SPLIT} images) — Pi 2 ACTIVE")
print(f"{'='*55}")
print("Connecting to Pi 2...")

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect((PI2_IP, PI2_PORT))
print("Connected!\n")

print(f"{'Image':<8} {'Label':<8} {'Pred':<8} {'Correct':<10} {'Latency(ms)':<12} {'Mode'}")
print("-" * 60)

for i in range(NUM_SPLIT):
    images, labels = next(data_iter)
    image = images[0:1].numpy().astype(np.float32)
    label = int(labels[0].item())

    t_start      = time.perf_counter()
    feature_maps = sess1.run(None, {"input": image})[0]
    feature_bytes = feature_maps.tobytes()

    sock.sendall(struct.pack("!I", label))
    sock.sendall(struct.pack("!I", len(feature_bytes)))
    sock.sendall(feature_bytes)

    pred_bytes = recv_exactly(sock, 4)
    pred       = struct.unpack("!I", pred_bytes)[0]
    t_end      = time.perf_counter()

    latency_ms = (t_end - t_start) * 1000
    is_correct = (pred == label)
    if is_correct:
        split_correct += 1

    all_latencies.append(latency_ms)
    all_modes.append("split")
    all_correct.append(is_correct)

    print(f"{i+1:<8} {label:<8} {pred:<8} {'✓' if is_correct else '✗':<10} {latency_ms:<12.2f} SPLIT")

sock.close()
print(f"\nPhase A complete. Split accuracy: {split_correct/NUM_SPLIT*100:.1f}%")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE B — Local inference (Pi 2 stopped)
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*55}")
print(f"  PHASE B: Local Inference ({NUM_LOCAL} images) — Pi 2 STOPPED")
print(f"{'='*55}")
input("\n>>> Stop Pi 2 now (Ctrl+C on Pi 2), then press Enter to continue...")

print(f"\n{'Image':<8} {'Label':<8} {'Pred':<8} {'Correct':<10} {'Latency(ms)':<12} {'Mode'}")
print("-" * 60)

for i in range(NUM_LOCAL):
    images, labels = next(data_iter)
    image  = images[0:1]
    label  = int(labels[0].item())

    t_start = time.perf_counter()
    with torch.no_grad():
        output = full_model(image)
    pred    = int(output.argmax().item())
    t_end   = time.perf_counter()

    latency_ms = (t_end - t_start) * 1000
    is_correct = (pred == label)
    if is_correct:
        local_correct += 1

    all_latencies.append(latency_ms)
    all_modes.append("local")
    all_correct.append(is_correct)

    print(f"{i+1:<8} {label:<8} {pred:<8} {'✓' if is_correct else '✗':<10} {latency_ms:<12.2f} LOCAL")

print(f"\nPhase B complete. Local accuracy: {local_correct/NUM_LOCAL*100:.1f}%")

# ═══════════════════════════════════════════════════════════════════════════
# PLOT
# ═══════════════════════════════════════════════════════════════════════════
split_latencies = [all_latencies[i] for i in range(len(all_latencies)) if all_modes[i] == "split"]
local_latencies = [all_latencies[i] for i in range(len(all_latencies)) if all_modes[i] == "local"]

fig, axes = plt.subplots(2, 1, figsize=(14, 10))
fig.suptitle('Adaptive Inference Deployment\nPi 2 Active (Split) → Pi 2 Stopped (Local Fallback)',
             fontsize=13, fontweight='bold')

# ── Plot 1: Full latency timeline ─────────────────────────────────────────
ax1 = axes[0]
split_x = range(1, NUM_SPLIT + 1)
local_x = range(NUM_SPLIT + 1, NUM_SPLIT + NUM_LOCAL + 1)

ax1.plot(split_x, split_latencies, color='steelblue', linewidth=1.5,
         label=f'Split Inference — Pi 1 + Pi 2\n(avg {np.mean(split_latencies):.2f}ms)')
ax1.plot(local_x, local_latencies, color='coral', linewidth=1.5,
         label=f'Local Inference — Pi 1 only\n(avg {np.mean(local_latencies):.2f}ms)')

ax1.axvline(x=NUM_SPLIT + 0.5, color='black', linestyle='--',
            linewidth=2, label='Pi 2 stopped here')
ax1.axvspan(1, NUM_SPLIT + 0.5, alpha=0.08, color='steelblue')
ax1.axvspan(NUM_SPLIT + 0.5, NUM_SPLIT + NUM_LOCAL, alpha=0.08, color='coral')

ax1.annotate('Pi 2 ACTIVE\n(Split Mode)',
             xy=(NUM_SPLIT // 2, max(all_latencies) * 0.85),
             ha='center', fontsize=10, color='steelblue', fontweight='bold')
ax1.annotate('Pi 2 STOPPED\n(Local Fallback)',
             xy=(NUM_SPLIT + NUM_LOCAL // 2, max(all_latencies) * 0.85),
             ha='center', fontsize=10, color='coral', fontweight='bold')

ax1.set_title('Inference Latency Timeline — Adaptive Mode Switch', fontsize=11)
ax1.set_xlabel('Image Index')
ax1.set_ylabel('Latency (ms)')
ax1.legend(fontsize=9, loc='upper right')
ax1.grid(True, alpha=0.4)

# ── Plot 2: Average latency comparison ────────────────────────────────────
ax2 = axes[1]
avg_split = np.mean(split_latencies)
avg_local = np.mean(local_latencies)

ax2.plot(range(1, NUM_SPLIT + 1), split_latencies,
         color='steelblue', linewidth=1, alpha=0.6)
ax2.plot([1, NUM_SPLIT], [avg_split, avg_split],
         'steelblue', linewidth=3, label=f'Split avg: {avg_split:.2f}ms')
ax2.fill_between(range(1, NUM_SPLIT + 1),
                 split_latencies, alpha=0.2, color='steelblue')

ax2.plot(range(NUM_SPLIT + 1, NUM_SPLIT + NUM_LOCAL + 1), local_latencies,
         color='coral', linewidth=1, alpha=0.6)
ax2.plot([NUM_SPLIT + 1, NUM_SPLIT + NUM_LOCAL], [avg_local, avg_local],
         'coral', linewidth=3, label=f'Local avg: {avg_local:.2f}ms')
ax2.fill_between(range(NUM_SPLIT + 1, NUM_SPLIT + NUM_LOCAL + 1),
                 local_latencies, alpha=0.2, color='coral')

ax2.axvline(x=NUM_SPLIT + 0.5, color='black', linestyle='--',
            linewidth=2, label='Mode switch')

ax2.set_title('Latency with Average Lines per Mode', fontsize=11)
ax2.set_xlabel('Image Index')
ax2.set_ylabel('Latency (ms)')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig('adaptive_inference.png', dpi=150, bbox_inches='tight')
print("\nPlot saved as adaptive_inference.png")
plt.show()

# ── Summary ───────────────────────────────────────────────────────────────
print("\n========== Adaptive Inference Summary ==========")
print(f"  SPLIT MODE  (Pi 2 active)")
print(f"    Images      : {NUM_SPLIT}")
print(f"    Accuracy    : {split_correct/NUM_SPLIT*100:.1f}%")
print(f"    Avg latency : {avg_split:.2f} ms")
print(f"  LOCAL MODE  (Pi 2 stopped)")
print(f"    Images      : {NUM_LOCAL}")
print(f"    Accuracy    : {local_correct/NUM_LOCAL*100:.1f}%")
print(f"    Avg latency : {avg_local:.2f} ms")
print(f"  Latency difference : {avg_split - avg_local:.2f} ms")
print(f"  (Split is slower due to network transfer overhead)")
print(f"=================================================")
