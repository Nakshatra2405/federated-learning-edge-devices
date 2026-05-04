import socket
import numpy as np
import onnxruntime as ort
import time
import struct

# ── Config ────────────────────────────────────────────────────────────────
LISTEN_PORT   = 9999
PART2_MODEL   = "part2.onnx"
FEATURE_SHAPE = (1, 64, 7, 7)   # output shape of part1
NUM_IMAGES    = 100              # must match NUM_IMAGES in inference_pi1.py

MNIST_CLASSES = ['0','1','2','3','4','5','6','7','8','9']

# ── Load Part 2 model ─────────────────────────────────────────────────────
print("Loading part2.onnx (FC layers)...")
sess2 = ort.InferenceSession(PART2_MODEL)
print("Model loaded. Waiting for connections from Pi 1...\n")

# ── Socket server ─────────────────────────────────────────────────────────
server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server_sock.bind(("0.0.0.0", LISTEN_PORT))
server_sock.listen(1)

conn, addr = server_sock.accept()
print(f"Connected to Pi 1 at {addr}\n")

# ── Tracking ──────────────────────────────────────────────────────────────
inference_times = []
predictions     = []
correct         = 0
total           = 0

def recv_exactly(sock, n):
    """Receive exactly n bytes from socket."""
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("Connection closed")
        data += chunk
    return data

print(f"{'Image':<8} {'Label':<8} {'Pred':<8} {'Correct':<10} {'Time(ms)':<10}")
print("-" * 50)

for i in range(NUM_IMAGES):
    # ── Receive label (4 bytes int) ───────────────────────────────────────
    label_bytes = recv_exactly(conn, 4)
    label = struct.unpack("!I", label_bytes)[0]

    # ── Receive feature map size (4 bytes int) ────────────────────────────
    size_bytes = recv_exactly(conn, 4)
    data_size  = struct.unpack("!I", size_bytes)[0]

    # ── Receive feature map data ──────────────────────────────────────────
    feature_bytes = recv_exactly(conn, data_size)
    feature_maps  = np.frombuffer(feature_bytes, dtype=np.float32).reshape(FEATURE_SHAPE)

    # ── Run Part 2 inference ──────────────────────────────────────────────
    t_start = time.perf_counter()
    output  = sess2.run(None, {"feature_maps": feature_maps})[0]
    t_end   = time.perf_counter()

    pred        = int(output.argmax())
    elapsed_ms  = (t_end - t_start) * 1000
    is_correct  = (pred == label)

    predictions.append(pred)
    inference_times.append(elapsed_ms)
    if is_correct:
        correct += 1
    total += 1

    print(f"{i+1:<8} {label:<8} {pred:<8} {'✓' if is_correct else '✗':<10} {elapsed_ms:.2f}ms")

    # ── Send result back to Pi 1 ──────────────────────────────────────────
    conn.sendall(struct.pack("!I", pred))

# ── Summary ───────────────────────────────────────────────────────────────
conn.close()
server_sock.close()

accuracy    = correct / total * 100
avg_time_ms = np.mean(inference_times)

print(f"\n========== Pi 2 Inference Summary ==========")
print(f"  Images processed    : {total}")
print(f"  Correct predictions : {correct}")
print(f"  Accuracy            : {accuracy:.2f}%")
print(f"  Avg FC time (Pi 2)  : {avg_time_ms:.3f} ms")
print(f"  Min / Max           : {min(inference_times):.3f} / {max(inference_times):.3f} ms")
print(f"============================================")

# Save stats for comparison graph
np.save("mp_pi2_stats.npy", {
    "inference_times": inference_times,
    "accuracy": accuracy,
    "avg_time_ms": avg_time_ms,
})
print("Stats saved as mp_pi2_stats.npy")
