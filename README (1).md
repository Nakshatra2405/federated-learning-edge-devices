# Federated & Hybrid Distributed Learning for Edge Devices

> End Semester Jury Project — Distributed Machine Learning

A complete federated learning system deployed on real edge hardware demonstrating **hybrid parallelism**, **adaptive inference**, and **data privacy** using two Raspberry Pi 5s as clients and a laptop as the central server.

---

## Results at a Glance

| Metric | Value |
|---|---|
| FL Global Accuracy | **98.2%** after 10 rounds |
| Avg Communication Round | **98.4 seconds** |
| Model Weights / Round | **1.608 MB** |
| Split Inference Latency | **~9.2 ms** per image |
| Feature Map Payload | **12.25 KB** per image |
| Payload Reduction | **134x smaller** than training weights |
| Raw Data Transferred | **0 MB** (data never leaves the device) |

---

## System Architecture

```
MNIST Dataset (60K images)
        |
   Non-IID Split
   /           \
digits 0-4   digits 5-9
   |               |
Raspberry Pi 1   Raspberry Pi 2      <-- FL Clients (Data Parallelism)
   |               |
   |-- weights --> Laptop Server <-- weights --|
                   (FedAvg)
                   |
            global_model.pth
                   |
           Split into ONNX
          /               \
    part1.onnx          part2.onnx
    Conv Layers          FC Layers
    (Pi 1)               (Pi 2)       <-- Split Inference (Model Parallelism)
       |                    |
  feature maps (12.25 KB) -->
                         prediction
```

---

## Project Phases

### Phase 1 — Federated Training (Data Parallelism)
Both Pis train simultaneously on different digit classes. Only model weights are shared — raw data never leaves the device. FedAvg aggregates weights on the server after each round.

### Phase 2 — Model Conversion
Trained PyTorch model exported to ONNX format and split into two parts:
- `part1.onnx` — convolutional feature extraction layers → Pi 1
- `part2.onnx` — fully connected classification layers → Pi 2

### Phase 3 — Split Inference (Model Parallelism)
Test images pass through Pi 1 (conv layers), feature maps (12.25 KB) are sent over the network to Pi 2 (FC layers), which returns the final digit prediction.

### Adaptive Inference Deployment
System automatically detects Pi 2 availability at runtime:
- **Pi 2 active** → split inference across both devices (~9.15ms)
- **Pi 2 stopped** → full model runs locally on Pi 1 (~5.08ms)
- Same accuracy (98%) in both modes

---

## Hardware

- 2 × Raspberry Pi 5 (64-bit OS, Python 3.13)
- 1 × Laptop / PC (Windows, Python 3.12)
- All devices on the same WiFi network

---

## Software Stack

| Library | Version | Purpose |
|---|---|---|
| Flower (flwr) | 1.7.0 | FL framework — server, client, FedAvg |
| PyTorch | Latest | CNN model definition and training |
| TorchVision | Latest | MNIST dataset loading |
| ONNX | 1.21.0 | Model export format |
| ONNX Runtime | 1.25.1 | Lightweight edge inference |
| NumPy | Latest | Tensor operations and stats |
| Matplotlib | Latest | Training and comparison graphs |

---

## File Structure

```
fl_project/
├── model.py                  # CNN model definition (MNISTNet)
├── utils.py                  # MNIST data loading and Non-IID partitioning
│
├── server.py                 # Flower FL server (laptop only)
├── client.py                 # Flower FL client (both Pis)
│
├── convert_and_split.py      # PyTorch → ONNX conversion and splitting (laptop)
│
├── inference_pi1.py          # Split inference sender — conv layers (Pi 1)
├── inference_pi2.py          # Split inference receiver — FC layers (Pi 2)
│
├── adaptive_inference.py     # Adaptive mode switching demo (Pi 1)
├── compare_parallelism.py    # Generates hybrid parallelism comparison graphs
│
├── requirements_laptop.txt   # Python dependencies for laptop
├── requirements_pi.txt       # Python dependencies for Raspberry Pi
└── .gitignore
```

---

## Setup

### 1. Network Setup
All three devices must be on the same WiFi network.

**Find laptop IP (Windows CMD):**
```cmd
ipconfig
# Look for: WiFi > IPv4 Address
```

**Find Pi IP (PuTTY terminal):**
```bash
hostname -I
```

**Open firewall on laptop (Admin CMD):**
```cmd
netsh advfirewall firewall add rule name="Flower8080" dir=in action=allow protocol=TCP localport=8080
netsh advfirewall firewall add rule name="Flower8080out" dir=out action=allow protocol=TCP localport=8080
```

---

### 2. Laptop Setup (Windows)
```cmd
py -3.12 -m venv C:\flenv
C:\flenv\Scripts\activate
pip install --upgrade pip
pip install -r requirements_laptop.txt
```

---

### 3. Raspberry Pi Setup
```bash
python3 -m venv ~/flenv --system-site-packages
source ~/flenv/bin/activate
pip install -r requirements_pi.txt

# Auto-activate on login
echo "source ~/flenv/bin/activate" >> ~/.bashrc
```

---

### 4. Update IP Addresses
Before running, update the server IP in `client.py` on both Pis:
```python
SERVER_ADDRESS = "YOUR_LAPTOP_IP:8080"
```

And Pi 2's IP in `inference_pi1.py` and `adaptive_inference.py`:
```python
PI2_IP = "YOUR_PI2_IP"
```

---

## Running the Project

### Phase 1 — Federated Training

**Step 1 — Start server on laptop:**
```cmd
cd C:\fl_project
python server.py
# Wait for: "Waiting for 2 clients to connect..."
```

**Step 2 — Start Pi 1 client:**
```bash
cd ~/fl_project
python3 client.py   # CLIENT_ID = 1 already set
```

**Step 3 — Start Pi 2 client:**
```bash
cd ~/fl_project
python3 client.py   # CLIENT_ID = 2 already set
```

Training runs for 10 rounds (~17 minutes). After completion:
- `global_model.pth` saved on laptop
- `dp_stats.npy` saved for comparison graphs
- Three graphs displayed: accuracy, loss, round time

---

### Phase 2 — Model Conversion (Laptop only)
```cmd
python convert_and_split.py
# Outputs: part1.onnx, part1.onnx.data, part2.onnx, part2.onnx.data
```

**Copy to Pis:**
```cmd
scp part1.onnx part1.onnx.data pi@PI1_IP:~/fl_project/
scp part2.onnx part2.onnx.data pi@PI2_IP:~/fl_project/
```

---

### Phase 3 — Split Inference

**Start Pi 2 first (receiver):**
```bash
python3 inference_pi2.py
# Wait for: "Waiting for connections from Pi 1..."
```

**Then start Pi 1 (sender):**
```bash
python3 inference_pi1.py
```

**Copy stats and generate comparison graph:**
```cmd
scp pi@PI1_IP:~/fl_project/mp_pi1_stats.npy C:\fl_project\
scp pi@PI2_IP:~/fl_project/mp_pi2_stats.npy C:\fl_project\
python compare_parallelism.py
```

---

### Adaptive Inference Demo

**Edit inference_pi2.py — set NUM_IMAGES = 50, then start Pi 2:**
```bash
python3 inference_pi2.py
```

**Start adaptive demo on Pi 1:**
```bash
python3 adaptive_inference.py
# Runs 50 images in SPLIT mode
# Prompts you to stop Pi 2
# Automatically switches to LOCAL mode for remaining 50 images
```

---

## Key Concepts

**Federated Learning** — collaborative model training without sharing raw data. Each device trains locally, only model weights are transmitted.

**FedAvg** — Federated Averaging. Server computes weighted average of client weights proportional to dataset size: `global = (n1×w1 + n2×w2) / (n1+n2)`

**Non-IID Split** — Pi 1 gets digits 0-4, Pi 2 gets digits 5-9. Neither can classify all digits alone. FL enables the global model to learn all 10 classes.

**Data Parallelism** — same model architecture on both devices, different data, training in parallel simultaneously.

**Model Parallelism** — model split across devices. Conv layers on Pi 1, FC layers on Pi 2. Image passes through sequentially.

**Hybrid Parallelism** — data parallelism during training + model parallelism during inference in the same system.

**Adaptive Inference** — runtime detection of available devices with automatic fallback strategy.

---

## Results and Graphs

After running all phases you will have:
- `fl_results.png` — FL training accuracy, loss, and round time
- `parallelism_comparison.png` — hybrid parallelism comparison (6 graphs)
- `adaptive_inference.png` — adaptive mode switch visualization

---

## Troubleshooting

**Client cannot connect:**
- Check all devices are on the same WiFi
- Verify IP address in client.py matches current laptop IP
- Ensure firewall rule is added on laptop
- Confirm server is running before starting clients

**ModuleNotFoundError: flwr:**
- Virtual environment not activated
- Run: `source ~/flenv/bin/activate` (Pi) or `C:\flenv\Scripts\activate` (laptop)

**Size mismatch in load_state_dict:**
- model.py is different across devices
- Ensure all three devices have identical model.py

**ONNXRuntimeError: file does not exist:**
- Both .onnx AND .onnx.data files must be copied to the Pi
- part1.onnx + part1.onnx.data → Pi 1
- part2.onnx + part2.onnx.data → Pi 2

---

## References

- McMahan et al. (2017) — [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://arxiv.org/abs/1602.05629) — original FedAvg paper
- [Flower Framework Documentation](https://flower.ai/docs/)
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/)
- [PyTorch Documentation](https://pytorch.org/docs/)
