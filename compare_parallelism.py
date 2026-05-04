import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Load Data Parallelism stats (Phase 1) ────────────────────────────────
dp_stats       = np.load("dp_stats.npy", allow_pickle=True).item()
dp_round_times = dp_stats["round_times"]
dp_accuracies  = dp_stats["accuracies"]
dp_losses      = dp_stats["losses"]
dp_payload_mb  = 1.608

# ── Load Model Parallelism stats (Phase 3) ───────────────────────────────
mp_pi1         = np.load("mp_pi1_stats.npy", allow_pickle=True).item()
mp_pi2         = np.load("mp_pi2_stats.npy", allow_pickle=True).item()

mp_conv_times     = mp_pi1["conv_times"]
mp_transfer_times = mp_pi1["transfer_times"]
mp_total_times    = mp_pi1["total_times"]
mp_accuracy       = mp_pi1["accuracy"]
mp_feature_kb     = mp_pi1["feature_kb"]
mp_fc_times       = mp_pi2["inference_times"]

# ── Figure ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle(
    'Hybrid Parallelism — Data Parallelism (FL Training) vs Model Parallelism (Split Inference)',
    fontsize=13, fontweight='bold', y=1.01
)

# ── Plot 1: FL Accuracy per Round ─────────────────────────────────────────
ax1 = axes[0, 0]
rounds = range(1, len(dp_accuracies) + 1)
ax1.plot(rounds, dp_accuracies, 'b-o', linewidth=2, markersize=6)
ax1.set_title('FL Global Accuracy per Round\n(Data Parallelism)', fontsize=11)
ax1.set_xlabel('Round')
ax1.set_ylabel('Accuracy (%)')
ax1.set_ylim([0, 100])
ax1.grid(True)
for x, y in zip(rounds, dp_accuracies):
    ax1.annotate(f'{y:.1f}%', (x, y), textcoords="offset points",
                 xytext=(0, 6), ha='center', fontsize=7)

# ── Plot 2: FL Loss per Round ─────────────────────────────────────────────
ax2 = axes[0, 1]
ax2.plot(rounds, dp_losses, 'r-o', linewidth=2, markersize=6)
ax2.set_title('FL Global Loss per Round\n(Data Parallelism)', fontsize=11)
ax2.set_xlabel('Round')
ax2.set_ylabel('Loss')
ax2.grid(True)

# ── Plot 3: Round Time line graph ─────────────────────────────────────────
ax3 = axes[0, 2]
dp_rounds_x = range(1, len(dp_round_times) + 1)
ax3.plot(dp_rounds_x, dp_round_times, 'steelblue', linewidth=2,
         marker='o', markersize=6, label='Round time')
ax3.axhline(
    y=np.mean(dp_round_times),
    color='red', linestyle='--', linewidth=1.5,
    label=f'Avg: {np.mean(dp_round_times):.1f}s'
)
ax3.fill_between(dp_rounds_x, dp_round_times, alpha=0.15, color='steelblue')
ax3.set_title('Communication Round Time\n(Data Parallelism)', fontsize=11)
ax3.set_xlabel('Round')
ax3.set_ylabel('Time (seconds)')
ax3.legend()
ax3.grid(True)

# ── Plot 4: Split Inference Latency Breakdown ─────────────────────────────
ax4 = axes[1, 0]
images = range(1, len(mp_conv_times) + 1)
ax4.plot(images, mp_conv_times,     color='green',     linewidth=1,   alpha=0.8, label=f'Conv Pi 1 (avg {np.mean(mp_conv_times):.2f}ms)')
ax4.plot(images, mp_fc_times,       color='royalblue', linewidth=1,   alpha=0.8, label=f'FC Pi 2 (avg {np.mean(mp_fc_times):.2f}ms)')
ax4.plot(images, mp_transfer_times, color='orangered', linewidth=1,   alpha=0.8, label=f'Transfer (avg {np.mean(mp_transfer_times):.2f}ms)')
ax4.plot(images, mp_total_times,    color='black',     linewidth=1.5, linestyle='--', label=f'Total (avg {np.mean(mp_total_times):.2f}ms)')
ax4.set_title('Split Inference Latency per Image\n(Model Parallelism)', fontsize=11)
ax4.set_xlabel('Image')
ax4.set_ylabel('Time (ms)')
ax4.legend(fontsize=8)
ax4.grid(True)

# ── Plot 5: Latency Comparison — log scale ────────────────────────────────
ax5 = axes[1, 1]

dp_times_ms = [t * 1000 for t in dp_round_times]
mp_times_ms = mp_total_times

ax5.plot(
    range(1, len(dp_times_ms) + 1),
    dp_times_ms,
    'b-o', linewidth=2, markersize=6,
    label=f'Data Parallelism — round time\n(avg {np.mean(dp_times_ms):.0f}ms)'
)
ax5.plot(
    range(1, len(mp_times_ms) + 1),
    mp_times_ms,
    'r-', linewidth=1.5, alpha=0.8,
    label=f'Model Parallelism — inference time\n(avg {np.mean(mp_times_ms):.1f}ms)'
)
ax5.axhline(y=np.mean(dp_times_ms), color='blue', linestyle='--',
            linewidth=1, alpha=0.5, label=f'DP avg: {np.mean(dp_times_ms):.0f}ms')
ax5.axhline(y=np.mean(mp_times_ms), color='red', linestyle='--',
            linewidth=1, alpha=0.5, label=f'MP avg: {np.mean(mp_times_ms):.1f}ms')
ax5.set_yticks([10, 50, 100, 500, 1000, 5000, 50000, 100000, 200000])
ax5.get_yaxis().set_major_formatter(plt.ScalarFormatter())

ax5.set_title('Latency Comparison — Log Scale\n(Data vs Model Parallelism)', fontsize=11)
ax5.set_xlabel('Round / Image Index')
ax5.set_ylabel('Time (ms) — log scale')
ax5.set_yscale('log')
ax5.legend(fontsize=8)
ax5.grid(True, which='both', alpha=0.4)

# ── Plot 6: Payload Comparison — fixed ────────────────────────────────────
ax6 = axes[1, 2]

dp_payload_kb = dp_payload_mb * 1024   # ~1647 KB
mp_payload_kb = mp_feature_kb          # 12.25 KB

# Use actual index ranges
dp_x = list(range(1, len(dp_round_times) + 1))
mp_x = list(range(1, len(mp_total_times) + 1))

ax6.plot(dp_x, [dp_payload_kb] * len(dp_x),
         'b-o', linewidth=2, markersize=6,
         label=f'Data Parallelism — {dp_payload_kb:.0f} KB/round')

ax6.plot(mp_x, [mp_payload_kb] * len(mp_x),
         'r-', linewidth=2,
         label=f'Model Parallelism — {mp_payload_kb:.2f} KB/image')

# Shade the gap between the two lines
ax6.fill_between(
    range(1, max(len(dp_x), len(mp_x)) + 1),
    dp_payload_kb, mp_payload_kb,
    alpha=0.1, color='green'
)

# Annotate
ax6.annotate(
    f'134.4x smaller\n({dp_payload_kb:.0f} KB vs {mp_payload_kb:.2f} KB)',
    xy=(50, mp_payload_kb),
    xytext=(40, dp_payload_kb * 0.5),
    arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5),
    color='darkgreen', fontsize=9, fontweight='bold'
)

# Fix y axis — show actual KB values not log powers
ax6.set_yscale('log')
ax6.set_yticks([12, 20, 50, 100, 200, 500, 1000, 1647])
ax6.get_yaxis().set_major_formatter(plt.ScalarFormatter())
ax6.set_title('Communication Payload\n(Data vs Model Parallelism)', fontsize=11)
ax6.set_xlabel('Round / Image Index')
ax6.set_ylabel('Payload Size (KB)')
ax6.legend(fontsize=8, loc='center right')
ax6.grid(True, which='both', alpha=0.4)

# ── Legend ────────────────────────────────────────────────────────────────
blue_patch  = mpatches.Patch(color='steelblue', label='Data Parallelism (FL Training)')
coral_patch = mpatches.Patch(color='coral',     label='Model Parallelism (Split Inference)')
fig.legend(
    handles=[blue_patch, coral_patch],
    loc='lower center', ncol=2, fontsize=11,
    bbox_to_anchor=(0.5, -0.04)
)

plt.tight_layout()
plt.savefig('parallelism_comparison.png', dpi=150, bbox_inches='tight')
print("Saved as parallelism_comparison.png")
plt.show()

# ── Print final summary ───────────────────────────────────────────────────
print("\n========== Hybrid Parallelism Summary ==========")
print(f"\n  DATA PARALLELISM (FL Training)")
print(f"  Final accuracy      : {dp_accuracies[-1]:.2f}%")
print(f"  Avg round time      : {np.mean(dp_round_times):.1f}s")
print(f"  Payload per round   : {dp_payload_mb:.3f} MB")
print(f"  Total data sent     : {dp_payload_mb * len(dp_round_times):.3f} MB")
print(f"\n  MODEL PARALLELISM (Split Inference)")
print(f"  Accuracy            : {mp_accuracy:.2f}%")
print(f"  Avg conv time Pi 1  : {np.mean(mp_conv_times):.3f} ms")
print(f"  Avg FC time Pi 2    : {np.mean(mp_fc_times):.3f} ms")
print(f"  Avg transfer time   : {np.mean(mp_transfer_times):.3f} ms")
print(f"  Avg total latency   : {np.mean(mp_total_times):.3f} ms")
print(f"  Feature map payload : {mp_feature_kb:.3f} KB")
print(f"  Payload reduction   : 134.4x smaller than FL weights")
print(f"=================================================")