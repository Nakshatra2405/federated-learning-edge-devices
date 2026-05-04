import flwr as fl
import torch
import time
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional, Union
from flwr.common import Metrics, Parameters, FitRes, EvaluateRes
from flwr.server.client_proxy import ClientProxy
from model import MNISTNet

# Track metrics across rounds
round_numbers = []
accuracies = []
losses = []
round_times = []
payload_sizes = []
round_start_time = None

NUM_ROUNDS = 10
SERVER_IP = "192.168.29.124"


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    total_examples = sum(num_examples for num_examples, _ in metrics)
    weighted_acc = sum(
        num_examples * m["accuracy"] for num_examples, m in metrics
    ) / total_examples
    weighted_loss = sum(
        num_examples * m["loss"] for num_examples, m in metrics
    ) / total_examples
    return {"accuracy": weighted_acc, "loss": weighted_loss}


def on_fit_config(server_round: int) -> Dict:
    return {
        "server_round": server_round,
        "local_epochs": 1,
        "batch_size": 64,
    }


def on_evaluate_config(server_round: int) -> Dict:
    return {"round": server_round}


class RoundTracker(fl.server.strategy.FedAvg):

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict]:
        global round_start_time, round_times, payload_sizes

        aggregated = super().aggregate_fit(server_round, results, failures)

        if aggregated is not None:
            parameters, _ = aggregated

            # Round timing
            if round_start_time is not None:
                elapsed = time.time() - round_start_time
                round_times.append(elapsed)
                print(f"  Round {server_round} time  : {elapsed:.1f}s")
            round_start_time = time.time()

            # Payload size
            ndarrays = fl.common.parameters_to_ndarrays(parameters)
            total_bytes = sum(arr.nbytes for arr in ndarrays)
            payload_mb = total_bytes / (1024 * 1024)
            payload_sizes.append(payload_mb)
            print(f"  Payload size   : {payload_mb:.3f} MB")

            # Save model and stats after last round
            if server_round == NUM_ROUNDS:
                model = MNISTNet()
                params_dict = zip(model.state_dict().keys(), ndarrays)
                state_dict = {k: torch.tensor(v) for k, v in params_dict}
                model.load_state_dict(state_dict, strict=True)
                torch.save(model.state_dict(), "global_model.pth")
                print("\nGlobal model saved as global_model.pth")

                np.save("dp_stats.npy", {
                    "round_times": round_times,
                    "payload_sizes": payload_sizes,
                    "accuracies": accuracies,
                    "losses": losses,
                })
                print("Training stats saved as dp_stats.npy")

        return aggregated

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict]:
        aggregated = super().aggregate_evaluate(server_round, results, failures)

        if aggregated is not None:
            loss, metrics = aggregated
            acc = metrics.get("accuracy", 0)

            round_numbers.append(server_round)
            accuracies.append(acc * 100)
            losses.append(loss)

            print(f"\n--- Round {server_round} ---")
            print(f"  Global Accuracy : {acc * 100:.2f}%")
            print(f"  Global Loss     : {loss:.4f}")

        return aggregated


def plot_results():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Federated Learning — MNIST | Data Parallelism',
                 fontsize=14, fontweight='bold')

    # Accuracy
    axes[0].plot(round_numbers, accuracies, 'b-o', linewidth=2, markersize=6)
    axes[0].set_title('Global Model Accuracy per Round')
    axes[0].set_xlabel('Round')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_ylim([0, 100])
    axes[0].grid(True)

    # Loss
    axes[1].plot(round_numbers, losses, 'r-o', linewidth=2, markersize=6)
    axes[1].set_title('Global Model Loss per Round')
    axes[1].set_xlabel('Round')
    axes[1].set_ylabel('Loss')
    axes[1].grid(True)

    # Round time
    if round_times:
        axes[2].bar(
            range(1, len(round_times) + 1),
            round_times,
            color='green', alpha=0.7, edgecolor='black'
        )
        axes[2].axhline(
            y=np.mean(round_times),
            color='red', linestyle='--', linewidth=1.5,
            label=f'Avg: {np.mean(round_times):.1f}s'
        )
        axes[2].set_title('Communication Round Time')
        axes[2].set_xlabel('Round')
        axes[2].set_ylabel('Time (seconds)')
        axes[2].legend()
        axes[2].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig('fl_results.png', dpi=150)
    print("Plot saved as fl_results.png")
    plt.show()

    print("\n========== Training Summary ==========")
    print(f"  Dataset           : MNIST")
    print(f"  Rounds completed  : {NUM_ROUNDS}")
    print(f"  Final accuracy    : {accuracies[-1]:.2f}%")
    print(f"  Final loss        : {losses[-1]:.4f}")
    if round_times:
        print(f"  Avg round time    : {np.mean(round_times):.1f}s")
        print(f"  Total time        : {sum(round_times):.1f}s")
        print(f"  Avg payload/round : {np.mean(payload_sizes):.3f} MB")
        print(f"  Total data sent   : {sum(payload_sizes):.3f} MB")
    print("======================================")


if __name__ == "__main__":
    strategy = RoundTracker(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
        on_fit_config_fn=on_fit_config,
        evaluate_metrics_aggregation_fn=weighted_average,
        on_evaluate_config_fn=on_evaluate_config,
    )

    print(f"Starting Flower server — MNIST")
    print(f"Server IP  : {SERVER_IP}")
    print(f"Rounds     : {NUM_ROUNDS}")
    print("Waiting for 2 clients to connect...\n")

    round_start_time = time.time()

    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    plot_results()