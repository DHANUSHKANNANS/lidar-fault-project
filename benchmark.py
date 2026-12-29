import numpy as np
import torch
import json
import csv
from scene_gen import generate_dataset, CLASSES
from model import MiniPointNet, to_batch
from fault_library import ALL_FAULTS, FAULT_TAXONOMY

SEVERITIES = [0.0, 0.2, 0.4, 0.6, 0.8]
N_TEST_PER_CLASS = 100
RNG = np.random.default_rng(123)


def evaluate(model, X, y):
    Xb = to_batch(X)
    yb = torch.from_numpy(y)
    with torch.no_grad():
        preds = model(Xb).argmax(1)
    return (preds == yb).float().mean().item()


def main():
    model = MiniPointNet(n_classes=len(CLASSES))
    model.load_state_dict(torch.load("/home/kosaksi/llm_lidar_fault/results/model.pt"))
    model.eval()

    X_test, y_test = generate_dataset(n_per_class=N_TEST_PER_CLASS, rng=RNG)

    rows = []
    clean_acc = evaluate(model, X_test, y_test)
    rows.append({"fault": "clean", "category": "NONE", "severity": 0.0, "accuracy": clean_acc})
    print(f"clean baseline accuracy: {clean_acc:.3f}")

    for category, fns in FAULT_TAXONOMY.items():
        for fn in fns:
            for sev in SEVERITIES[1:]:
                X_corrupt = [fn(pc.copy(), severity=sev, rng=RNG) for pc in X_test]
                acc = evaluate(model, X_corrupt, y_test)
                rows.append({
                    "fault": fn.__name__, "category": category,
                    "severity": sev, "accuracy": acc,
                })
                print(f"{category:22s} {fn.__name__:20s} sev={sev:.1f}  acc={acc:.3f}  drop={clean_acc-acc:+.3f}")

    with open("/home/kosaksi/llm_lidar_fault/results/benchmark_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["fault", "category", "severity", "accuracy"])
        writer.writeheader()
        writer.writerows(rows)

    # aggregate per-category degradation at severity=0.6 (mid-high) for the "fingerprint"
    fingerprint = {}
    for category, fns in FAULT_TAXONOMY.items():
        accs = [r["accuracy"] for r in rows if r["category"] == category and r["severity"] == 0.6]
        fingerprint[category] = round(clean_acc - float(np.mean(accs)), 4)

    with open("/home/kosaksi/llm_lidar_fault/results/fingerprint.json", "w") as f:
        json.dump({"clean_accuracy": clean_acc, "degradation_fingerprint_sev0.6": fingerprint}, f, indent=2)

    print("\nDegradation fingerprint @ severity=0.6:")
    for k, v in sorted(fingerprint.items(), key=lambda kv: -kv[1]):
        print(f"  {k:22s} -{v:.3f}")

if __name__ == "__main__":
    main()
