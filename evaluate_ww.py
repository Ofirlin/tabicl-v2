import warnings
import logging
import tabicl
import weightwatcher as ww

# Suppress warnings from weightwatcher to avoid console spam
warnings.filterwarnings("ignore")
logging.getLogger("weightwatcher").setLevel(logging.ERROR)

def main():
    print("Initializing TabICLClassifier...")
    model = tabicl.TabICLClassifier()

    print("Loading model weights...")
    model._load_model()

    # Ensure model is in eval mode
    model.model_.eval()

    print("Running weightwatcher analysis...")
    watcher = ww.WeightWatcher(model=model.model_)
    details = watcher.analyze()
    summary = watcher.get_summary()

    print("\n=== WeightWatcher Summary ===")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nDetailed analysis (first 5 rows):")
    print(details.head())

if __name__ == "__main__":
    main()
