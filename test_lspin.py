import torch
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from tabicl import TabICLClassifier
from tabicl.model.inference_config import InferenceConfig
from src.tabicl.local_linear import LocalLinearPredict

def test_lspin_wine():
    print("Loading Wine dataset (3 classes)...")
    data = load_wine()
    X, y = data.data, data.target

    # Scale features
    X = StandardScaler().fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Fitting TabICLClassifier...")
    clf = TabICLClassifier(device='cpu')
    clf.fit(X_train, y_train)

    y_pred_proba_tab = clf.predict_proba(X_test)
    y_pred_tab = np.argmax(y_pred_proba_tab, axis=1)
    acc_tab = accuracy_score(y_test, y_pred_tab)
    print(f"Original TabICL - Accuracy: {acc_tab:.4f}")

    print("\nTesting Sparse LocalLinearPredict (LSPIN style, l1_ratio=1.0)...")

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    model = clf.model_
    config = InferenceConfig()

    X_tr_expanded = X_train_t.unsqueeze(0)
    y_tr_expanded = y_train_t.unsqueeze(0)

    reps_tr = model.row_interactor(
        model.col_embedder(
            X_tr_expanded,
            y_train=y_tr_expanded,
            embed_with_test=False,
            feature_shuffles=None,
            mgr_config=config.COL_CONFIG,
        ),
        mgr_config=config.ROW_CONFIG,
    )
    E_tr = reps_tr[0]

    local_preds = []
    hybrid_preds = []

    # Track sparsity
    zero_coefficients = 0
    total_coefficients = 0

    for i in range(len(X_test_t)):
        x = X_test_t[i]

        # We set l1_ratio=1.0 for pure Lasso, and lambda_=0.1 for decent sparsity
        p_loc, p_hyb, beta = LocalLinearPredict(
            x=x,
            X_tr=X_train_t,
            y_tr=y_train_t,
            E_tr=E_tr,
            model=model,
            k=50,
            tau=10.0,
            lambda_=0.1,
            alpha=0.5,
            l1_ratio=1.0
        )

        local_preds.append(p_loc.detach().numpy())
        hybrid_preds.append(p_hyb.detach().numpy())

        # beta shape for classification is (C, D+1)
        # Check sparsity on non-bias terms
        non_bias_beta = beta[:, :-1]
        zero_coefficients += torch.sum(non_bias_beta == 0.0).item()
        total_coefficients += non_bias_beta.numel()

    local_preds = np.array(local_preds)
    hybrid_preds = np.array(hybrid_preds)

    y_pred_loc = np.argmax(local_preds, axis=1)
    acc_loc = accuracy_score(y_test, y_pred_loc)

    y_pred_hyb = np.argmax(hybrid_preds, axis=1)
    acc_hyb = accuracy_score(y_test, y_pred_hyb)

    sparsity = zero_coefficients / total_coefficients * 100

    print("\nResults:")
    print(f"TabICL                - Accuracy: {acc_tab:.4f}")
    print(f"Sparse LocalLinear    - Accuracy: {acc_loc:.4f}")
    print(f"Sparse Hybrid         - Accuracy: {acc_hyb:.4f}")
    print(f"Beta Sparsity Level   : {sparsity:.1f}% (zeroes in coefficients)")
    print("Test passed successfully!")

if __name__ == "__main__":
    test_lspin_wine()
