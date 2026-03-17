import torch
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

from tabicl import TabICLClassifier
from tabicl.model.inference_config import InferenceConfig
from src.tabicl.local_linear import LocalLinearPredict

def test_on_breast_cancer():
    # Load dataset
    print("Loading breast cancer dataset...")
    data = load_breast_cancer()
    X, y = data.data, data.target

    # Optional scaling? TabICL usually handles preprocessing, but for our direct tensor approach we might want it
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Fitting TabICLClassifier...")
    clf = TabICLClassifier(device='cpu')
    clf.fit(X_train, y_train)

    # Original TabICL predictions
    y_pred_proba_tab = clf.predict_proba(X_test)
    y_pred_tab = np.argmax(y_pred_proba_tab, axis=1)

    acc_tab = accuracy_score(y_test, y_pred_tab)
    auc_tab = roc_auc_score(y_test, y_pred_proba_tab[:, 1])
    print(f"Original TabICL - Accuracy: {acc_tab:.4f}, AUC: {auc_tab:.4f}")

    print("\nTesting LocalLinearPredict...")

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    model = clf.model_
    config = InferenceConfig()

    # Pre-compute E_tr
    # X_train needs to be (1, N_tr, D)
    X_tr_expanded = X_train_t.unsqueeze(0)
    y_tr_expanded = y_train_t.unsqueeze(0)

    print("Pre-computing training embeddings E_tr...")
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
    E_tr = reps_tr[0] # (N_tr, E)

    local_preds = []
    hybrid_preds = []

    print(f"Processing {len(X_test_t)} test samples...")
    for i in range(len(X_test_t)):
        x = X_test_t[i]

        # LocalLinearPredict arguments: (x, X_tr, y_tr, E_tr, model, k, tau, lambda_, alpha)
        p_loc, p_hyb, beta = LocalLinearPredict(
            x=x,
            X_tr=X_train_t,
            y_tr=y_train_t,
            E_tr=E_tr,
            model=model,
            k=30,           # Set k neighbors
            tau=1.0,        # bandwidth
            lambda_=1e-3,   # regularization
            alpha=0.5       # mixture
        )

        local_preds.append(p_loc.detach().numpy())
        hybrid_preds.append(p_hyb.detach().numpy())

        if (i+1) % 20 == 0:
            print(f"  Processed {i+1}/{len(X_test_t)}")

    local_preds = np.array(local_preds)
    hybrid_preds = np.array(hybrid_preds)

    # Calculate metrics for Local
    y_pred_loc = np.argmax(local_preds, axis=1)
    acc_loc = accuracy_score(y_test, y_pred_loc)
    auc_loc = roc_auc_score(y_test, local_preds[:, 1])

    # Calculate metrics for Hybrid
    y_pred_hyb = np.argmax(hybrid_preds, axis=1)
    acc_hyb = accuracy_score(y_test, y_pred_hyb)
    auc_hyb = roc_auc_score(y_test, hybrid_preds[:, 1])

    print("\nResults:")
    print(f"TabICL         - Accuracy: {acc_tab:.4f}, AUC: {auc_tab:.4f}")
    print(f"LocalLinear    - Accuracy: {acc_loc:.4f}, AUC: {auc_loc:.4f}")
    print(f"Hybrid         - Accuracy: {acc_hyb:.4f}, AUC: {auc_hyb:.4f}")
    print("Test passed successfully!")

if __name__ == "__main__":
    test_on_breast_cancer()
