import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier
from tabicl.model.inference_config import InferenceConfig
from src.tabicl.local_linear import LocalLinearPredict

data = load_breast_cancer()
X, y = data.data, data.target
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = TabICLClassifier(device='cpu')
clf.fit(X_train, y_train)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32)

model = clf.model_
config = InferenceConfig()

reps_tr = model.row_interactor(
    model.col_embedder(
        X_train_t.unsqueeze(0),
        y_train=y_train_t.unsqueeze(0),
        embed_with_test=False,
        feature_shuffles=None,
        mgr_config=config.COL_CONFIG,
    ),
    mgr_config=config.ROW_CONFIG,
)
E_tr = reps_tr[0]

x = X_test_t[0]

# Inside LocalLinearPredict
x_expanded = x.unsqueeze(0).unsqueeze(0)
X_tr_expanded = X_train_t.unsqueeze(0)
X_cat = torch.cat([X_tr_expanded, x_expanded], dim=1)
y_tr_expanded = y_train_t.unsqueeze(0)

reps = model.row_interactor(
    model.col_embedder(
        X_cat,
        y_train=y_tr_expanded,
        embed_with_test=False,
        feature_shuffles=None,
        mgr_config=config.COL_CONFIG,
    ),
    mgr_config=config.ROW_CONFIG,
)
e = reps[0, -1]

distances = torch.sum((E_tr - e.unsqueeze(0))**2, dim=1)
topk_dist, N_indices = torch.topk(distances, 30, largest=False)
print("Top-k distances:")
print(topk_dist)

w_vals = torch.exp(-topk_dist / (1.0**2))
print("Weights:")
print(w_vals)
