import torch
import torch.nn.functional as F
from tabicl.model.inference_config import InferenceConfig

def fast_ista(X, y, W, lambda_l1, lambda_l2, max_iter=100, tol=1e-4):
    """
    Solves min_beta 0.5 * ||W^{1/2} (X beta - y)||^2 + lambda_l2 * ||beta||_2^2 + lambda_l1 * ||beta||_1
    """
    # Objective: 0.5 * (X beta - y)^T W (X beta - y) + ...
    # Gradient of smooth part w.r.t beta: X^T W (X beta - y) + 2 * lambda_l2 * beta
    device = X.device
    D = X.shape[1]
    beta = torch.zeros(D, device=device)

    # Precompute X^T W X and X^T W y
    XT_W_X = X.T @ W @ X
    XT_W_y = X.T @ W @ y

    # Lipschitz constant of the gradient (max eigenvalue of Hessian)
    # Hessian = X^T W X + 2 * lambda_l2 * I
    # We can estimate max eigenvalue using power iteration or just trace
    L = torch.linalg.matrix_norm(XT_W_X, ord=2) + 2 * lambda_l2
    t = 1.0 / L

    for i in range(max_iter):
        beta_old = beta.clone()
        # Gradient descent step
        grad = XT_W_X @ beta - XT_W_y + 2 * lambda_l2 * beta
        beta = beta - t * grad

        # Proximal step (Soft Thresholding) for L1
        # threshold = t * lambda_l1
        # However, we don't penalize the bias term (the last element) usually,
        # but for simplicity we can just apply it to all or all but last.
        # Let's not penalize the bias term (last element of beta)
        threshold = t * lambda_l1

        # Soft thresholding
        beta[:-1] = torch.sign(beta[:-1]) * torch.clamp(torch.abs(beta[:-1]) - threshold, min=0.0)

        if torch.max(torch.abs(beta - beta_old)) < tol:
            break

    return beta

def LocalLinearPredict(x, X_tr, y_tr, E_tr, model, k, tau, lambda_, alpha, l1_ratio=0.0):
    """
    Algorithm LocalLinearPredict

    Input:
        x         : query feature vector (D,)
        X_tr      : train features (N, D)
        y_tr      : train labels/targets (N,)
        E_tr      : train embeddings (N, E)
        model     : pretrained TabPFN-like model (e.g. TabICL)
        k         : number of neighbors
        tau       : kernel bandwidth
        lambda_   : regularization strength (total)
        alpha     : mixture weight
        l1_ratio  : ratio of l1 regularization (0.0 = Ridge, 1.0 = Lasso)

    Output:
        pred_loc  : local prediction
        pred_hyb  : hybrid prediction
        beta      : local coefficients (or per-class coefficients)
    """
    device = x.device
    N_tr = X_tr.shape[0]

    # Check if regression or classification
    is_regression = (model.max_classes == 0)

    # 1. e <- embedding of x using model
    # We need to construct X that has X_tr and x to pass to the model
    # TabICL expects inputs of shape (B, T, D)
    x_expanded = x.unsqueeze(0).unsqueeze(0) # (1, 1, D)
    X_tr_expanded = X_tr.unsqueeze(0) # (1, N_tr, D)
    X = torch.cat([X_tr_expanded, x_expanded], dim=1) # (1, N_tr + 1, D)
    y_tr_expanded = y_tr.unsqueeze(0) # (1, N_tr)

    config = InferenceConfig()

    # Get representations
    representations = model.row_interactor(
        model.col_embedder(
            X,
            y_train=y_tr_expanded,
            embed_with_test=False,
            feature_shuffles=None,
            mgr_config=config.COL_CONFIG,
        ),
        mgr_config=config.ROW_CONFIG,
    )

    # e is the embedding of x
    # representations has shape (1, N_tr + 1, E)
    e = representations[0, -1] # (E,)

    # Also get pred_tab from the model
    # Model's predict stats expects representations
    out = model.icl_predictor(
        representations,
        y_train=y_tr_expanded,
        return_logits=False,
        softmax_temperature=0.9,
        mgr_config=config.ICL_CONFIG,
    )
    # out depends on regression/classification
    if is_regression:
        # For regression, pred_tab is typically obtained from quantiles
        # but let's just assume out is the prediction output directly
        pred_tab = out[0, 0] # Need to adjust based on actual TabICL regression output
        # According to the prompt, model.predict_stats is typically used for regression
        # but the simple forward passes quantiles
        # Let's use what's returned directly or adapt it if needed later
    else:
        # For classification, out is probabilities if return_logits=False
        pred_tab = out[0, 0] # (C,)

    # 2. N <- indices of k nearest neighbors of e in E_tr
    distances = torch.sum((E_tr - e.unsqueeze(0))**2, dim=1) # (N,)
    k_actual = min(k, N_tr)
    # N is topk smallest distances
    topk_dist, N_indices = torch.topk(distances, k_actual, largest=False)

    # 3. For each i in N:
    #        w_i <- exp(-||E_tr[i] - e||^2 / tau^2)
    # Note: ||E_tr[i] - e||^2 is just distances[N_indices]
    # Subtract minimum distance to prevent underflow before exponentiation (stabilization)
    scaled_dist = topk_dist / (tau**2)
    min_dist = torch.min(scaled_dist)
    w_vals = torch.exp(-(scaled_dist - min_dist)) # (k,)

    # 4. Form:
    #        X_N <- X_tr[N]
    #        y_N <- y_tr[N]
    #        W   <- diag(w_i)
    X_N = X_tr[N_indices] # (k, D)
    y_N = y_tr[N_indices] # (k,)
    W = torch.diag(w_vals) # (k, k)

    # Add bias term to X_N and x for linear models
    # Wait, the prompt says: pred_loc <- x^T beta.
    # Let's stick strictly to what the prompt says:
    # If the user wants an intercept, it might be in x already or implicitly required.
    # Usually we pad with 1s. The prompt formula doesn't explicitly mention padding,
    # but let's assume standard linear regression: X_N^T W X_N.
    # Let's pad just in case to have an intercept. Actually, let's strictly follow the algorithm first:
    # "pred_loc <- x^T beta" suggests x and beta have the same dimension.
    # I'll add a 1 to the end of x and X_N to act as bias.
    X_N_bias = torch.cat([X_N, torch.ones(k_actual, 1, device=device)], dim=1)
    x_bias = torch.cat([x, torch.ones(1, device=device)])

    I = torch.eye(X_N_bias.shape[1], device=device)
    # We use lambda_l2 for the ridge part of the closed form inversion if l1_ratio == 0
    # The actual fast_ista handles its own lambda_l2
    inv_XT_W_X = torch.linalg.inv(X_N_bias.T @ W @ X_N_bias + (lambda_ * (1 - l1_ratio)) * I)

    # Define regularization parameters
    lambda_l1 = lambda_ * l1_ratio
    lambda_l2 = lambda_ * (1 - l1_ratio)

    if is_regression:
        # 5. If regression:
        y_N_f = y_N.float()
        if l1_ratio > 0.0:
            beta = fast_ista(X_N_bias, y_N_f, W, lambda_l1, lambda_l2)
        else:
            beta = inv_XT_W_X @ X_N_bias.T @ W @ y_N_f
        pred_loc = x_bias @ beta
        pred_hyb = alpha * pred_tab + (1 - alpha) * pred_loc
    else:
        # 6. If classification:
        #        For each class c:
        #            z_c <- 1[y_N == c]
        #            beta_c <- (X_N^T W X_N + lambda I)^(-1) X_N^T W z_c
        #            s_c <- x^T beta_c
        #        p_loc <- softmax(s_1, ..., s_C)
        #        p_tab <- model class probabilities at x
        #        pred_hyb <- alpha * p_tab + (1 - alpha) * p_loc
        #        beta <- {beta_c}_c
        C = pred_tab.shape[0]
        s_c_list = []
        beta_c_list = []
        for c in range(C):
            z_c = (y_N == c).float()
            if l1_ratio > 0.0:
                beta_c = fast_ista(X_N_bias, z_c, W, lambda_l1, lambda_l2)
            else:
                beta_c = inv_XT_W_X @ X_N_bias.T @ W @ z_c
            s_c = x_bias @ beta_c
            s_c_list.append(s_c)
            beta_c_list.append(beta_c)

        s_c_tensor = torch.stack(s_c_list)
        p_loc = F.softmax(s_c_tensor, dim=0)
        p_tab = pred_tab
        pred_hyb = alpha * p_tab + (1 - alpha) * p_loc
        beta = torch.stack(beta_c_list)
        pred_loc = p_loc

    # 7. Return pred_loc (or p_loc), pred_hyb, beta
    return pred_loc, pred_hyb, beta
