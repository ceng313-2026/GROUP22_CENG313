import copy

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight

try:
    import timm
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except ImportError:
    timm = None
    torch = None
    nn = None
    DataLoader = None


def train_baseline(X_train, y_train, n_estimators=100, random_state=42):
    model = RandomForestClassifier(
        n_estimators=n_estimators, random_state=random_state
    )
    model.fit(X_train, y_train)
    return model


def build_lgbm_model(num_classes=5, random_state=42, **overrides):
    params = dict(
        objective="multiclass",
        num_class=num_classes,
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=15,
        reg_alpha=0.1,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    params.update(overrides)
    return lgb.LGBMClassifier(**params)


def train_lgbm_cv(X_train, y_train, X_val, num_classes=5, n_splits=5, random_state=42, **overrides):
    """
    Trains a 5-fold stratified LightGBM ensemble and returns out-of-fold train
    probabilities, averaged validation probabilities, and trained fold models.
    """
    y_train_arr = np.asarray(y_train)
    oof_proba = np.zeros((len(X_train), num_classes), dtype=np.float32)
    val_proba = np.zeros((len(X_val), num_classes), dtype=np.float32)
    models = []

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train_arr)):
        X_tr = X_train.iloc[tr_idx] if hasattr(X_train, "iloc") else X_train[tr_idx]
        X_va = X_train.iloc[va_idx] if hasattr(X_train, "iloc") else X_train[va_idx]
        y_tr, y_va = y_train_arr[tr_idx], y_train_arr[va_idx]

        model = build_lgbm_model(
            num_classes=num_classes,
            random_state=random_state + fold,
            **overrides,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )

        oof_proba[va_idx] = model.predict_proba(X_va)
        val_proba += model.predict_proba(X_val) / n_splits
        models.append(model)

    return oof_proba, val_proba, models


class BirdAudioCNN(nn.Module if nn is not None else object):
    """
    Pretrained 2D CNN backbone (via timm) for log-Mel spectrogram classification.
    """

    def __init__(self, backbone_name="efficientnet_b0", num_classes=5, pretrained=True, drop_rate=0.3):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )

    def forward(self, x):
        return self.backbone(x)


def _mixup_batch(x, y, alpha=0.4):
    if alpha <= 0.0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[perm]
    return mixed_x, y, y[perm], lam


def _compute_auc_safe(y_true, y_proba, num_classes):
    classes = list(range(num_classes))
    y_bin = label_binarize(y_true, classes=classes)
    if num_classes == 2:
        return float(roc_auc_score(y_true, y_proba[:, 1]))
    return float(roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro"))


@torch.no_grad() if torch is not None else (lambda fn: fn)
def predict_cnn(model, loader, device):
    model.eval()
    all_probs = []
    all_targets = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(y.numpy())
    return np.vstack(all_probs), np.concatenate(all_targets)


def train_cnn_model(
    train_dataset,
    val_dataset,
    num_classes=5,
    backbone_name="efficientnet_b0",
    epochs=15,
    batch_size=32,
    lr=1e-3,
    weight_decay=1e-4,
    mixup_alpha=0.3,
    num_workers=2,
    seed=42,
    device=None,
):
    """
    Trains a 2D CNN on log-Mel spectrograms with class-weighted loss, Mixup,
    CosineAnnealingLR, and mixed precision on CUDA.
    Returns (best_model, best_val_probs, history).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = BirdAudioCNN(
        backbone_name=backbone_name,
        num_classes=num_classes,
        pretrained=True,
        drop_rate=0.3,
    ).to(device)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=train_dataset.labels,
    )
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_auc = -1.0
    best_state = None
    best_val_probs = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            use_mixup = mixup_alpha > 0.0 and np.random.rand() < 0.5

            with torch.amp.autocast("cuda", enabled=use_amp):
                if use_mixup:
                    x_mix, y_a, y_b, lam = _mixup_batch(x, y, alpha=mixup_alpha)
                    logits = model(x_mix)
                    loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
                else:
                    logits = model(x)
                    loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * x.size(0)
            n_samples += x.size(0)

        scheduler.step()
        train_loss = running_loss / max(n_samples, 1)

        # Validation pass
        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        val_probs_list = []
        val_targets_list = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits, y)
                val_loss_sum += float(loss.item()) * x.size(0)
                val_n += x.size(0)
                val_probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
                val_targets_list.append(y.cpu().numpy())

        val_loss = val_loss_sum / max(val_n, 1)
        val_probs = np.vstack(val_probs_list)
        val_targets = np.concatenate(val_targets_list)
        val_auc = _compute_auc_safe(val_targets, val_probs, num_classes)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Macro ROC-AUC: {val_auc:.4f}"
        )

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
            best_val_probs = val_probs.copy()

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val_probs, history


def fuse_probabilities(prob_list, weights):
    """
    Combines predicted probability matrices using normalized convex weights.
    """
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    fused = np.zeros_like(prob_list[0], dtype=np.float64)
    for prob, weight in zip(prob_list, w):
        fused += weight * prob
    return fused


def search_fusion_weights(cnn_proba, tab_proba, y_true, num_classes=5, step=0.05):
    """
    Grid-searches the blending weight alpha in [0, 1] for:
        fused = alpha * cnn_proba + (1 - alpha) * tab_proba
    Returns (best_alpha, best_auc, best_proba).
    """
    best_alpha = 0.5
    best_auc = -1.0
    best_proba = None

    for alpha in np.arange(0.0, 1.0 + 1e-9, step):
        blended = fuse_probabilities([cnn_proba, tab_proba], [alpha, 1.0 - alpha])
        auc = _compute_auc_safe(y_true, blended, num_classes)
        if auc > best_auc:
            best_auc = auc
            best_alpha = float(round(alpha, 2))
            best_proba = blended

    return best_alpha, best_auc, best_proba
