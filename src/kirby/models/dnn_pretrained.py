"""Sklearn-compatible DNN with optional pre-trained weight initialization.

Used for Imrie-style transfer learning: pre-train on broad ChEMBL data,
then fine-tune on specific downstream tasks.

Critical design constraint: __init__ must NOT instantiate any PyTorch objects.
All torch objects are created in fit() to ensure deepcopy() works (required by
_evaluate_single in find_best_hybrid.py).

Reference:
  Imrie et al. (2018). JCIM 58(11):2319-2330.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


_GROUPS_WARNED = False


class PretrainedDNNRegressor(BaseEstimator, RegressorMixin):
    """DNN with optional pre-trained weight initialization.

    sklearn-compatible: __init__ stores only hyperparams (no torch objects).
    Weights loaded from disk inside fit(), so deepcopy() works safely.

    Args:
        hidden_sizes: Hidden layer sizes.
        dropout: Dropout rate.
        pretrained_path: Path to .pt file with pre-trained weights (str).
        finetune_lr: Learning rate for fine-tuning (10x lower than pre-training).
        freeze_layers: Number of hidden layers to freeze.
            0 = full fine-tuning (default, Imrie's approach).
            -1 = freeze ALL hidden layers, train only output layer (linear probing).
        epochs: Maximum training epochs.
        batch_size: Mini-batch size.
        patience: Early stopping patience.
        random_state: Random seed.
        zero_shot: If True, no fine-tuning at all — load pretrained weights and
            the pretrain feature scaler from the checkpoint, then predict
            directly. Requires a checkpoint carrying 'feat_mean'/'feat_scale'.
            Ignores epochs/finetune_lr/freeze_layers. Used as the zero-shot
            transfer baseline.
        feature_choice: which features the matrix passed to fit() holds, as
            (representation name, feature index) pairs in the feature order of
            the matrix, or the `feature_info` dict a hybrid rebuild produced
            (`kirby.stored_feature_choice.feature_pairs` turns one into the
            other). When the checkpoint records its own feature choice, the two
            are compared and a different set of features is refused even when
            the widths agree. Left None, only the width is checked and a line
            says so.
    """

    def __init__(self, hidden_sizes=(256, 128, 64), dropout=0.2,
                 pretrained_path=None, finetune_lr=0.0001,
                 freeze_layers=0, epochs=200, batch_size=256,
                 patience=20, random_state=42, zero_shot=False,
                 feature_choice=None):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.pretrained_path = pretrained_path
        self.finetune_lr = finetune_lr
        self.freeze_layers = freeze_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state
        self.zero_shot = zero_shot
        self.feature_choice = feature_choice

    def _build_net(self, input_dim):
        import torch.nn as nn
        layers = []
        prev = input_dim
        for h in self.hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def _check_feature_choice(self, checkpoint, input_dim):
        """Refuse a checkpoint trained on different features from the ones
        given, even when the two matrices are the same width.

        The checkpoint records one (representation name, feature index) pair
        per feature it was trained on, and `feature_choice` says what the
        matrix being fitted holds. Two different hybrids of the same width used
        to load into each other without a word, because only the width was
        compared. Either list being absent leaves the width check as the only
        one there is, and prints one line saying so.
        """
        from kirby.stored_feature_choice import (
            CHECKPOINT_KEY, check_feature_pairs,
        )

        saved = None
        if isinstance(checkpoint, dict):
            saved = checkpoint.get(CHECKPOINT_KEY)

        if saved is None:
            print(f"  WARNING: checkpoint '{self.pretrained_path}' records "
                  f"width only ({input_dim} features), not which features it "
                  f"was trained on, so the width is the only thing checked.")
            return
        if self.feature_choice is None:
            print(f"  WARNING: checkpoint '{self.pretrained_path}' records "
                  f"which features it was trained on, but this fit named none "
                  f"(feature_choice=None), so the width is the only thing "
                  f"checked.")
            return

        check_feature_pairs(
            saved, self.feature_choice,
            where=f"the pre-trained network '{self.pretrained_path}'")

    def _load_pretrained(self, net, input_dim):
        """Load pre-trained weights from disk. Validates input_dim match and,
        when both sides record them, the features themselves.

        Returns the checkpoint dict (or None if the file was a bare
        state_dict) so callers can read extra fields, e.g. the pretrain
        feature scaler for zero-shot transfer.
        """
        import torch

        checkpoint = torch.load(self.pretrained_path, map_location='cpu',
                                weights_only=True)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            saved_input_dim = checkpoint.get('input_dim')
            if saved_input_dim is not None and saved_input_dim != input_dim:
                raise ValueError(
                    f"Pre-trained model expects input_dim={saved_input_dim}, "
                    f"but got {input_dim}. Rep mismatch?")
        else:
            state_dict = checkpoint
            checkpoint = None

        self._check_feature_choice(checkpoint, input_dim)

        # Load all weights (hidden + output) — output dim is (64→1) for both
        # pre-training (pIC50 regression) and downstream (regression)
        net.load_state_dict(state_dict)
        return checkpoint

    def _fit_zero_shot(self, X):
        """Zero-shot transfer: pretrained weights + pretrain scaler, no training.

        The net's weights only make sense on input scaled by the SAME
        StandardScaler fit on the pretraining corpus — so we load that scaler
        from the checkpoint rather than re-fitting on the (vet) downstream set,
        and un-normalize predictions with the pretrain y-stats. Faithful
        zero-shot: nothing about the downstream labels touches the model.
        """
        net = self._build_net(X.shape[1])
        checkpoint = self._load_pretrained(net, X.shape[1])

        if not isinstance(checkpoint, dict) or 'feat_mean' not in checkpoint:
            raise ValueError(
                f"Checkpoint '{self.pretrained_path}' has no 'feat_mean'/"
                f"'feat_scale' — it predates the zero-shot scaler fix. "
                f"Re-run pretrain_chembl_dnn.py to regenerate it.")

        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler()
        sc.mean_ = np.asarray(checkpoint['feat_mean'], dtype=np.float64)
        sc.scale_ = np.asarray(checkpoint['feat_scale'], dtype=np.float64)
        sc.var_ = sc.scale_ ** 2
        sc.n_features_in_ = sc.mean_.shape[0]
        self.feat_scaler_ = sc

        self.y_mean_ = float(checkpoint.get('y_mean', 0.0))
        self.y_std_ = float(checkpoint.get('y_std', 1.0))

        net.eval()
        self.model_ = net
        self.input_dim_ = X.shape[1]
        return self

    def _freeze_layers(self, net):
        """Freeze hidden layers based on freeze_layers setting."""
        if self.freeze_layers == 0:
            return  # Full fine-tuning

        # Count hidden layer blocks (Linear+ReLU+Dropout = 3 modules each)
        n_hidden = len(self.hidden_sizes)

        if self.freeze_layers == -1:
            # Freeze ALL hidden layers, train only output layer
            layers_to_freeze = n_hidden
        else:
            layers_to_freeze = min(self.freeze_layers, n_hidden)

        # Each hidden block = 3 modules (Linear, ReLU, Dropout)
        # Output layer is the last module in the Sequential
        n_modules_to_freeze = layers_to_freeze * 3
        for mod_idx, module in enumerate(net):
            if mod_idx < n_modules_to_freeze:
                for p in module.parameters():
                    p.requires_grad = False

    def fit(self, X, y, groups=None):
        import torch
        import torch.nn as nn
        from sklearn.preprocessing import StandardScaler

        rng = np.random.RandomState(self.random_state)
        torch.manual_seed(self.random_state)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()

        if self.zero_shot:
            return self._fit_zero_shot(X)

        # Z-normalize features. Prefer the pretrain feature scaler stored on
        # the checkpoint (so DNN-TL sees the SAME scaling DNN was pretrained
        # on, and so binary reps are not silently treated differently from
        # DNN-scratch — both should see consistent inputs). Fall back to
        # refitting on downstream data if the checkpoint predates the scaler
        # save (warn so the inconsistency is visible).
        ckpt_for_scaler = None
        if self.pretrained_path is not None:
            try:
                import torch as _torch
                ckpt_for_scaler = _torch.load(
                    self.pretrained_path, map_location='cpu',
                    weights_only=True)
            except Exception:
                ckpt_for_scaler = None

        if (isinstance(ckpt_for_scaler, dict)
                and 'feat_mean' in ckpt_for_scaler
                and 'feat_scale' in ckpt_for_scaler):
            sc = StandardScaler()
            sc.mean_ = np.asarray(ckpt_for_scaler['feat_mean'],
                                  dtype=np.float64)
            sc.scale_ = np.asarray(ckpt_for_scaler['feat_scale'],
                                   dtype=np.float64)
            sc.var_ = sc.scale_ ** 2
            sc.n_features_in_ = sc.mean_.shape[0]
            self.feat_scaler_ = sc
            X = self.feat_scaler_.transform(X).astype(np.float32)
        else:
            if self.pretrained_path is not None:
                print(f"  WARNING: checkpoint {self.pretrained_path} has no "
                      f"'feat_mean'/'feat_scale' — refitting StandardScaler "
                      f"on downstream data (inconsistent with pretrain).")
            self.feat_scaler_ = StandardScaler()
            X = self.feat_scaler_.fit_transform(X).astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # Z-normalize targets
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) if y.std() > 1e-8 else 1.0
        y_norm = (y - self.y_mean_) / self.y_std_

        # 80/20 holdout for early stopping. Use group-aware split when groups
        # are provided so the internal ES holdout does not leak scaffolds from
        # the outer CV's train fold into its ES validation.
        n = len(y)
        if groups is not None:
            from sklearn.model_selection import GroupShuffleSplit
            groups_arr = np.asarray(groups)
            if len(groups_arr) != n:
                raise ValueError(
                    f"groups length {len(groups_arr)} != X length {n}")
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                    random_state=42)
            train_idx, ho_idx = next(gss.split(X, y_norm, groups=groups_arr))
        else:
            global _GROUPS_WARNED
            if not _GROUPS_WARNED:
                import warnings as _warnings
                _warnings.warn(
                    "PretrainedDNNRegressor.fit called without groups — internal "
                    "early-stopping split is random and may leak scaffolds.",
                    stacklevel=2)
                _GROUPS_WARNED = True
            idx = rng.permutation(n)
            split = int(0.8 * n)
            train_idx, ho_idx = idx[:split], idx[split:]

        X_train = torch.from_numpy(X[train_idx])
        y_train = torch.from_numpy(y_norm[train_idx])
        X_ho = torch.from_numpy(X[ho_idx])
        y_ho = torch.from_numpy(y_norm[ho_idx])

        device = torch.device('cpu')
        net = self._build_net(X.shape[1]).to(device)

        # Load pre-trained weights if available
        if self.pretrained_path is not None:
            self._load_pretrained(net, X.shape[1])

        # Freeze layers if requested
        self._freeze_layers(net)

        # Only optimize parameters that require gradients
        trainable_params = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=self.finetune_lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5)
        criterion = nn.MSELoss()

        best_ho_loss = float('inf')
        best_state = None
        patience_counter = 0

        for epoch in range(self.epochs):
            net.train()
            perm = torch.randperm(len(X_train))

            for start in range(0, len(X_train), self.batch_size):
                batch_idx = perm[start:start + self.batch_size]
                xb = X_train[batch_idx].to(device)
                yb = y_train[batch_idx].to(device)

                optimizer.zero_grad()
                pred = net(xb).squeeze(-1)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

            # Holdout eval
            net.eval()
            with torch.no_grad():
                ho_pred = net(X_ho.to(device)).squeeze(-1)
                ho_loss = criterion(ho_pred, y_ho.to(device)).item()

            scheduler.step(ho_loss)

            if ho_loss < best_ho_loss:
                best_ho_loss = ho_loss
                best_state = {k: v.cpu().clone()
                              for k, v in net.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        self.model_ = net
        self.input_dim_ = X.shape[1]
        return self

    def predict(self, X):
        import torch
        X = np.asarray(X, dtype=np.float32)
        # Apply same scaling as fit() (matches pre-training normalization)
        if hasattr(self, 'feat_scaler_'):
            X = self.feat_scaler_.transform(X).astype(np.float32)
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        self.model_.eval()
        with torch.no_grad():
            pred = self.model_(torch.from_numpy(X)).squeeze(-1).numpy()
        return pred * self.y_std_ + self.y_mean_
