"""Validation-only stopping, independent from strict best-checkpoint selection."""
import math


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0001):
        if patience < 1 or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError('Invalid early-stopping settings')
        self.patience, self.min_delta = patience, min_delta
        self.best_mae = float('inf')
        self.best_epoch = None
        self.reference_mae = None
        self.bad_checks = 0

    def observe(self, mae, epoch):
        if not math.isfinite(mae): raise ValueError('Non-finite validation MAE')
        is_best = mae < self.best_mae
        if is_best: self.best_mae, self.best_epoch = mae, epoch
        if self.reference_mae is None or self.reference_mae - mae > self.min_delta:
            self.reference_mae, self.bad_checks = mae, 0
        else:
            self.bad_checks += 1
        return is_best, self.bad_checks >= self.patience

    def state_dict(self):
        return dict(vars(self)) | {'best_mae': self.best_mae if self.best_epoch is not None else None}

    def restore(self, state):
        if state['patience'] != self.patience or state['min_delta'] != self.min_delta:
            raise ValueError('Early-stopping configuration differs from checkpoint')
        self.best_mae = state['best_mae'] if state['best_mae'] is not None else float('inf')
        self.best_epoch = state['best_epoch']
        self.reference_mae = state['reference_mae']
        self.bad_checks = state['bad_checks']
