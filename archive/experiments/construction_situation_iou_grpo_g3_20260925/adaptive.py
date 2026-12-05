"""Bounded accuracy-priority controller, applied after reward-wise normalization."""
from __future__ import annotations
import json
import math
from pathlib import Path


class AccuracyController:
    """Adjust the next update's accuracy weight using an EMA of raw rollout accuracy."""

    def __init__(self, baseline, tolerance=.02, initial=1., rate=.05, lower=0., upper=5., alpha=.1):
        """Start at G2's weight and record every parameter needed for exact resume."""
        values=(baseline,tolerance,initial,rate,lower,upper,alpha)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Controller parameters must be finite')
        if not (0 <= baseline <= 1 and 0 <= tolerance < 1 and 0 <= lower <= initial <= upper and rate >= 0 and 0 < alpha <= 1):
            raise ValueError('Invalid controller bounds or rates')
        self.params=dict(baseline=baseline,tolerance=tolerance,initial=initial,rate=rate,lower=lower,upper=upper,alpha=alpha)
        self.target=max(0.,baseline-tolerance)
        self.value=initial
        self.ema=baseline
        self.updates=0

    def update(self, values):
        """Use unnormalized accuracy; absent batches are skipped, measured zero is retained."""
        observed=[float(v) for v in values if v is not None]
        before=self.value
        if not observed:
            return dict(updated=False,reason='no_observations',lambda_before=before,lambda_after=before)
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in observed):
            raise ValueError('Accuracy observations must be in [0,1]')
        mean=sum(observed)/len(observed)
        self.ema=(1-self.params['alpha'])*self.ema+self.params['alpha']*mean
        violation=self.target-self.ema
        self.value=min(self.params['upper'],max(self.params['lower'],before+self.params['rate']*violation))
        self.updates+=1
        return dict(updated=True,observations=len(observed),raw_accuracy=mean,ema_accuracy=self.ema,
                    target=self.target,violation=violation,lambda_before=before,lambda_after=self.value,
                    updates=self.updates,applies_to='next_optimizer_step')

    def state_dict(self):
        """Checkpoint λ and its EMA together, including the fixed calibration parameters."""
        return dict(params=self.params.copy(),target=self.target,value=self.value,ema=self.ema,updates=self.updates)

    def load_state_dict(self,state):
        """Reject resume with different controller parameters or incomplete state."""
        if state['params']!=self.params or state['target']!=self.target:
            raise ValueError('Adaptive controller identity changed')
        value,ema,updates=state['value'],state['ema'],state['updates']
        if not (math.isfinite(value) and self.params['lower'] <= value <= self.params['upper'] and
                math.isfinite(ema) and 0 <= ema <= 1 and type(updates) is int and updates >= 0):
            raise ValueError('Invalid adaptive checkpoint state')
        self.value,self.ema,self.updates=value,ema,updates


def from_config(config):
    """Require a complete train-only Focus-SFT calibration with matching sampling settings."""
    options=config['adaptive_accuracy']
    from calibration_contract import verify_report
    baseline=verify_report(config)
    return AccuracyController(baseline['accuracy'],options['tolerance'],options['lambda_initial'],
                              options['lambda_learning_rate'],options['lambda_min'],options['lambda_max'],options['ema_alpha'])
