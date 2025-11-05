import numpy as np
import tensorflow as tf

@tf.function
def _forward_pass(model, x, training=True):
    # training=True keeps Dropout active
    return model(x, training=training)

def mc_predict(model, x, passes: int = 20, batch_size: int = 128):
    preds = []
    for _ in range(passes):
        y = _forward_pass(model, x, training=True)
        preds.append(y.numpy())
    preds = np.stack(preds, axis=0)  # [passes, N, C]
    mean_probs = preds.mean(axis=0)  # [N, C]
    var_probs  = preds.var(axis=0)   # [N, C]
    # predictive variance per sample
    sample_var = var_probs.sum(axis=1)  # [N]
    return mean_probs, sample_var
