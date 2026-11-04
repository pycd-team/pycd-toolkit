"""Completeness checks for serialized model architecture state."""


def require_disengcd_architecture(state):
    """Reject incomplete checkpoints instead of filling trained architecture randomly."""
    required = ['FusionLayer1.' + name for name in
                ('_as_seq_0', '_as_last_seq_0', '_as_res_0', '_as_last_res_0')]
    missing = [name for name in required if name not in state]
    if missing:
        raise ValueError('Missing trained DisenGCD architecture state: ' + ', '.join(missing))
