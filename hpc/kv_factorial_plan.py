"""Prespecified matched full-valued KV experiment; no outcome-based selection."""
SEEDS = [1729, 1730, 1731]
ARMS = ['keys', 'values', 'joint']
BOOKS = 12
PREDICTIONS = 16384
STEPS = 256
CAPACITY = 1024


def training_cases():
    return [(seed, arm) for seed in SEEDS for arm in ARMS]


def evaluation_policies():
    return ['natural', 'frozen'] + [f'{arm}-{seed}' for seed, arm in training_cases()]


def evaluation_cases():
    return [(policy, book) for policy in evaluation_policies() for book in range(BOOKS)]


def select_parameters(model, arm):
    if arm not in ['frozen'] + ARMS:
        raise ValueError(arm)
    selected = []
    for name, parameter in model.named_parameters():
        active = ((name.endswith('.virtual_keys') and arm in ['keys', 'joint']) or
                  (name.endswith('.virtual_values') and arm in ['values', 'joint']))
        parameter.requires_grad_(active)
        parameter.grad = None
        if active:
            selected.append(parameter)
    return selected
