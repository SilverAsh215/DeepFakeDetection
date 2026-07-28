"""
Configuration Utilities

Shared configuration helpers used across training scripts (teacher + distillation).
"""


def merge_args_to_config(config, args, skip_keys=None):
    """Merge command-line arguments into a config object.

    Generic function that works with any config dataclass (TrainingConfig,
    EKDDistillationConfig, etc.). Only overrides config fields where the
    argparse value is not None.

    Args:
        config: Config dataclass instance
        args:   Parsed argparse.Namespace
        skip_keys: Set of arg names to exclude from merging.
                   Default: {'config'}

    Returns:
        New config instance of the same type with merged values.
    """
    if skip_keys is None:
        skip_keys = {'config'}

    config_dict = config.__dict__.copy()

    for key, value in vars(args).items():
        if value is not None and key not in skip_keys:
            config_dict[key] = value

    return type(config)(**config_dict)
