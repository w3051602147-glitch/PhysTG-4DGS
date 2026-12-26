"""Config merging utilities with explicit CLI override precedence."""


def explicit_cli_dests(parser, argv):
    """Return the set of argparse destination names explicitly supplied on the CLI."""
    opt_to_dest = {}
    for action in parser._actions:
        for opt in action.option_strings:
            opt_to_dest[opt] = action.dest
    dests = set()
    for token in argv:
        if not token.startswith("-"):
            continue
        flag = token.split("=", 1)[0]
        if flag in opt_to_dest:
            dests.add(opt_to_dest[flag])
    return dests


def merge_hparams(args, config, cli_overrides=None):
    """Merge config dict groups onto parsed args without clobbering explicit CLI flags."""
    overrides = set(cli_overrides) if cli_overrides is not None else set()
    params = ["OptimizationParams", "ModelHiddenParams", "ModelParams", "PipelineParams"]
    for param in params:
        if param in config.keys():
            for key, value in config[param].items():
                if hasattr(args, key) and key not in overrides:
                    setattr(args, key, value)
    return args
