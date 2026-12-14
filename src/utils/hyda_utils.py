# hydra utils function to use function as _target_


def convert_to_tuple(obj):
    try:
        if obj is None or isinstance(obj, tuple):
            return obj
        return tuple(obj)
    except TypeError:
        return obj
