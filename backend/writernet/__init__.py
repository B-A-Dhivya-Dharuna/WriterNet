"""WriterNet backend package.

Heavy modules (torch, transformers) are imported lazily so lightweight modules
such as writernet.linefinder, writernet.metrics and writernet.speech can be
used and tested without them. Public names are unchanged.
"""
_LAZY = {'WriterNetService', 'WriterNet', 'PadLine', 'PAIR_THRESHOLD', 'CLUSTER_THRESHOLD', 'cluster_embeddings'}


def __getattr__(name):
    if name in _LAZY:
        from . import core
        return getattr(core, name)
    raise AttributeError(name)
