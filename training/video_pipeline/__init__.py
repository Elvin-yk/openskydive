"""Video -> protocol-v2 action dataset pipeline (pilot).

Turns raw screen-recording videos (artist/drawing screencasts first; game
recordings via a future domain adapter) into a temporal image + action dataset
whose labels are canonical ``openskydive.actions.v3`` actions serialized as
``openskydive.model_output.v2`` compact text (``box`` / ``line`` / ``circle`` /
``pen`` ...).

Stages:
    ingest -> classify (GPU model) -> roi (CPU rules) -> extract (CPU rules)
    -> tag (GPU model) -> build_dataset (CPU) -> preview (CPU) -> validate
"""

__version__ = "0.1.0"
