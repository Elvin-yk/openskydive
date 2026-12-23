"""Offline desktop media and video -> protocol-v2 training drafts.

Run `python -m training.video_pipeline` for screenshots, videos and desktop
action logs. The specialist `training.video_pipeline.run` command turns
drawing recordings and games with logs into a temporal image + action dataset
whose labels are canonical ``openskydive.actions.v3`` actions serialized as
``openskydive.model_output.v2`` compact text (``box`` / ``line`` / ``circle`` /
``pen`` ...).

Specialist stages:
    ingest -> classify (GPU model) -> roi (CPU rules) -> extract (CPU rules)
    -> tag (GPU model) -> build_dataset (CPU) -> preview (CPU) -> validate
"""

__version__ = "0.1.0"

# Keep the offline coordinator independent of OpenCV and the vision operators.
CATEGORIES = ("os", "browser", "office", "drawing", "daily")
