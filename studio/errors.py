"""The studio's one exception type, shared by pipeline.py and train_options.py."""


class StudioError(Exception):
    """A request that cannot be carried out; the message is shown to the user."""
