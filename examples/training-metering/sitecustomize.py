"""Opt in only for interpreters started with the training metering launcher."""

import os

if os.getenv("TRAIN_OBS_ENABLED") == "1" and os.getenv("TRAIN_OBS_BACKEND") == "metering":
    from metering import install

    install()
