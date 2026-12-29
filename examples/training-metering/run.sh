#!/bin/sh
# Keep the caller's working directory and pass signals straight to the trainer.
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
if [ "$#" -eq 0 ]; then
    set -- python "$here/toy.py"
fi
export PYTHONPATH="$here:$here/../..${PYTHONPATH:+:$PYTHONPATH}"
export TRAIN_OBS_BACKEND=metering TRAIN_OBS_ENABLED=1
exec "$@"
