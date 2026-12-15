"""Shared path configuration for the data-prep and age-analysis scripts/notebooks.

Set AGING_DATA_ROOT to the local mount/folder containing the study data. It
should contain the same subfolder structure the pipeline expects (see the
individual scripts/notebooks for the exact subfolder names used). Inputs and
generated intermediate/output files live under this same root.

    export AGING_DATA_ROOT=/path/to/study/data
"""

import os

_DATA_ROOT_ENV = "AGING_DATA_ROOT"


def _require_env(name):
    value = os.environ.get(name)
    if not value:
        raise EnvironmentError(
            f"{name} is not set. Set it to the local data directory before running "
            f"this script, e.g.: export {name}=/path/to/study/data"
        )
    return value


DATA_ROOT = _require_env(_DATA_ROOT_ENV)


def data_path(*parts):
    """Build a path under AGING_DATA_ROOT, e.g. data_path("raw", "cohort.csv")."""
    return os.path.join(DATA_ROOT, *parts)
