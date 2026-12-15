# Shared path configuration for the mortality-analysis R scripts.
#
# Set AGING_DATA_ROOT to the local mount/folder containing the study data. It
# should contain the same subfolder structure the pipeline expects (see the
# individual scripts for the exact subfolder names used). Inputs and
# generated intermediate/output files live under this same root.
#
#   Sys.setenv(AGING_DATA_ROOT = "/path/to/study/data")
# or, from the shell before launching R:
#   export AGING_DATA_ROOT=/path/to/study/data

.data_root <- Sys.getenv("AGING_DATA_ROOT")
if (!nzchar(.data_root)) {
  stop(
    "AGING_DATA_ROOT is not set. Set it to the local data directory before ",
    "running this script, e.g.: Sys.setenv(AGING_DATA_ROOT = \"/path/to/study/data\")"
  )
}

data_path <- function(...) {
  file.path(.data_root, ...)
}
