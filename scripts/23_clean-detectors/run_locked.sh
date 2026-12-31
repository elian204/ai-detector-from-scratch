#!/bin/bash
# Take the first free core lock of the shared machine, pin to it, one thread.
for n in $(seq -w 47 -1 0); do
  exec 9>"/run/user/$(id -u)/ah-cores/core$n.lock"
  if flock -n 9; then
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    exec taskset -c "$((10#$n))" "$@"
  fi
done
echo "no free core" >&2; exit 75
