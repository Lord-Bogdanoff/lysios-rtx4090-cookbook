#!/bin/sh
set -eu

bundle=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
bwrap=${EVALPLUS_BWRAP:-/usr/bin/bwrap}
python=/usr/bin/python3.12
runtime=${EVALPLUS_RUNTIME:-"$bundle/runtime"}

if [ "$#" -ne 0 ]; then
    printf '%s\n' 'Usage: run-score.sh < solutions.jsonl > score.json' >&2
    exit 2
fi

cd "$bundle"
/usr/bin/sha256sum -c runtime-host.sha256 >&2

exec /usr/bin/nice -n 19 /usr/bin/timeout --kill-after=5s 600s "$bwrap" \
    --unshare-all --unshare-user --disable-userns --die-with-parent --new-session \
    --uid 65534 --gid 65534 --cap-drop ALL \
    --ro-bind "$python" "$python" \
    --ro-bind /usr/lib/python3.12 /usr/lib/python3.12 \
    --ro-bind /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu \
    --ro-bind /lib64/ld-linux-x86-64.so.2 /lib64/ld-linux-x86-64.so.2 \
    --ro-bind /usr/bin/prlimit /usr/bin/prlimit \
    --ro-bind "$runtime" /runtime \
    --ro-bind "$bundle/score.py" /runner/score.py \
    --ro-bind "$bundle/MbppPlus-v0.2.0.jsonl" /fixture/MbppPlus-v0.2.0.jsonl \
    --proc /proc --dev /dev \
    --perms 1777 --size 16777216 --tmpfs /dev/shm \
    --perms 1777 --size 2147483648 --tmpfs /tmp --chdir /tmp \
    --clearenv --setenv PATH /usr/bin --setenv HOME /tmp/home \
    --setenv XDG_CACHE_HOME /tmp/home/cache --setenv TMPDIR /tmp \
    --setenv LANG C.UTF-8 --setenv PYTHONUTF8 1 --setenv PYTHONDONTWRITEBYTECODE 1 \
    --setenv PYTHONNOUSERSITE 1 --setenv PYTHONPATH /runtime \
    --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv MKL_NUM_THREADS 1 \
    --setenv NUMEXPR_NUM_THREADS 1 --setenv TOKENIZERS_PARALLELISM false \
    --setenv HF_HUB_OFFLINE 1 --setenv HF_DATASETS_OFFLINE 1 \
    --setenv MBPP_OVERRIDE_PATH /fixture/MbppPlus-v0.2.0.jsonl \
    -- /usr/bin/prlimit --as=4294967296 --cpu=420 --core=0 --fsize=1610612736 --nofile=128 --nproc=64 -- \
    "$python" -P /runner/score.py
