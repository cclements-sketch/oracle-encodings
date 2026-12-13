#!/bin/bash
# POD-SIDE worker for the dashboard (maze/dashboard): train ONE model, then score its checkpoints.
#   bash /workspace/maze/dashboard/pod/worker.sh <id> <grid> <seed> <code> <mode> <start> <epochs> <n_mazes> <ckpt_every> [<path_len> [<pos>]]
#     code   a graft code registered in maze/core/codes_*.py, or "base" (no graft)
#     mode   fixed | trainable | none        start  ae (<ADJLIST_END>) | oe (<ORIGIN_END>) | as (<ADJLIST_START>)
#     start as is the only rule of the solpath and solmem codes and no other code has it; the dashboard picks it for them by itself
#     compassdummy = compass with the adjacency list blanked to `;` (start ae or oe, like compass): train.py turns
#     --dummy_data on for that code, and eval_ckpts.py blanks its prompts because the checkpoint says dummy_data
#     path_len   optional, 0 or missing = off.  L > 0 is the length-generalisation experiment: train only on mazes whose
#                solution path has fewer than L cells (train.py --path_len_lt L), and score the checkpoints on held-out
#                mazes with shorter and with longer solutions separately (eval_ckpts.py --split_len L).  Run ids carry -L<L>.
#     pos        optional, missing = standard.  The model's positional embedding (train.py --pos_emb): standard (learned
#                absolute table) | rope1d (ordinary RoPE over the sequence index) | rope2d | rope2d-seq (2D rotary),
#                see maze/core/model.py.  Run ids carry -rope1d / -rope2d / -rope2dseq.
#                A rotary run writes torch checkpoints only (no .zanj: train.py skips it and says so in train.log);
#                eval_ckpts.py reads the scheme from the checkpoint, so scoring needs no flag.
# Scoring always asks for the rotation offset test (eval_ckpts.py --shift_offsets 1,2,4,8); only solpath runs have
# a rotation to offset, every other run ignores it.
# Same trainer flags and the same wandb watchdog as maze/paper/codes/worker.sh, but only the solve-rate
# evaluation (maze/paper/curves/eval_ckpts.py) runs afterwards -- no probes / ablations / distance sets.
# Everything lands in /workspace/dash/runs/<id>/ ; the file `state` there is what the dashboard reads.
# The maze dataset is built with --gen_reproducible (maze/core/mazegen.py), so every pod builds the SAME mazes
# from the same settings; it lives in /workspace/data/reproducible, apart from datasets built the old way.
# Its fingerprint goes to runs/<id>/dataset.sha256, which the dashboard compares across pods.
cd /workspace; export PYTHONUNBUFFERED=1
id=$1; g=$2; s=$3; code=$4; m=$5; st=$6; E=$7; N=$8; CK=$9; L=${10:-0}; P=${11:-standard}
case "$L" in ''|*[!0-9]*) L=0;; esac
case "$P" in rope1d|rope2d|rope2d-seq) ;; *) P=standard;; esac
ROOT=/workspace/dash; JOB=$ROOT/runs/$id; ST=$ROOT/STATUS
mkdir -p "$JOB" /workspace/data/reproducible /workspace/evalsets
[ -f "$JOB/DONE" ] && { echo "[$(date +%H:%M:%S)] $id already done, skipped" >> $ST; exit 0; }
say()   { echo "[$(date +%H:%M:%S)] $id: $1" >> $ST; }
state() { echo "$1" > "$JOB/state"; }
fail()  { say "$1"; state "failed: $1"; exit 1; }
# Training logs to W&B offline unless the dashboard's "log training live" option is on AND the pod has a key.
# (Online, the trainer also uploads the final model twice, ~70 MB per run; the results upload in
# finish.sh is separate and does not need this.)
TRAIN_ONLINE=0; [ -f $ROOT/finish.conf ] && . $ROOT/finish.conf
{ [ "$TRAIN_ONLINE" = 1 ] && [ -f ~/.netrc ] && grep -q api.wandb.ai ~/.netrc; } || export WANDB_MODE=offline

case "$st" in oe) START=origin_end;; as) START=adjlist_start;; *) START=adjlist_end;; esac
tcode=$code; [ "$code" = base ] && { tcode=edge; m=none; START=adjlist_end; }   # the trainer ignores the code when --inject none
TRAIN_FLAGS="--dataset_base_path /workspace/data/reproducible --gen_reproducible True --wandb_project maze-codes --padding_mode right --precision bf16 --save_zanj False --zanj_final True --ckpt_every $CK --ckpt_early 0,100,200,400 --loss_csv True --n_mazes $N --grid_n $g --seed $s"

LEN_TRAIN=""; LEN_EVAL=""; LEN_TEST=""
[ "$L" -gt 0 ] && { LEN_TRAIN="--path_len_lt $L"; LEN_EVAL="--split_len $L"; LEN_TEST=test_pathlen; }
POS_TRAIN=""; POS_TEST=""
[ "$P" != standard ] && { POS_TRAIN="--pos_emb $P"; POS_TEST=test_rope; }

state "testing"; say "start (g$g s$s $code $m $st e$E n$N$([ "$L" -gt 0 ] && echo " paths<$L")$([ "$P" != standard ] && echo " $P"))"
for t in test_graft_start test_${code%1h} $LEN_TEST $POS_TEST; do    # this job's code test, as in paper/codes/worker.sh
  [ -f maze/core/tests/$t.py ] || continue
  python -u maze/core/tests/$t.py > "$JOB/$t.log" 2>&1 || fail "$t FAILED"
done

state "dataset"
python -u maze/core/train.py --inject none --base_path $ROOT/pretok $TRAIN_FLAGS --pretok_only > "$JOB/pretok.log" 2>&1 || fail "DATASET FAILED"
sed -n 's/^dataset sha256: \([0-9a-f]\{64\}\)$/\1/p' "$JOB/pretok.log" | tail -1 > "$JOB/dataset.sha256"

state "training"; say "dataset ready; training"
LOG=$JOB/train.log; base=$JOB/run
rm -rf "$base"      # a half-finished earlier attempt would confuse the run-dir lookup below
python -u maze/core/train.py --inject $m --inject_code $tcode --inject_start $START --base_path $base --epochs $E $LEN_TRAIN $POS_TRAIN $TRAIN_FLAGS > $LOG 2>&1 &
pid=$!
finddir() { RUN=$(ls -d $base/fast-inj-$m-*/ $base/fast-baseline*/ 2>/dev/null | head -1); RUN=${RUN%/}; }
# watchdog: wandb shutdown sometimes hangs train.py after "done" (final checkpoints already written) -> kill it and carry on
while kill -0 $pid 2>/dev/null; do
  finddir
  if [ -n "$RUN" ] && [ -f "$RUN/model.final.pt" ] && grep -q "INFO done" $LOG; then
    sleep 90; kill -0 $pid 2>/dev/null && { kill $pid; sleep 5; pkill -9 -f wandb-service; say "watchdog: killed hung trainer after done"; }; break
  fi
  sleep 30
done
wait $pid 2>/dev/null; rc=$?
finddir
[ -n "$RUN" ] && [ -f "$RUN/model.final.pt" ] || fail "TRAIN FAILED rc=$rc (see $LOG)"

state "evaluating"; say "training done; scoring checkpoints"
python -u maze/paper/curves/eval_ckpts.py --run_dir "$RUN" --grid_n $g $LEN_EVAL --shift_offsets 1,2,4,8 > "$JOB/eval.log" 2>&1 || fail "EVAL FAILED (see $JOB/eval.log)"
[ -f "$RUN/eval/metrics.json" ] || fail "EVAL wrote no metrics.json"
rm -rf "$RUN/checkpoints/"model.iter_*.pt "$RUN/wandb"     # keep model.final.pt + injector checkpoints, drop the bulk
touch "$JOB/DONE"; state "done"; say "done"
