#!/bin/bash
# Throughput benchmark (CLAUDE.md section 3). Results: runs/_bench/*/train.log lines starting with BENCH.
cd "$(dirname "$0")/.." || exit 1
PY=~/anaconda3/envs/lign167-babylm/bin/python
export PYTORCH_ENABLE_MPS_FALLBACK=1
B="$PY -m src.train --bench_steps 25"
$B --run_name bench_student_bpe_fp32_mb16 --role student --tokenizer bpe --micro_batch 16 --amp none
$B --run_name bench_student_bpe_fp16_mb16 --role student --tokenizer bpe --micro_batch 16 --amp fp16
$B --run_name bench_student_bpe_bf16_mb16 --role student --tokenizer bpe --micro_batch 16 --amp bf16
$B --run_name bench_student_bpe_fp32_mb8 --role student --tokenizer bpe --micro_batch 8 --amp none
$B --run_name bench_teacher_bpe_fp32_mb8 --role teacher --tokenizer bpe --micro_batch 8 --amp none --lr 3e-4
$B --run_name bench_teacher_bpe_fp16_mb8 --role teacher --tokenizer bpe --micro_batch 8 --amp fp16 --lr 3e-4
$B --run_name bench_distill_bpe_fp32_mb8 --role student --condition distill --teacher_path runs/_bench/fake_teacher_bpe/final --tokenizer bpe --micro_batch 8 --amp none
$B --run_name bench_distill_bpe_fp16_mb8 --role student --condition distill --teacher_path runs/_bench/fake_teacher_bpe/final --tokenizer bpe --micro_batch 8 --amp fp16
$B --run_name bench_student_uni_fp32_mb16 --role student --tokenizer unigram --micro_batch 16 --amp none
echo BENCH_DONE
