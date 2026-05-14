# bash queue-bv.sh qwen3vl-train.sh qwen-SFT-train-stage2

script=$1 # e.g. scripts/train_ccc.sh
# config=$2 # e.g. configs/granite3.0/query-rewrite-replay-buffer-base-qlora.json
ordering=$2

job_name="ft_${ordering}"
num_gpus=8
compute_cores=1 #$((num_gpus * 8))
mem_size=$((num_gpus * 100))


log_dir="logs"
mkdir -p $log_dir
log_stdout=$log_dir/$job_name.stdout
log_stderr=$log_dir/$job_name.stderr
truncate -s 0 $log_stdout
truncate -s 0 $log_stderr

bsub \
    -G grp_vision \
    -g /grp_exploratory_new \
    -J $job_name \
    -n $compute_cores \
    -R "span[hosts=1]" \
    -gpu "num=${num_gpus}/task:mode=exclusive_process" \
    -M ${mem_size}G \
    -W 1000:00 \
    -o $log_stdout \
    -e $log_stderr \
    bash $script $ordering

exit 0