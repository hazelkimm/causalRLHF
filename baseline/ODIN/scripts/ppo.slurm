#!/bin/bash
#SBATCH -A xxx
#SBATCH -p xxx
#SBATCH -N 1
#SBATCH -t 4:00:00
#SBATCH -J "jobname"
#SBATCH --exclusive
export WANDB_API_KEY={KEY}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:32
WANDB=$WANDB_API_KEY
# export TRANSFORMERS_CACHE=xxx
# export TOKENIZERS_PARALLELISM=True

REWARD_MODEL_PATH="./ODIN/training/step2-reward-modeling/ODIN/two_head_Epoch_3_length_1.0_abs_ortho_1.0_LR_2e-5"
RESULTS="${GPFS}/${EXP_NAME}"
EPOCH=1
ACTOR_ZERO_STAGE=3
REWARD_ZERO_STAGE=3
REFERENCE_ZERO_STAGE=3
SEED=1234
ACTOR_LR=5e-7
KL_CTL=0.10
ONLINE_SFT_WARMUP_STEP=100

# some NCCL settings
export NCCL_IB_TIMEOUT=19
export NCCL_IB_SL=1
export CUDA_DEVICE_MAX_CONNECTIONS=1

DATASET="local/oasst_multi_turn"
EXP_NAME=ppo_3b_KL${KL_CTL}
WANDB_PROJECT="ppo-ODIN"
mkdir -p ${RESULTS}

read -r -d '' cmd <<EOF
echo "*******STARTING********" \
&& echo ${VAR} \
&& cd ${RESULTS} \
&& wandb login ${WANDB} \
&& deepspeed --master_addr='localhost' --master_port 12348 main_ppo.py \
   --data_path ${DATASET} \
   --data_split 0,0,10 \
   --actor_model_name_or_path ./ODIN/actor \
   --critic_model_name_or_path ./ODIN/critic \
   --reward_model_name_or_path ${REWARD_MODEL_PATH} \
   --num_padding_at_beginning 0 \
   --per_device_generation_batch_size 1 \
   --per_device_training_batch_size 2 \
   --per_device_eval_batch_size 1 \
   --generation_batches 1 \
   --ppo_epochs 4 \
   --max_answer_seq_len 1024 \
   --max_prompt_seq_len 1024 \
   --actor_learning_rate ${ACTOR_LR} \
   --actor_weight_decay 0.1 \
   --num_train_epochs 1 \
   --lr_scheduler_type constant \
   --gradient_accumulation_steps 8 \
   --actor_gradient_checkpointing \
   --disable_actor_dropout \
   --disable_reward_dropout \
   --num_warmup_steps 0 \
   --kl_ctl ${KL_CTL} \
   --gamma 0.99 \
   --deepspeed \
   --deepspeed_config ./ODIN/scripts/ppo_deepspeed_config.json \
   --offload \
   --offload_reward_model \
   --offload_reference_model \
   --reward_zero_stage ${REWARD_ZERO_STAGE} \
   --actor_zero_stage ${ACTOR_ZERO_STAGE} \
   --reference_zero_stage ${REFERENCE_ZERO_STAGE} \
   --enable_hybrid_engine \
   --output_dir ${RESULTS} \
   --wandb_exp_name ${EXP_NAME} \
   --wandb_project_name ${WANDB_PROJECT} \
   --save_answers \
   --save_at_final \
   2>&1 | tee ${RESULTS}/training.log
EOF

bash -c "${cmd}"
set +x