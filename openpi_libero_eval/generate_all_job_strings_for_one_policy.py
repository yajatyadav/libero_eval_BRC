# variant of generate_batch_script that will generate all possible "python ..." commands to execute, and chunk them into batches so that each batch can then be sent to a gpu
import os
import copy
import itertools
import numpy as np
from libero.libero import benchmark
import logging

ID_GENERALIST_run_file = 'id_gen_eval.py'
OOD_run_file = 'ood_eval.py'

## editing zone:
# RESULTS_ROOT_DIR = "../../libero_eval_data/"

# ID config
# EVAL_TASK_SUITE = "libero_10"
# ID_EVAL_NUM_TRIALS_PER_TASK = 25

# generalist config
GENERALIST_TASK_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_90", "libero_10"]

# environment variables to be attached to each job
xla_flags = os.environ.get('XLA_FLAGS', '')
xla_flags += ' --xla_gpu_triton_gemm_any=True'


ENV_STR_PREFIX = f"""
XLA_FLAGS = {xla_flags}
MUJOCO_GL = egl
WANDB__SERVICE_WAIT = 86400
XLA_PYTHON_CLIENT_PREALLOCATE = false
OMP_NUM_THREADS = 1
OPENBLAS_NUM_THREADS = 1
MKL_NUM_THREADS = 1
VECLIB_MAXIMUM_THREADS = 1
NUMEXPR_NUM_THREADS = 1
"""


# GENERALIST_NUM_TASKS_PER_SUITE = -1 # -1 means test all :)
# GENERALIST_NUM_TRIALS_PER_TASK = 20

# OOD config
# OOD_NUM_ENVS = 5
# OOD_NUM_TRIALS_PER_TASK = 10

# OOD_EASY_OPTIONS = " --expansion_half_len_factor 0.3 --min_distractors 1 --max_distractors 3 "
# OOD_HARD_OPTIONS = " --expansion_half_len_factor 0.4 --min_distractors 1 --max_distractors 3 --permute_objs_of_interest --remove_train_distractors "
# OOD_HARD_OPTIONS = " --expansion_half_len_factor 0.0 --min_distractors 0 --max_distractors 0 --do_translation --translation_scales_dict '{\"moka_pot_1\": (0.0, 0.0), \"flat_stove_1\": (0.07, 0.0)}' "
# OOD_HARD_OPTIONS = " --expansion_half_len_factor 0.0 --min_distractors 3 --max_distractors 3 " # caller must provide translation_scales_dict and swap_objects_dict
import argparse
import ast

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_name", type=str, required=True)
    parser.add_argument("--task_suite_name", type=str, required=True)
    parser.add_argument("--task_name", type=str, required=True)

    # for openpi, these will just get propagated down to the eval scripts
    parser.add_argument("--openpi_config", type=str, required=True)
    parser.add_argument("--is_merged_policy", action="store_true", default=False)
    parser.add_argument("--openpi_kwargs", type=str, required=True)
    parser.add_argument("--check_partial_success", action="store_true", default=False)

    parser.add_argument("--num_id_trials", type=int, required=True)

    parser.add_argument("--num_generalist_trials", type=int, required=True)
    parser.add_argument("--num_generalist_tasks", type=int, required=True)


    parser.add_argument("--num_ood_trials", type=int, required=True)
    parser.add_argument("--num_envs_per_ood_eval", type=int, required=True)
    parser.add_argument("--ood_hard_args", type=list[str], required=False) # a list, each element is 1 type of OOD, and must be a string specifying all params; a wrapper script will generate this...

    parser.add_argument("--num_gpus", type=int, required=True) # for chunking up the jobs
    parser.add_argument("--log_dir", type=str, required=True) # where each gpu writes its logs


    return parser.parse_args()

def generate_generalist_job_strings(args, prefix):
    task_set = set()
    all_strs = []
    exp_name = f"GENERALIST_{args.checkpoint_name}"
    for task_suite_name in GENERALIST_TASK_SUITES:
        task_suite = benchmark.get_benchmark_dict()[task_suite_name]()
        num_tasks_in_suite = task_suite.n_tasks
        print(f"num_tasks_in_suite {task_suite_name}: {num_tasks_in_suite}")
        num_tasks_added = 0

        if args.num_generalist_tasks == -1:
            num_generalist_tasks_this_suite = num_tasks_in_suite
        else:
            num_generalist_tasks_this_suite = args.num_generalist_tasks

        stride_size = num_tasks_in_suite // num_generalist_tasks_this_suite
        for j in range(num_generalist_tasks_this_suite):
            task_id = j * stride_size
            task = task_suite.get_task(task_id)
            task_name = task.name
            to_add = (task_suite_name, task_name)
            if to_add not in task_set:
                num_tasks_added += 1
                task_set.add(to_add)
            else:
                print(f"Encounted duplicate task {task_name} from {task_suite_name}")

    print(f"Number of unique task names = {len(task_set)}")

    for task_suite_name, task_name in task_set:
        task_name = task_name.replace(" ", "_")
        generalist_param_str = prefix + f" --task_suite_name {task_suite_name} --task_name '{task_name}' --num_trials_per_task {args.num_generalist_trials} --exp_name {exp_name} "
        generalist_param_str = f'python {ID_GENERALIST_run_file} {generalist_param_str}'
        all_strs.append(generalist_param_str)
    
    return all_strs

def generate_ood_job_strings(args, prefix):
    all_strs = []
    for i, ood_arg in enumerate(args.ood_hard_args):
        print(f"Generating OOD jobs with args: {ood_arg}")
        exp_name = f"OOD_set_{i}_{args.checkpoint_name}"
        for i in range(args.num_envs_per_ood_eval):
            ood_param_str = prefix + f" --task_suite_name {args.task_suite_name} --task_name '{args.task_name}' --num_trials_per_task {args.num_ood_trials} --exp_name {exp_name} --seed {i * 20 + 1} "
            ood_param_str += ood_arg
            ood_param_str = f'python {OOD_run_file} {ood_param_str}'
            all_strs.append(ood_param_str)
    print(f"Number of OOD jobs generated = {len(all_strs)}")    
    return all_strs

        


# only takes in 1 checkpoint and generates various strings for DIFF evals but fixed checkpoint(kinda scuffed since if all of a GPU's jobs use the same policy, it will still  re-load the policy for each job)
# a "job" is just calling id_gen_eval.py, ood_eval.py with diff args
def generate_all_job_strings_for_one_policy(args):
    ## all jobs will have these in common
    shared_args = {
        "openpi_config": args.openpi_config,
        "is_merged_policy": args.is_merged_policy,
        "openpi_kwargs": args.openpi_kwargs,
        "results_root_dir": os.path.join(args.results_root_dir, args.checkpoint_name),
        "task_name": args.task_name,
        "checkpoint_name": args.checkpoint_name,
        "check_partial_success": args.check_partial_success,
    }
    os.makedirs(shared_args["results_root_dir"], exist_ok=True)
    prefix = " ".join([f"--{k} {v}" for k,v in shared_args.items()])


    all_strs = []
    if args.num_id_trials > 0:
        exp_name = f"ID_{args.checkpoint_name}"
        id_str = prefix + f" --task_suite_name {args.task_suite_name} --task_name '{args.task_name}' --num_trials_per_task {args.num_id_trials} --exp_name {exp_name} "
        id_str = f'python {ID_GENERALIST_run_file} {id_str}'
        all_strs.append(id_str)

    if args.num_generalist_trials > 0:
        all_strs.extend(generate_generalist_job_strings(args, prefix))

    if args.num_ood_trials > 0:
        all_strs.extend(generate_ood_job_strings(args, prefix))
    
    print(f"🥶🥶🥶 Number of total jobs generated = {len(all_strs)} 🥶🥶🥶")
    return all_strs

import random
def attach_env_and_chunk_jobs(raw_jobs, args):
    raw_jobs = [ENV_STR_PREFIX + job for job in raw_jobs]
    random.shuffle(raw_jobs, seed=args.seed) # just re-use eval seed for shuffling :)
    chunks = [raw_jobs[i::args.num_gpus] for i in range(args.num_gpus)]
    return chunks




if __name__ == "__main__":
    args = parse_args()
    raw_jobs = generate_all_job_strings_for_one_policy(args)
    job_chunks = attach_env_and_chunk_jobs(raw_jobs, args)
    print(f"🥶🥶🥶 Number of job chunks = {len(job_chunks)} 🥶🥶🥶")
    for i, job_chunk in enumerate(job_chunks):
        print(f"🥶🥶🥶 Job chunk {i} = {job_chunk} 🥶🥶🥶")
        for job in job_chunk:
            print(f" Job = {job} ")

# ## TODO(YY): just taking NUM_TASKS_PER_SUITE Is returniing similar tasks...
# def generate_all_param_combinations(HOST, PORT, CHECKPOINT_NAME, TASK_NAME, DO_ID, DO_GENERALIST, DO_OOD_EASY, DO_OOD_HARD, OOD_HARD_ARGS):
#     if DO_OOD_HARD:
#         assert OOD_HARD_ARGS is not None, "OOD_HARD_ARGS must be provided if DO_OOD_HARD is True"

#     print(f"OOD_HARD_ARGS: {OOD_HARD_ARGS} , ")

#     TASK_NAME = TASK_NAME.replace(" ", "_")
#     default_args = {
#         "host": HOST,
#         "port": PORT,
#         "results_root_dir": os.path.join(RESULTS_ROOT_DIR, CHECKPOINT_NAME),
#         # "horizontal_flip": DO_HORIZONTAL_FLIP,
#     }
#     os.makedirs(default_args["results_root_dir"], exist_ok=True)
#     params_prefix = " ".join([f"--{k} {v}" for k,v in default_args.items()])


#     all_param_strs = []

#     ## first, generate the single string for ID evals
#     if DO_ID:
#         logging.info(f"Generating ID evals")
#         exp_name = f"ID_{CHECKPOINT_NAME}"
#         id_param_str = params_prefix + f" --task_suite_name {EVAL_TASK_SUITE} --task_name '{TASK_NAME}' --num_trials_per_task {ID_EVAL_NUM_TRIALS_PER_TASK} --exp_name {exp_name} "
#         id_param_str = f'python {ID_GENERALIST_run_file} {id_param_str}'
#         all_param_strs.append(id_param_str)

#     ### now, generate the strings for generalist evals
#     if DO_GENERALIST:
#         logging.info(f"Generating generalist evals")
#         exp_name = f"GENERALIST_{CHECKPOINT_NAME}"

#         ## gather the task names first since there is repetition... we'll count repetition only if same task suite AND same task name already used
#         task_set = set()
#         for task_suite_name in GENERALIST_TASK_SUITES:
#             task_suite = benchmark.get_benchmark_dict()[task_suite_name]()
#             num_tasks_in_suite = task_suite.n_tasks
#             print(f"num_tasks_in_suite {task_suite_name}: {num_tasks_in_suite}")
#             num_tasks_added = 0
            
#             if GENERALIST_NUM_TASKS_PER_SUITE == -1:
#                 GENERALIST_NUM_TASKS_THIS_SUITE = num_tasks_in_suite
#             else:
#                 GENERALIST_NUM_TASKS_THIS_SUITE = GENERALIST_NUM_TASKS_PER_SUITE
            
#             STRIDE_SIZE = num_tasks_in_suite // GENERALIST_NUM_TASKS_THIS_SUITE
#             print(f"STRIDE_SIZE {task_suite_name}: {STRIDE_SIZE}")
#             for j in range(GENERALIST_NUM_TASKS_THIS_SUITE):
#                 task_id = j * STRIDE_SIZE
#                 task = task_suite.get_task(task_id)
#                 # task_name = task.language
#                 task_name = task.name
#                 to_add = (task_suite_name, task_name)
#                 if to_add not in task_set:
#                     num_tasks_added += 1
#                     # print(f"Adding task {task_name} from {task_suite_name}")
#                     task_set.add(to_add)

#         print(f'Number of unique task names = {len(task_set)}')

#         for task_suite_name, task_name in task_set:
#                 task_name = task_name.replace(" ", "_")
#                 generalist_param_str = params_prefix + f" --task_suite_name {task_suite_name} --task_name '{task_name}' --num_trials_per_task {GENERALIST_NUM_TRIALS_PER_TASK} --exp_name {exp_name} "
#                 generalist_param_str = f'python {ID_GENERALIST_run_file} {generalist_param_str}'
#                 all_param_strs.append(generalist_param_str)


#     ## now, generate the string for OOD_easy evals
#     ## need to pass in a diff seed so that new envs are created, easy way is juse use iteration number * 10 for the easy ones; it_num * 20 + 1 for the hard ones
#     if DO_OOD_EASY:
#         logging.info(f"Generating OOD_easy evals with options: {OOD_EASY_OPTIONS}")
#         exp_name = f"OOD_EASY_{CHECKPOINT_NAME}"
#         for i in range(OOD_NUM_ENVS):
#             ood_param_str = params_prefix + f" --task_suite_name {EVAL_TASK_SUITE} --task_name '{TASK_NAME}' --num_trials_per_task {OOD_NUM_TRIALS_PER_TASK} --exp_name {exp_name} --seed {i * 10} "
#             ood_param_str += OOD_EASY_OPTIONS
#             ood_param_str = f'python {OOD_run_file} {ood_param_str}'
#             all_param_strs.append(ood_param_str)

#     ## now, generate the string for OOD_hard evals
#     if DO_OOD_HARD:
#         logging.info(f"Generating OOD_hard evals with options: {OOD_HARD_ARGS}")
#         exp_name = f"OOD_HARD_{CHECKPOINT_NAME}"
#         for i in range(OOD_NUM_ENVS):
#             ood_param_str = params_prefix + f" --task_suite_name {EVAL_TASK_SUITE} --task_name '{TASK_NAME}' --num_trials_per_task {OOD_NUM_TRIALS_PER_TASK} --exp_name {exp_name} --seed {i * 20 + 1} "
#             ood_param_str += OOD_HARD_ARGS
#             ood_param_str = f'python {OOD_run_file} {ood_param_str}'
#             all_param_strs.append(ood_param_str)
    
    
#     assert len(all_param_strs) > 0, "No jobs generated"
#     return all_param_strs


# sbatch_start_str =  '$(MUJOCO_GL=egl WANDB__SERVICE_WAIT=86400 XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1' \
# 				+ ' sbatch --requeue -A co_rail' \
#                 + f' -p savio4_gpu --gres=gpu:A5000:1 -N 1 -n 1 -c 4 -t 03:00:00 --qos=rail_gpu4_{priority} --mem=32G --parsable ./run.sh '
# 				# + f' -p savio4_gpu --gres=gpu:A5000:1 -N 1 -n 1 -c 4 -t 80:00:00 --mem=60G --parsable ./run.sh '
# python_command = 'python launch_python_jobs.py '


# def main(args):
#     jobs = generate_all_param_combinations(args.host, args.port, args.checkpoint_name, args.task_name, args.do_ID, args.do_generalist, args.do_OOD_easy, args.do_OOD_hard)
#     # assert len(jobs) == 1 + 2 * OOD_NUM_ENVS + len(GENERALIST_TASK_SUITES) * GENERALIST_NUM_TASKS_PER_SUITE
#     print(f'Number of total jobs = {len(jobs)}, Number of slurm jobs = {np.ceil(len(jobs) / num_parallel).astype(int)}')
#     total_jobs = np.ceil(len(jobs) / num_parallel).astype(int)
#     job_idx = 0
#     idx = 0
    
#     sbatch_file_name = f"sbatch_all_evals_{args.checkpoint_name}.sh"
#     with open(sbatch_file_name, 'w') as f:
#         f.write('')

#     ## to distribute the jobs evenly, the first job will ONLY have the ID job, while the others are split using num_parallel
#     if args.do_ID:
#         id_command = python_command + f'"{jobs[job_idx]}"'
#         command = f'jobid{idx}=' + sbatch_start_str + f"'{id_command}'" + f') && echo $jobid{idx}'
#         idx += 1
#         with open(sbatch_file_name, 'a') as f:
#             f.write(command + '\n')
#         job_idx += 1

#     ## now, distribute the rest of the jobs evenly
#     while job_idx < len(jobs):
#         new_python_command = python_command
#         for j in range(num_parallel):   
#             if job_idx < len(jobs):
#                 job = jobs[job_idx]
#                 new_python_command += f'"{job}" '
#                 job_idx += 1
#         command = f'jobid{idx}=' + sbatch_start_str + f"'{new_python_command}'" + f') && echo $jobid{idx}'
#         idx += 1
#         with open(sbatch_file_name, 'a') as f:
#             f.write(command + '\n')
    
#     print(f'Total number of slurm jobs = {total_jobs}')
#     os.system(f'chmod 755 {sbatch_file_name}')
#     print(f'sbatch file saved to {sbatch_file_name}')
#     print('priority = ', priority)


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     # evaluator just needs to know who to query, what to name, and what the task is :)
#     parser.add_argument("--host", type=str, required=False, default="169.229.219.217")
#     parser.add_argument("--port", type=int, required=True, default=None)
#     parser.add_argument("--checkpoint_name", type=str, required=True)
#     parser.add_argument("--task_name", type=str, required=True)

#     parser.add_argument("--do_ID", type=bool, required=False, default=False)
#     parser.add_argument("--do_generalist", type=bool, required=False, default=False)
#     parser.add_argument("--do_OOD_easy", type=bool, required=False, default=False)
#     parser.add_argument("--do_OOD_hard", type=bool, required=False, default=False)

    
#     args = parser.parse_args()
#     main(args)