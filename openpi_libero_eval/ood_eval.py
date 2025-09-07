import argparse
import ast
import collections
import logging
import math
import pathlib
import tqdm
import wandb
import imageio
import numpy as np

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from openpi_client import image_tools
from openpi.training import config as openpi_config
from openpi.policies import policy_config


from ood_eval_helper import get_expanded_libero_env
from eval_utils import track_partial_success

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


import os
xla_flags = os.environ.get('XLA_FLAGS', '')
xla_flags += ' --xla_gpu_triton_gemm_any=True'
os.environ['XLA_FLAGS'] = xla_flags

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LIBERO tasks with a given policy.")
    parser.add_argument("--task_suite_name", type=str, required=True,
                        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
                        help="Task suite to evaluate")
    parser.add_argument("--task_name", type=str, required=True, help="Name of the task to evaluate (in task suite)")

    parser.add_argument("--exp_name", type=str, required=True, help="Experiment name")
    parser.add_argument("--hardness_level", type=str, required=True, choices=["id", "generalist", "ood_1", "ood_2", "ood_3", "ood_4", "ood_5"], help="Hardness level for the task ,to make wandb logging nicer")

    # parser.add_argument("--host", type=str, default="0.0.0.0", help="Host for model server")
    # parser.add_argument("--port", required=True, type=int, help="Port for model server")
    parser.add_argument("--openpi_config", type=str, required=True, help="OpenPI config to use for evaluation")
    parser.add_argument("--is_merged_policy", action="store_true", default=False, help="Whether the policy is merged")
    parser.add_argument("--openpi_kwargs", type=ast.literal_eval, required=True, help="a dictionary specifying the kwargs to pass to openpi for creating the policy")
    
    parser.add_argument("--resize_size", type=int, default=224, help="Resize size for images")
    parser.add_argument("--replan_steps", type=int, default=5, help="Number of steps between replanning")
    parser.add_argument("--num_steps_wait", type=int, default=10, help="Steps to wait for objects to stabilize")
    parser.add_argument("--check_partial_success", action="store_true", default=False, help="Check partial success")
    
    parser.add_argument("--num_trials_per_task", type=int, required=True, help="Number of rollouts per task")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for reproducibility")
    parser.add_argument("--results_root_dir", type=str, required=True, help="Root directory for results")
    
    ## OOD params: every OOD env must at least specify expansion and min/max distractors
    parser.add_argument("--remove_train_distractors", action="store_true", help="Whether to remove distractors from the training data")
    parser.add_argument("--permute_objs_of_interest", action="store_true", help="Whether to permute the objects of interest in the environment")
    parser.add_argument("--expansion_half_len_factor", type=float, required=True, help="Expansion half length factor")
    parser.add_argument("--min_distractors", type=int, required=True, help="Minimum number of distractors")
    parser.add_argument("--max_distractors", type=int, required=True, help="Maximum number of distractors")
    parser.add_argument("--do_translation", action="store_true", help="Whether to translate the objects of interest in the environment")
    parser.add_argument("--translation_scales_dict", type=ast.literal_eval, required=True, help="Translation scales dictionary") # to pass in a dict of obj: (translation_x, translation_y)
    parser.add_argument("--swap_objects_dict", type=ast.literal_eval, required=True, help="Swap objects dictionary") # to pass in a dict of obj: (swap_obj)
    parser.add_argument("--wandb_project", type=str, required=False, default="generalist_finetuning_libero_evals", help="wandb project name")
    # parser.add_argument("--horizontal_flip", type=lambda x: x.lower() == 'true', 
                #    help="Flip images horizontally (True/False)")
    return parser.parse_args()


def eval_libero_OOD(args):
    assert args.exp_name is not None, "exp_name is required"
    assert args.task_name is not None, "task_name is required"
    # task_name = args.task_name.replace("_", " ") # had to use _ for scripting purposes, undo that here!!

    np.random.seed(args.seed)
    results_dir = f"{args.results_root_dir}/{args.exp_name}/{args.task_suite_name}/{args.task_name}__seed_{args.seed}"
    video_out_path = f"{results_dir}/videos"

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    pathlib.Path(video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220
    elif args.task_suite_name == "libero_object":
        max_steps = 280
    elif args.task_suite_name == "libero_goal":
        max_steps = 300
    elif args.task_suite_name == "libero_10":
        max_steps = 520
    elif args.task_suite_name == "libero_90":
        max_steps = 400
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")
    
    # client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port) ## TODO(YY): CHANGE THIS LINE !!!
    config = openpi_config.get_config(args.openpi_config)
    if args.is_merged_policy:
        client = policy_config.create_merged_policy(config, checkpoint_dirs=args.openpi_kwargs["checkpoint_dirs"], merging_fn=args.openpi_kwargs["merging_fn"], merging_fn_kwargs=args.openpi_kwargs["merging_fn_kwargs"])
    else:
        client = policy_config.create_trained_policy(config, checkpoint_dir=args.openpi_kwargs["checkpoint_dir"])

        
    eval_type = "_".join(args.exp_name.split("_")[:2])
    checkpoint_name = "_".join(args.exp_name.split("_")[2:])

    print(f"eval_type: {eval_type}, checkpoint_name: {checkpoint_name}")

    ood_summary_str = f"OOD Summary: Expansion half len factor: {args.expansion_half_len_factor}, Min distractors: {args.min_distractors}, Max distractors: {args.max_distractors}, Do translation: {args.do_translation}, Translation scales dict: {args.translation_scales_dict}, Swap objects dict: {args.swap_objects_dict}, Remove train distractors: {args.remove_train_distractors}, Permute objs of interest: {args.permute_objs_of_interest}"

    wandb.init(
        resume="allow",
        settings=wandb.Settings(
        # --- core stability ---
        heartbeat_seconds=3600,     # keep connection alive even if a step takes ~1h
        start_method="thread",      # safer than "spawn" (avoids multiprocessing issues)
        _disable_stats=True,        # disable system stats collection
        _disable_meta=True,         # disable metadata collection

        # --- file stream (metrics/config/logs) ---
        x_file_stream_retry_max=10,             # allow more retries if network drops
        x_file_stream_retry_wait_min_seconds=1, # min backoff
        x_file_stream_retry_wait_max_seconds=30,# max backoff
        x_file_stream_timeout_seconds=120,      # tolerate slower responses

        # --- file transfer (artifacts, checkpoints, media) ---
        x_file_transfer_retry_max=10,
        x_file_transfer_retry_wait_min_seconds=5,
        x_file_transfer_retry_wait_max_seconds=60,
        x_file_transfer_timeout_seconds=300,    # allow large files up to 5 min per request
    ),
        project=args.wandb_project,
        group=checkpoint_name,
        name=f"{args.task_suite_name}_{args.task_name}__seed_{args.seed}",
        config={
            "eval_type": eval_type,
            "task_suite": args.task_suite_name,
            "task_name": args.task_name,
            "exp_name": args.exp_name,
            "hardness_level": args.hardness_level,
            "resize_size": args.resize_size,
            "replan_steps": args.replan_steps,  
            "num_steps_wait": args.num_steps_wait,
            "num_trials_per_task": args.num_trials_per_task,
            "seed": args.seed,

            "remove_train_distractors": args.remove_train_distractors,
            "permute_objs_of_interest": args.permute_objs_of_interest,
            "expansion_half_len_factor": args.expansion_half_len_factor,
            "min_distractors": args.min_distractors,
            "max_distractors": args.max_distractors,
            "do_translation": args.do_translation,
            "translation_scales_dict": args.translation_scales_dict,
            "swap_objects_dict": args.swap_objects_dict,
        },
    )

    env, task_description = None, None
    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        task = task_suite.get_task(task_id)
        if task.name != args.task_name:
            continue
        env, task_description = get_expanded_libero_env(
            task, 
            args.expansion_half_len_factor, 
            ood_only=True, 
            min_distractors=args.min_distractors, 
            max_distractors=args.max_distractors, 
            resolution=LIBERO_ENV_RESOLUTION, 
            seed=args.seed, 
            distractor_seed=args.seed,
            translation_seed=args.seed, 
            do_translation=args.do_translation,
            permute_objs_of_interest=args.permute_objs_of_interest, 
            remove_train_distractors=args.remove_train_distractors,
            translation_scales_dict=args.translation_scales_dict,
            swap_objects_dict=args.swap_objects_dict
        )
        print(f"Got expandedenv for task {args.task_name}")
        break

    if env is None:
        wandb.finish()
        raise ValueError(f"Task {args.task_name} not found in task suite {args.task_suite_name}")
    
    total_episodes, total_successes = 0, 0
    total_partial_successes = 0
    for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
        print(f"\nTask: {task_description}")
        env.reset()
        action_plan = collections.deque()
        
        t = 0
        replay_images = []
        wrist_replay_images = []
        print(f"Starting episode {episode_idx+1}...")
        while t < max_steps + args.num_steps_wait:
            try:
                if t < args.num_steps_wait:
                    obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

                # if args.task_suite_name in ["libero_90", "libero_10"]: # flip eval-time images for libero_90 so they line up with the train-time demo images for libero_90
                #     img = img[:, ::-1]
                #     wrist_img = wrist_img[:, ::-1]
                
                img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                )
                wrist_img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                )
                replay_images.append(img)
                wrist_replay_images.append(wrist_img)
                if not action_plan:
                    element = {
                        "observation/image": img,
                        "observation/wrist_image": wrist_img,
                        "observation/state": np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        ),
                        "prompt": str(task_description),
                    }
                    action_chunk = client.infer(element)["actions"]
                    assert (
                        len(action_chunk) >= args.replan_steps
                    ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                    action_plan.extend(action_chunk[:args.replan_steps])
                action = action_plan.popleft()
                obs, reward, done, info = env.step(action.tolist())
                if done:
                    total_successes += 1
                    break
                t += 1
            except Exception as e:
                wandb.finish()
                print(f"Caught exception: {e}")
                break
        
        total_episodes += 1
        suffix = "success" if done else "failure"
        # task_segment = task_description.replace(" ", "_")
        video_file = pathlib.Path(video_out_path) / f"rollout_{args.task_name}__episode_{episode_idx}_{suffix}_base.mp4"
        wrist_video_file = pathlib.Path(video_out_path) / f"rollout_{args.task_name}__episode_{episode_idx}_{suffix}_wrist.mp4"
        imageio.mimwrite(
            video_file,
            [np.asarray(x) for x in replay_images],
            fps=25,
        )
        imageio.mimwrite(
            wrist_video_file,
            [np.asarray(x) for x in wrist_replay_images],
            fps=25,
        )
        # when the episode is finished, let's see how close we quantiatively got to the success criteria!!

        to_log_to_wandb = {
            "episode_idx": episode_idx,
            "success": int(done),
            "cumulative_success_rate": total_successes / total_episodes,
            "base_video": wandb.Video(str(video_file), fps=25, format="mp4"),
            "wrist_video": wandb.Video(str(wrist_video_file), fps=25, format="mp4"),
        }

        if args.check_partial_success:
            to_log_to_wandb, new_total_partial_successes = track_partial_success(args, env, to_log_to_wandb, total_episodes, total_partial_successes)
            total_partial_successes = new_total_partial_successes

        wandb.log(
            to_log_to_wandb
        )
        print(f"Success: {done}, episode_length: {t}")
        print(f"# episodes completed so far: {total_episodes}")
        print(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
    
    # stuff for end of task
    print(f"Closing env and wrapping up wandb")
    env.close()
    wandb.finish()


    print(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
    ## don't change this order of writes, since the post-processing script depends on it!!
    with open(f"{results_dir}/results.txt", "a") as f:
        f.write(f"Exp: {args.exp_name}\n")
        f.write(f"Task suite: {args.task_suite_name}\n")
        f.write(f"Task name: {args.task_name}\n")
        f.write(f"Total episodes: {total_episodes}\n")
        f.write(f"Total successes: {total_successes}\n")
        f.write(f"Total success rate: {float(total_successes) / float(total_episodes)}\n")
        f.write(f"Seed: {args.seed}\n")
    
    return float(total_successes) / float(total_episodes)





def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    args = parse_args()
    eval_libero_OOD(args)