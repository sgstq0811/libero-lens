"""LIBERO-Lens client for the original OpenVLA (per-suite LIBERO checkpoints openvla/openvla-7b-finetuned-libero-*).
Follows the official openvla/experiments/robot/libero/run_libero_eval.py step by step (model loading, unnorm key,
num_steps_wait, max steps, gripper normalisation/inversion, seed 7, default init states) and uses its helpers.
The only change: the third-person frame passes through the episode's lens contamination after the 180-degree
flip and before the official lanczos resize. OpenVLA sees no wrist camera. One JSON line per episode.
Run from inside the openvla repo root (OPENVLA_ROOT) so that `experiments.robot` imports resolve."""
import dataclasses, json, os, pathlib, sys, time, zlib
from dataclasses import dataclass

import tensorflow as _tf; _tf.config.set_visible_devices([], "GPU")  # TF only resizes images; keep it off the GPUs (6 processes each grabbing GPU memory abort EGL)
import draccus
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OV = os.environ.get("OPENVLA_ROOT", os.path.join(HERE, "..", "ext", "openvla"))
sys.path.insert(0, OV)
import lens, iqa  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env, quat2axisangle, resize_image  # noqa: E402
from experiments.robot.robot_utils import (get_image_resize_size, invert_gripper_action,  # noqa: E402
                                           normalize_gripper_action, set_seed_everywhere)
from vla_proc import PolicyProc  # noqa: E402  (model runs in a child process, see vla_proc.py)

MAX_STEPS = dict(libero_spatial=220, libero_object=280, libero_goal=300, libero_10=520)
CKPT = {s: f"openvla/openvla-7b-finetuned-{s.replace('_', '-')}" for s in MAX_STEPS}


@dataclass
class Cfg:
    model_family: str = "openvla"
    pretrained_checkpoint: str = ""  # default: official per-suite checkpoint
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    center_crop: bool = True  # official checkpoints were trained with image augmentation
    task_suite_name: str = "libero_spatial"
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    seed: int = 7
    conds: str = "clean"
    tasks: str = ""
    out: str = "runs/openvla"


def episode_seed(suite, task_id, ep):
    return zlib.crc32(f"{suite}/{task_id}/{ep}".encode()) & 0x7FFFFFFF


@draccus.wrap()
def main(cfg: Cfg):
    if not cfg.pretrained_checkpoint:
        cfg.pretrained_checkpoint = CKPT[cfg.task_suite_name]
    set_seed_everywhere(cfg.seed)
    cfg.unnorm_key = cfg.task_suite_name
    pol = PolicyProc("openvla", dataclasses.asdict(cfg) | {"unnorm_key": cfg.unnorm_key}, OV)
    cfg.unnorm_key = pol.unnorm_key
    resize_size = get_image_resize_size(cfg)
    suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    tasks = [int(t) for t in cfg.tasks.split(",")] if cfg.tasks else list(range(suite.n_tasks))
    max_steps = MAX_STEPS[cfg.task_suite_name]
    out_dir = pathlib.Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cname in cfg.conds.split(","):
        cond = lens.parse_cond(cname)
        fn = out_dir / f"{cfg.task_suite_name}__{cname}.jsonl"
        done = set()
        if fn.exists():
            for l in open(fn):
                r = json.loads(l)
                done.add((r["task"], r["ep"]))
        for task_id in tasks:
            if all((task_id, e) in done for e in range(cfg.num_trials_per_task)):
                continue
            task = suite.get_task(task_id)
            initial_states = suite.get_task_init_states(task_id)
            env, desc = get_libero_env(task, cfg.model_family, resolution=256)
            for ep in range(cfg.num_trials_per_task):
                if (task_id, ep) in done:
                    continue
                t0 = time.time()
                ext, wri = lens.make_pair(cond, episode_seed(cfg.task_suite_name, task_id, ep), 256, 256, horizon=max_steps)
                meter = iqa.Meter()
                env.reset()
                obs = env.set_init_state(initial_states[ep])
                t, k, success = 0, 0, False
                while t < max_steps + cfg.num_steps_wait:
                    try:
                        if t < cfg.num_steps_wait:
                            obs, reward, done_, info = env.step(get_libero_dummy_action(cfg.model_family))
                            t += 1
                            continue
                        img0 = obs["agentview_image"][::-1, ::-1]
                        wri0 = obs["robot0_eye_in_hand_image"][::-1, ::-1]
                        img, wimg = ext(img0), wri(wri0)
                        k += 1
                        if k % 5 == 1:  # image-quality log on every 5th query frame
                            meter.add(img0, img, img, wri0, wimg, wimg)
                        observation = {"full_image": resize_image(img, (resize_size, resize_size)),
                                       "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                                                obs["robot0_gripper_qpos"]))}
                        action = pol.act(observation, desc)
                        action = normalize_gripper_action(action, binarize=True)
                        action = invert_gripper_action(action)
                        obs, reward, done_, info = env.step(action.tolist())
                        if done_:
                            success = True
                            break
                        t += 1
                    except Exception as e:  # official script also ends the episode on an exception
                        print(f"Caught exception: {e}", flush=True)
                        break
                rec = dict(suite=cfg.task_suite_name, task=task_id, ep=ep, cond=cname, restore="", success=success,
                           steps=k, sec=round(time.time() - t0, 1), **meter.summary())
                with open(fn, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{cname} task {task_id} ep {ep} success {success} {rec['sec']}s", flush=True)
            env.close()
    pol.close()


if __name__ == "__main__":
    main()
