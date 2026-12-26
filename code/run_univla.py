"""LIBERO-Lens client for UniVLA (per-suite LIBERO checkpoints in qwbu/univla-7b-224-sft-libero).
Follows the official UniVLA experiments/robot/libero/run_libero_eval.py step by step (model and action-decoder
loading, unnorm key, latent-action history prompt, temporal ensembling over a 12-step window, gripper
normalisation/inversion, per-suite step budgets, seed 7, default init states) and uses its helpers.
The only change: the third-person frame passes through the episode's lens contamination after the 180-degree
flip and before the official lanczos resize. UniVLA sees no wrist camera. One JSON line per episode.
Run from inside the UniVLA repo root (UNIVLA_ROOT) so that `experiments.robot` imports resolve."""
import dataclasses, json, os, pathlib, sys, time, zlib
from dataclasses import dataclass

import tensorflow as _tf; _tf.config.set_visible_devices([], "GPU")  # TF only resizes images; keep it off the GPUs (6 processes each grabbing GPU memory abort EGL)
import draccus
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
UV = os.environ.get("UNIVLA_ROOT", os.path.join(HERE, "..", "ext", "univla"))
sys.path.insert(0, UV)
import lens, iqa  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env, quat2axisangle, resize_image  # noqa: E402
from experiments.robot.robot_utils import (get_image_resize_size, invert_gripper_action,  # noqa: E402
                                           normalize_gripper_action, set_seed_everywhere)
from vla_proc import PolicyProc  # noqa: E402  (model + action decoder run in a child process, see vla_proc.py)

MAX_STEPS = dict(libero_spatial=240, libero_object=300, libero_goal=320, libero_10=550)  # official UniVLA budgets
SUB = dict(libero_spatial="univla-libero-spatial", libero_object="univla-libero-object", libero_goal="univla-libero-goal",
           libero_10="univla-libero-10")


@dataclass
class Cfg:
    model_family: str = "openvla"
    ckpt_root: str = ""  # local snapshot of qwbu/univla-7b-224-sft-libero
    pretrained_checkpoint: str = ""
    action_decoder_path: str = ""
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    center_crop: bool = True
    task_suite_name: str = "libero_spatial"
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    window_size: int = 12
    seed: int = 7
    conds: str = "clean"
    tasks: str = ""
    out: str = "runs/univla"


def episode_seed(suite, task_id, ep):
    return zlib.crc32(f"{suite}/{task_id}/{ep}".encode()) & 0x7FFFFFFF


@draccus.wrap()
def main(cfg: Cfg):
    if not cfg.pretrained_checkpoint:
        cfg.pretrained_checkpoint = os.path.join(cfg.ckpt_root, SUB[cfg.task_suite_name])
    if not cfg.action_decoder_path:
        cfg.action_decoder_path = os.path.join(cfg.pretrained_checkpoint, "action_decoder.pt")
    set_seed_everywhere(cfg.seed)
    cfg.unnorm_key = cfg.task_suite_name
    pol = PolicyProc("univla", dataclasses.asdict(cfg) | {"unnorm_key": cfg.unnorm_key}, UV)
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
                pol.reset()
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
