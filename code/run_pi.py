"""LIBERO-Lens client for openpi policies (pi0.5). Based on openpi/examples/libero/main.py (official
protocol: 50 trials/task with the official init states, seed 7, replan 5, 224 resize-with-pad).
The only change is the contamination (and optional restoration) applied to the two camera images
after the 180-degree flip and before resizing. Results: one JSON line per episode."""
import collections, dataclasses, json, logging, math, os, pathlib, sys, time, zlib

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wcp
import tyro

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lens  # noqa: E402
import iqa  # noqa: E402

DUMMY = [0.0] * 6 + [-1.0]
RES = 256
MAX_STEPS = dict(libero_spatial=220, libero_object=280, libero_goal=300, libero_10=520)


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    task_suite_name: str = "libero_spatial"
    conds: str = "clean"  # comma separated condition names (see lens.parse_cond)
    tasks: str = ""  # comma separated task ids; empty = all
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    out: str = "runs/pi05"
    seed: int = 7
    restore: str = ""  # restoration model name, applied to contaminated frames
    restore_url: str = ""  # http endpoint of restoration server
    save_frames: int = 0  # save a few frames for figures


def episode_seed(suite, task_id, ep):
    return zlib.crc32(f"{suite}/{task_id}/{ep}".encode()) & 0x7FFFFFFF


def quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def main(args: Args):
    np.random.seed(args.seed)
    suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    max_steps = MAX_STEPS[args.task_suite_name]
    client = _wcp.WebsocketClientPolicy(args.host, args.port)
    restorer = iqa.Restorer(args.restore_url) if args.restore_url else None
    tasks = [int(t) for t in args.tasks.split(",")] if args.tasks else list(range(suite.n_tasks))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cname in args.conds.split(","):
        cond = lens.parse_cond(cname)
        tag = cname + (f"__{args.restore}" if args.restore else "")
        fn = out_dir / f"{args.task_suite_name}__{tag}.jsonl"
        done = set()
        if fn.exists():
            for l in open(fn):
                r = json.loads(l)
                done.add((r["task"], r["ep"]))
        for task_id in tasks:
            if all((task_id, e) in done for e in range(args.num_trials_per_task)):
                continue
            task = suite.get_task(task_id)
            init_states = suite.get_task_init_states(task_id)
            bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RES, camera_widths=RES)
            env.seed(args.seed)
            desc = task.language
            for ep in range(args.num_trials_per_task):
                if (task_id, ep) in done:
                    continue
                t0 = time.time()
                env.reset()
                plan = collections.deque()
                obs = env.set_init_state(init_states[ep])
                ext_c, wri_c = lens.make_pair(cond, episode_seed(args.task_suite_name, task_id, ep), RES, RES,
                                              horizon=max_steps // 1)
                t, success, q = 0, False, iqa.Meter()
                while t < max_steps + args.num_steps_wait:
                    try:
                        if t < args.num_steps_wait:
                            obs, _, done_, _ = env.step(DUMMY)
                            t += 1
                            continue
                        img0 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        wri0 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        img, wri = ext_c(img0), wri_c(wri0)  # contamination advances every control step
                        if not plan:
                            if restorer is not None:
                                img_r, wri_r = restorer(img, wri, True, True)  # always-on front end
                            else:
                                img_r, wri_r = img, wri
                            q.add(img0, img, img_r, wri0, wri, wri_r)
                            if args.save_frames and ep == 0 and t in (args.num_steps_wait, args.num_steps_wait + 60):
                                np.savez_compressed(out_dir / f"frames_{args.task_suite_name}_{task_id}_{tag}_{t}.npz",
                                                    img0=img0, img=img, img_r=img_r, wri0=wri0, wri=wri, wri_r=wri_r)
                            el = {
                                "observation/image": image_tools.convert_to_uint8(
                                    image_tools.resize_with_pad(img_r, args.resize_size, args.resize_size)),
                                "observation/wrist_image": image_tools.convert_to_uint8(
                                    image_tools.resize_with_pad(wri_r, args.resize_size, args.resize_size)),
                                "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                                                     obs["robot0_gripper_qpos"])),
                                "prompt": str(desc),
                            }
                            chunk = client.infer(el)["actions"]
                            plan.extend(chunk[: args.replan_steps])
                        action = plan.popleft()
                        obs, _, done_, _ = env.step(action.tolist())
                        if done_:
                            success = True
                            break
                        t += 1
                    except Exception as e:  # official script also breaks on exceptions
                        logging.error(f"exception: {e}")
                        break
                rec = dict(suite=args.task_suite_name, task=task_id, ep=ep, cond=cname, restore=args.restore,
                           success=bool(success), steps=t, sec=round(time.time() - t0, 1), **q.summary())
                with open(fn, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                logging.info(f"{tag} task {task_id} ep {ep} success {success} {rec['sec']}s")
            env.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(tyro.cli(Args))
