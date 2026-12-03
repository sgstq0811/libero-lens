"""LIBERO-Lens client for OpenVLA-OFT. Reuses the official experiments/robot/libero/run_libero_eval.py
(model loading, run_episode, action processing, seeds, init states) and only wraps the two image
getters so that every rendered frame passes through the episode's lens contamination (and the
optional restoration server) before the official resize. One JSON line per episode."""
import json, os, pathlib, sys, time, zlib
from dataclasses import dataclass

import draccus
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OFT = os.environ.get("OFT_ROOT", os.path.join(HERE, "..", "ext", "openvla-oft"))
sys.path.insert(0, OFT)
import lens, iqa  # noqa: E402
import experiments.robot.libero.run_libero_eval as R  # noqa: E402
from libero.libero import benchmark  # noqa: E402

CTX = {}
_orig_img, _orig_wri = R.get_libero_image, R.get_libero_wrist_image


def _img(obs):
    img0 = _orig_img(obs)
    wri0 = _orig_wri(obs)
    img, wri = CTX["ext"](img0), CTX["wri"](wri0)
    k = CTX["k"]
    CTX["k"] += 1
    if k % CTX["chunk"] == 0:  # a policy query happens on this frame
        if CTX["restorer"] is not None:
            img_r, wri_r = CTX["restorer"](img, wri, True, True)  # always-on front end
        else:
            img_r, wri_r = img, wri
        CTX["meter"].add(img0, img, img_r, wri0, wri, wri_r)
        CTX["cache"] = (img_r, wri_r)
    else:
        CTX["cache"] = (img, wri) if CTX["restorer"] is None else CTX["cache"]
    return CTX["cache"][0]


def _wri(obs):
    return CTX["cache"][1]


R.get_libero_image, R.get_libero_wrist_image = _img, _wri


@dataclass
class LensConfig(R.GenerateConfig):
    conds: str = "clean"
    tasks: str = ""
    out: str = "runs/oft"
    restore: str = ""
    restore_url: str = ""


def episode_seed(suite, task_id, ep):
    return zlib.crc32(f"{suite}/{task_id}/{ep}".encode()) & 0x7FFFFFFF


@draccus.wrap()
def main(cfg: LensConfig):
    R.validate_config(cfg)
    R.set_seed_everywhere(cfg.seed)
    model, action_head, proprio_projector, noisy_action_projector, processor = R.initialize_model(cfg)
    resize_size = R.get_image_resize_size(cfg)
    suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    tasks = [int(t) for t in cfg.tasks.split(",")] if cfg.tasks else list(range(suite.n_tasks))
    CTX["restorer"] = iqa.Restorer(cfg.restore_url) if cfg.restore_url else None
    CTX["chunk"] = cfg.num_open_loop_steps
    out_dir = pathlib.Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_steps = R.TASK_MAX_STEPS[cfg.task_suite_name]
    for cname in cfg.conds.split(","):
        cond = lens.parse_cond(cname)
        tag = cname + (f"__{cfg.restore}" if cfg.restore else "")
        fn = out_dir / f"{cfg.task_suite_name}__{tag}.jsonl"
        done = set()
        if fn.exists():
            for l in open(fn):
                r = json.loads(l)
                done.add((r["task"], r["ep"]))
        for task_id in tasks:
            if all((task_id, e) in done for e in range(cfg.num_trials_per_task)):
                continue
            task = suite.get_task(task_id)
            initial_states, _ = R.load_initial_states(cfg, suite, task_id, None)
            env, desc = R.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
            for ep in range(cfg.num_trials_per_task):
                if (task_id, ep) in done:
                    continue
                t0 = time.time()
                CTX["ext"], CTX["wri"] = lens.make_pair(cond, episode_seed(cfg.task_suite_name, task_id, ep),
                                                        cfg.env_img_res, cfg.env_img_res, horizon=max_steps)
                CTX["k"], CTX["meter"] = 0, iqa.Meter()
                success, _ = R.run_episode(cfg, env, desc, model, resize_size, processor, action_head,
                                           proprio_projector, noisy_action_projector, initial_states[ep], None)
                rec = dict(suite=cfg.task_suite_name, task=task_id, ep=ep, cond=cname, restore=cfg.restore,
                           success=bool(success), steps=CTX["k"], sec=round(time.time() - t0, 1), **CTX["meter"].summary())
                with open(fn, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{tag} task {task_id} ep {ep} success {success} {rec['sec']}s", flush=True)
            env.close()


if __name__ == "__main__":
    main()
