"""Runs the OpenVLA / UniVLA policy in a child process so that the simulator process never holds a CUDA context.
On the H200 nodes, EGL rendering aborts after a few dozen steps when the same process also runs the 7B model
(rendering alone, and policy servers in separate processes as for pi0/pi0.5, are unaffected).
The child runs the official model code unchanged; the parent sends the preprocessed observation and receives the
action exactly as the official script would compute it in-process."""
import multiprocessing as mp
import os
import sys


def _child(conn, kind, cfg_dict, root):
    sys.path.insert(0, root)
    os.chdir(root)
    from types import SimpleNamespace
    import tensorflow as _tf; _tf.config.set_visible_devices([], "GPU")  # TF only resizes images; keep it off the GPUs (6 processes each grabbing GPU memory abort EGL)
    import numpy as np
    import torch
    from experiments.robot.openvla_utils import get_processor
    from experiments.robot.robot_utils import get_model, set_seed_everywhere
    cfg = SimpleNamespace(**cfg_dict)
    set_seed_everywhere(cfg.seed)
    if kind == "univla":
        from experiments.robot.libero.run_libero_eval import ActionDecoder
        from experiments.robot.robot_utils import get_latent_action
        dec = ActionDecoder(cfg.window_size)
        dec.net.load_state_dict(torch.load(cfg.action_decoder_path))
        dec.eval().cuda()
    else:
        from experiments.robot.robot_utils import get_action
    model = get_model(cfg)
    if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
        cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
    assert cfg.unnorm_key in model.norm_stats
    processor = get_processor(cfg)
    if kind == "univla":
        detok = [f"<ACT_{i}>" for i in range(32)]
        stats = model.get_action_stats(cfg.unnorm_key)
        mask = stats.get("mask", np.ones_like(stats["q01"], dtype=bool))
        a_high, a_low = np.array(stats["q99"]), np.array(stats["q01"])
    conn.send(("ready", cfg.unnorm_key))
    prev_hist = [""]
    while True:
        msg = conn.recv()
        if msg[0] == "stop":
            break
        if msg[0] == "reset":
            if kind == "univla":
                dec.reset()
            prev_hist = [""]
            conn.send(("ok",))
            continue
        _, obs, desc = msg
        try:
            if kind == "univla":
                latent_action, visual_embed, generated_ids = get_latent_action(cfg, model, obs, desc, processor=processor,
                                                                                hist_action=prev_hist[-1])
                prev_hist.append("".join(detok[i.item() - 32001] for i in generated_ids[0]))
                action = dec(latent_action, visual_embed, mask, a_low, a_high)
            else:
                action = get_action(cfg, model, obs, desc, processor=processor)
            conn.send(("act", np.asarray(action)))
        except Exception as e:  # e.g. UniVLA emits a non-action token; the official script ends that episode as a failure
            conn.send(("err", repr(e)))


class PolicyProc:
    def __init__(self, kind, cfg_dict, root):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.p = ctx.Process(target=_child, args=(child, kind, cfg_dict, root), daemon=True)
        self.p.start()
        tag, self.unnorm_key = self.conn.recv()
        assert tag == "ready"

    def reset(self):
        self.conn.send(("reset",))
        self.conn.recv()

    def act(self, obs, desc):
        self.conn.send(("act", obs, desc))
        tag, out = self.conn.recv()
        if tag == "err":
            raise RuntimeError(out)
        return out

    def close(self):
        self.conn.send(("stop",))
        self.p.join(timeout=30)
