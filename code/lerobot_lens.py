"""Run the official `lerobot-eval` LIBERO evaluation with LIBERO-Lens contamination.
Patches lerobot.sim.integrations.libero.LiberoEnv so that both raw camera frames pass through the
episode's contamination layer (applied in the policy orientation: flip 180, contaminate, flip back,
because LeRobot flips later in canonical_observation). Contamination seed = crc32(suite/task/init_state_id),
identical to run_pi.py / run_oft.py. One JSON line per finished episode into $LENS_OUT/<suite>__<cond>.jsonl.
Env: LENS_COND, LENS_OUT, LENS_RESTORE_URL (optional), LENS_RESTORE (name). Usage: python lerobot_lens.py <lerobot-eval args>"""
import json, os, sys, time, zlib

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lens, iqa  # noqa: E402
import lerobot.sim.integrations.libero as LB  # noqa: E402

COND = os.environ.get("LENS_COND", "clean")
OUT = os.environ["LENS_OUT"]
RN = os.environ.get("LENS_RESTORE", "")
RURL = os.environ.get("LENS_RESTORE_URL", "")
RESTORER = iqa.Restorer(RURL) if RURL else None
CAMS = ("agentview_image", "robot0_eye_in_hand_image")
os.makedirs(OUT, exist_ok=True)

_init, _reset, _step, _fmt, _close = LB.LiberoEnv.__init__, LB.LiberoEnv.reset, LB.LiberoEnv.step, LB.LiberoEnv._format_raw_obs, LB.LiberoEnv.close


def __init__(self, *a, **k):
    _init(self, *a, **k)
    self._suite_name = k.get("task_suite_name", a[2] if len(a) > 2 else "unknown")
    self._lens_ep = None


def _finalize(self):
    e = self._lens_ep
    if e is None or e["steps"] == 0:
        return
    if not (e["success"] or e["steps"] >= self._max_episode_steps):
        return  # abandoned episode (autoreset tail) - not part of the evaluation
    tag = COND + (f"__{RN}" if RN else "")
    rec = dict(suite=self._suite_name, task=self.task_id, ep=e["ep"], cond=COND, restore=RN, success=bool(e["success"]),
               steps=e["steps"], sec=round(time.time() - e["t0"], 1), **e["meter"].summary())
    with open(os.path.join(OUT, f"{self._suite_name}__{tag}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    self._lens_ep = None


def reset(self, seed=None, **kw):
    _finalize(self)
    self._ensure_env()
    n = len(self._init_states) if self._init_states is not None else 1
    ep = self.init_state_id % n
    cond = lens.parse_cond(COND)
    # the lens layer is defined on the 256x256 LIBERO frame used by the other harnesses; LeRobot renders at a
    # larger native size, so the layer is drawn at 256 and its effect is upsampled onto the native frame.
    ext, wri = lens.make_pair(cond, zlib.crc32(f"{self._suite_name}/{self.task_id}/{ep}".encode()) & 0x7FFFFFFF,
                              256, 256, horizon=self._max_episode_steps)
    self._lens_ep = dict(ep=ep, ext=ext, wri=wri, steps=0, success=False, t0=time.time(), meter=iqa.Meter())
    return _reset(self, seed=seed, **kw)


def _apply256(c, img):
    H, W = img.shape[:2]
    if (H, W) == (256, 256):
        return c(img)
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    if c.ctype == "clean":
        c(small)
        return img
    if c.ctype == "blackout":
        c(small)
        return np.zeros_like(img)
    delta = c(small).astype(np.float32) - small.astype(np.float32)
    return np.clip(img.astype(np.float32) + cv2.resize(delta, (W, H), interpolation=cv2.INTER_LINEAR), 0, 255).astype(np.uint8)


def _format_raw_obs(self, raw_obs):
    e = self._lens_ep
    if e is not None and all(c in raw_obs for c in CAMS):
        raw_obs = dict(raw_obs)
        x0 = np.ascontiguousarray(raw_obs[CAMS[0]][::-1, ::-1])
        w0 = np.ascontiguousarray(raw_obs[CAMS[1]][::-1, ::-1])
        x, w = _apply256(e["ext"], x0), _apply256(e["wri"], w0)
        xr, wr = RESTORER(x, w, True, True) if RESTORER is not None else (x, w)
        e["meter"].add(x0, x, xr, w0, w, wr)
        raw_obs[CAMS[0]] = np.ascontiguousarray(xr[::-1, ::-1])
        raw_obs[CAMS[1]] = np.ascontiguousarray(wr[::-1, ::-1])
    return _fmt(self, raw_obs)


def step(self, action):
    out = _step(self, action)
    if self._lens_ep is not None:
        self._lens_ep["steps"] += 1
        if out[4].get("is_success"):
            self._lens_ep["success"] = True
    return out


def close(self):
    _finalize(self)
    return _close(self)


LB.LiberoEnv.__init__, LB.LiberoEnv.reset, LB.LiberoEnv.step = __init__, reset, step
LB.LiberoEnv._format_raw_obs, LB.LiberoEnv.close = _format_raw_obs, close

if __name__ == "__main__":
    from lerobot.scripts.lerobot_eval import main
    sys.argv = ["lerobot-eval"] + sys.argv[1:]
    main()
