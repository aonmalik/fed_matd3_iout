"""Window-diagnostic counters (observational only): no influence on dynamics/learning/aggregation, correct per-AUV/per-window attribution,
consistent collection/overflow accounting, clean episode boundaries, correct noise/episode/step metadata per update."""
import copy
import hashlib

import numpy as np
import pytest
import torch

from fed_matd3_iout.baselines.registry import build_cfg
from fed_matd3_iout.baselines.reference_controller import goal_seeking_policies
from fed_matd3_iout.environment import window_diagnostics as wd
from fed_matd3_iout.environment.multi_auv_iout_env import MultiAUVIoUTEnv
from fed_matd3_iout.environment.window_diagnostics import KEYS, WindowDiagnostics
from fed_matd3_iout.training.trainer import Trainer

CPU = torch.device("cpu")


def tiny(cfg):
    cfg.experiment.train_episodes = 3
    cfg.experiment.eval_scenarios = 2
    return cfg


def _drive(env, steps, pop_every=None, collect=None):
    """Goal-seeking rollout (collects data in the smoke scenario); optionally pops every AUV's window every ``pop_every`` steps."""
    pol = goal_seeking_policies(env.M)
    obs, _ = env.reset(0)
    rewards, windows = [], []
    for k in range(steps):
        obs, r, _t, _u, _i = env.step(np.stack([pol[i](obs[i]) for i in range(env.M)]))
        rewards.append(np.asarray(r, float))
        if pop_every and (k + 1) % pop_every == 0:
            for i in range(env.M):
                st = env.pop_window_stats(i)
                windows.append((k + 1, i, st, env.take_window_diag(i)))
    return obs, np.array(rewards), windows


# ------------------------------------------------------------------------------------------ neutrality
def _patch_noop(monkeypatch):
    for n in ("step", "visit"):
        monkeypatch.setattr(WindowDiagnostics, n, lambda self, *a, **k: None)
    monkeypatch.setattr(WindowDiagnostics, "overflow", lambda self, *a, **k: None)
    monkeypatch.setattr(WindowDiagnostics, "collect", lambda self, *a, **k: None)
    monkeypatch.setattr(WindowDiagnostics, "take", lambda self, i: {})
    monkeypatch.setattr(WindowDiagnostics, "partial", lambda self: {})


def _env_run(cfg):
    env = MultiAUVIoUTEnv(cfg)
    obs, rewards, _ = _drive(env, 80, pop_every=20)
    return hashlib.sha256(rewards.tobytes() + np.asarray(obs).tobytes()).hexdigest(), env.accounting()["collected"], env.accounting()["lost"]


def test_counters_do_not_change_environment_dynamics(smoke_cfg, monkeypatch):
    a, b = _env_run(smoke_cfg), _env_run(smoke_cfg)
    assert a == b                                                     # control: the run is deterministic
    _patch_noop(monkeypatch)
    assert _env_run(smoke_cfg) == a                                   # same rewards, observations, collection and loss with the counters disabled


def _train(cfg):
    t = Trainer(build_cfg(tiny(copy.deepcopy(cfg)), "s3a_fedmatd3"), CPU, None, 0)
    t.train(3)
    return t


def _fingerprint(t):
    hist = [{k: r[k] for k in ("round", "clients", "updates", "staleness", "n", "stale_factor", "relevance", "rho_sem", "rho_svc", "Z", "w",
                               "norms", "clip_scale", "cf_rel_tv", "cf_rel_effect", "relevance_status", "theta_norm")} for r in t.server.history]
    curve = [{k: v for k, v in r.items() if k != "sec"} for r in t.curve]
    return {"hist": hist, "curve": curve, "theta": t.server.theta.clone()}


def test_counters_do_not_change_training_or_aggregation(smoke_cfg, monkeypatch):
    t1, t2 = _train(smoke_cfg), _train(smoke_cfg)
    f1, f2 = _fingerprint(t1), _fingerprint(t2)
    assert f1["hist"] and f1["hist"] == f2["hist"] and f1["curve"] == f2["curve"] and torch.equal(f1["theta"], f2["theta"])   # control
    _patch_noop(monkeypatch)
    f3 = _fingerprint(_train(smoke_cfg))
    assert f3["hist"] == f1["hist"]                                    # identical actions -> rewards, weights w, Z, relevance, staleness, clip
    assert f3["curve"] == f1["curve"] and torch.equal(f3["theta"], f1["theta"])


# ------------------------------------------------------------------------------------------ window reset and settlement
def test_take_resets_the_window_and_each_count_belongs_to_one_update():
    d = WindowDiagnostics(3)
    for _ in range(5):
        d.step()
    d.collect(1, 0.5, 3.0); d.collect(1, 0.0, 0.0); d.visit(1); d.overflow(0.2, 1); d.overflow(0.1, -1)
    t1 = d.take(1)
    assert t1["fresh_steps"] == 5.0 and t1["fresh_coll_mbit"] == 0.5 and t1["collect_events"] == 1.0 and t1["hover_steps"] == 2.0
    assert t1["visits_started"] == 1.0 and t1["total_overflow_mbit"] == pytest.approx(0.3) and t1["fresh_owned_overflow_mbit"] == pytest.approx(0.2)
    t1b = d.take(1)
    assert all(v == 0.0 for v in t1b.values())                         # second take: nothing is counted twice
    t0 = d.take(0)                                                     # another AUV's window is independent and still intact
    assert t0["fresh_steps"] == 5.0 and t0["fresh_coll_mbit"] == 0.0 and t0["total_overflow_mbit"] == pytest.approx(0.3) and t0["fresh_owned_overflow_mbit"] == 0.0
    assert set(t1) == set(KEYS)


# ------------------------------------------------------------------------------------------ accounting consistency
def test_collection_and_overflow_accounting_is_consistent(smoke_cfg):
    env = MultiAUVIoUTEnv(smoke_cfg)
    _o, _r, windows = _drive(env, 90, pop_every=30)
    acc = env.accounting()
    assert len(windows) == 3 * env.M
    assert sum(w[3]["fresh_coll_mbit"] for w in windows) == pytest.approx(acc["collected"])          # every collected Mbit is in exactly one window
    assert acc["collected"] > 0.0
    for k in (30, 60, 90):                                                                             # network overflow is the same for all AUVs in a window
        net = {round(w[3]["total_overflow_mbit"], 9) for w in windows if w[0] == k}
        assert len(net) == 1
    assert sum({w[0]: w[3]["total_overflow_mbit"] for w in windows}.values()) == pytest.approx(acc["lost"])     # ... and sums to the network loss
    for _k, i, st, d in windows:
        assert d["fresh_coll_mbit"] == pytest.approx(st["coll_mbit"])                                  # no returned stats here: fresh == window statistic
        assert d["fresh_owned_overflow_mbit"] == pytest.approx(st["owned_loss_mbit"])
        assert d["fresh_owned_overflow_mbit"] <= d["total_overflow_mbit"] + 1e-12
        assert d["fresh_steps"] == st["steps"] == 30.0
        assert d["collect_events"] <= d["hover_steps"] <= d["fresh_steps"] and (d["fresh_coll_mbit"] > 0) == (d["collect_events"] > 0)
        assert d["visits_started"] >= 0 and all(np.isfinite(v) for v in d.values() if v is not None)
        for key in ("oldest_open_age_before_claim_s", "oldest_open_age_after_claim_s"):
            assert d[key] is None or d[key] >= 0.0
        if d["oldest_open_age_before_claim_s"] is not None and d["oldest_open_age_after_claim_s"] is not None:
            assert d["oldest_open_age_after_claim_s"] <= d["oldest_open_age_before_claim_s"]        # claiming only removes the older (mature) entries
    assert sum(w[3]["visits_started"] for w in windows) == sum(s.visits for s in env.sensors)       # agrees with the existing per-sensor visit counter


# ------------------------------------------------------------------------------------------ episode boundaries
def test_episode_boundary_does_not_mix_windows(smoke_cfg):
    env = MultiAUVIoUTEnv(smoke_cfg)
    _drive(env, 25)                                                    # one episode of work, no pop
    before = env.diag.partial()
    assert before["fresh_steps"][0] == 25.0 and sum(before["fresh_coll_mbit"]) > 0.0
    env.reset(1)
    log = env.episode_boundary_diagnostics()["log"][-1]
    assert log["partial_window_diag_discarded"]["fresh_steps"] == before["fresh_steps"]
    assert log["partial_window_diag_discarded"]["fresh_coll_mbit"] == before["fresh_coll_mbit"]       # reported, not carried over
    assert all(sum(v) == 0.0 for v in env.diag.partial().values())     # the new episode starts from empty counters
    env.pop_window_stats(0)
    d = env.take_window_diag(0)
    assert d["fresh_steps"] == 0.0 and d["fresh_coll_mbit"] == 0.0 and d["oldest_open_age_before_claim_s"] is None
    assert env.take_window_diag(0) is None                             # a window's diagnostics are handed out once


# ------------------------------------------------------------------------------------------ metadata per update
def test_noise_episode_and_step_metadata_belong_to_the_right_update(smoke_cfg):
    t = _train(smoke_cfg)
    p = t.proto
    assert p.created_log and len(p.created_log) == p.n_created
    T = t.env.T
    by_uid = {r["uid"]: r["diag"] for r in p.created_log}
    last = {}
    for r in p.created_log:
        d = r["diag"]
        ep = d["train_episode"]
        assert 0 <= ep < 3 and d["noise_std"] == pytest.approx(t.noise.std(ep))
        assert d["env_episode_id"] >= 1 and 0 <= d["episode_step"] <= T and set(KEYS) <= set(d)
        prev = last.get(r["client"])
        # the window runs from this client's previous update (same episode) or from the episode start
        start = prev["episode_step"] if prev is not None and prev["env_episode_id"] == d["env_episode_id"] else 0
        assert d["fresh_steps"] == d["episode_step"] - start, (r["uid"], d["fresh_steps"], d["episode_step"], start)
        last[r["client"]] = d
    for rec in t.server.history:                                       # the aggregation record carries the same metadata for each accepted update
        assert len(rec["window_diag"]) == len(rec["updates"])
        for cl, u, wdiag in zip(rec["clients"], rec["updates"], rec["window_diag"]):       # rec["updates"] holds the per-client update_id
            assert wdiag == by_uid[f"c{cl}-u{u}"]
    uids = {u["uid"] for u in p.update_log}
    assert uids <= set(by_uid)                                         # every settled update has a creation record


# ------------------------------------------------------------------------------------------ episode-reset audit
def _run(env, obs, n):
    pol = goal_seeking_policies(env.M)
    for _ in range(n):
        obs, *_rest = env.step(np.stack([pol[i](obs[i]) for i in range(env.M)]))
    return obs


def test_reset_lifecycle_capture_then_zero_in_order_exactly_once(smoke_cfg):
    env = MultiAUVIoUTEnv(smoke_cfg)
    obs, _ = env.reset(0)
    obs = _run(env, obs, 25)
    env.pop_window_stats(0)                                             # closes AUV 0's window but nobody takes its diag ...
    obs = _run(env, obs, 5)
    old = env.diag.partial()
    assert env._last_diag[0] is not None                                 # a stale closed-window record exists before the reset
    assert old["fresh_steps"][1] == 30.0 and old["fresh_steps"][0] == 5.0 and sum(old["fresh_coll_mbit"]) > 0.0
    assert env.episode_boundary_diagnostics()["n_boundaries"] == 0
    env.reset(1)
    d = env.episode_boundary_diagnostics()
    assert d["n_boundaries"] == 1                                        # recorded exactly once
    assert d["log"][0]["partial_window_diag_discarded"] == old           # (1)+(2) the OLD counters were captured before anything was cleared
    assert all(v == 0.0 for arr in env.diag.partial().values() for v in arr)       # (3)+(4) every counter of every AUV is zero
    assert env._last_diag == [None] * env.M and env.take_window_diag(0) is None    # (5) no closed-window record leaks into the new episode
    obs = _run(env, obs, 3)                                              # later activity must not alter the logged record (it holds copies)
    assert env.episode_boundary_diagnostics()["log"][0]["partial_window_diag_discarded"] == old


def test_first_update_window_of_new_episode_contains_only_new_episode_data(smoke_cfg):
    env = MultiAUVIoUTEnv(smoke_cfg)
    obs, _ = env.reset(0)
    _run(env, obs, 40)
    assert env.accounting()["collected"] > 0.0
    obs, _ = env.reset(1)
    _run(env, obs, 30)
    acc = env.accounting()                                               # accounting is per episode (new sensors)
    wins = [(env.pop_window_stats(i), env.take_window_diag(i)) for i in range(env.M)]
    assert all(d["fresh_steps"] == 30.0 for _s, d in wins)
    assert sum(d["fresh_coll_mbit"] for _s, d in wins) == pytest.approx(acc["collected"])
    assert wd.KEYS and all(d[k] >= 0.0 for _s, d in wins for k in KEYS)


def test_repeated_resets_neither_duplicate_nor_lose_boundary_records(smoke_cfg):
    env = MultiAUVIoUTEnv(smoke_cfg)
    obs, _ = env.reset(0)
    obs = _run(env, obs, 5)
    env.reset(1)
    obs, _ = env.reset(2)                                                # a reset with no activity still produces exactly one (zero) record
    obs = _run(env, obs, 7)
    env.reset(3)
    log = env.episode_boundary_diagnostics()["log"]
    assert [r["partial_window_diag_discarded"]["fresh_steps"][0] for r in log] == [5.0, 0.0, 7.0]
    ids = [r["ended_episode_id"] for r in log]
    assert len(set(ids)) == 3 and ids == sorted(ids) and ids[-1] - ids[0] == 2 and env.episode_boundary_diagnostics()["n_boundaries"] == 3
    assert all(v == 0.0 for arr in env.diag.partial().values() for v in arr)


# ------------------------------------------------------------------------------------------ asynchronous windows
def test_async_auv_windows_are_accounted_independently_over_their_own_span(smoke_cfg):
    env = MultiAUVIoUTEnv(smoke_cfg)
    obs, _ = env.reset(0)
    lost_at, diag = {}, {}
    plan = {30: [0], 45: [1], 60: [0], 75: [1, 0, 2]}                    # AUVs close their windows at different times
    t = 0
    for stop in sorted(plan):
        obs = _run(env, obs, stop - t)
        t = stop
        lost_at[t] = env.accounting()["lost"]
        for i in plan[stop]:
            env.pop_window_stats(i)
            diag[(t, i)] = env.take_window_diag(i)
    assert diag[(30, 0)]["fresh_steps"] == 30 and diag[(45, 1)]["fresh_steps"] == 45
    assert diag[(60, 0)]["fresh_steps"] == 30 and diag[(75, 1)]["fresh_steps"] == 30 and diag[(75, 0)]["fresh_steps"] == 15
    assert diag[(75, 2)]["fresh_steps"] == 75                           # AUV 2 never closed a window before
    # network overflow is measured over each AUV's OWN window, not over a common interval
    assert diag[(30, 0)]["total_overflow_mbit"] == pytest.approx(lost_at[30])
    assert diag[(45, 1)]["total_overflow_mbit"] == pytest.approx(lost_at[45])
    assert diag[(60, 0)]["total_overflow_mbit"] == pytest.approx(lost_at[60] - lost_at[30])
    assert diag[(75, 1)]["total_overflow_mbit"] == pytest.approx(lost_at[75] - lost_at[45])
    assert diag[(75, 0)]["total_overflow_mbit"] == pytest.approx(lost_at[75] - lost_at[60])
    assert diag[(75, 2)]["total_overflow_mbit"] == pytest.approx(lost_at[75])
    for i in range(env.M):                                              # each AUV's windows partition its own collection exactly
        mine = sum(d["fresh_coll_mbit"] for (tt, a), d in diag.items() if a == i)
        assert mine == pytest.approx(env.collected_units_by_auv[i] * env.q)


# ------------------------------------------------------------------------------------------ returned statistics are not re-counted
def test_returned_statistics_are_not_double_counted_in_fresh_counters(smoke_cfg):
    env = MultiAUVIoUTEnv(smoke_cfg)
    obs, _ = env.reset(0)
    obs = _run(env, obs, 30)
    first = [env.pop_window_stats(i) for i in range(env.M)]
    d1 = [env.take_window_diag(i) for i in range(env.M)]
    i = int(np.argmax([s["coll_mbit"] for s in first]))
    assert first[i]["coll_mbit"] > 0.0
    assert env.return_window_stats(i, first[i], env.episode_id) is True   # a rejected/expired update hands its statistics back
    obs = _run(env, obs, 30)
    st2, d2 = env.pop_window_stats(i), env.take_window_diag(i)
    assert st2["coll_mbit"] == pytest.approx(first[i]["coll_mbit"] + d2["fresh_coll_mbit"])      # stats include the returned mass ...
    assert st2["owned_loss_mbit"] == pytest.approx(first[i]["owned_loss_mbit"] + d2["fresh_owned_overflow_mbit"])
    assert d2["fresh_steps"] == 30.0 and d2["fresh_coll_mbit"] < st2["coll_mbit"]                # ... the fresh counters do not
    assert d1[i]["fresh_coll_mbit"] + d2["fresh_coll_mbit"] == pytest.approx(env.collected_units_by_auv[i] * env.q)   # nothing counted twice


# ------------------------------------------------------------------------------------------ persistence at intermediate and final checkpoints
def test_created_and_settled_diagnostics_persist_at_intermediate_and_final_checkpoints(smoke_cfg, tmp_path):
    import json
    cfg = build_cfg(tiny(copy.deepcopy(smoke_cfg)), "s3a_fedmatd3")
    (tmp_path / "checkpoints").mkdir()
    t = Trainer(cfg, CPU, tmp_path, 0)
    t.train(3, ckpt_every=1)
    t.save("final")
    files = {n: json.loads((tmp_path / f"update_diagnostics_{n}.json").read_text()) for n in ("ep1", "ep2", "ep3", "final")}
    created = [len(f["created"]) for f in files.values()]
    assert created == sorted(created) and created[-1] == t.proto.n_created > 0
    assert len(files["final"]["settled"]) == len(t.proto.update_log)
    for a, b in (("ep1", "ep2"), ("ep2", "ep3"), ("ep3", "final")):
        assert files[b]["created"][:len(files[a]["created"])] == files[a]["created"]            # checkpoints are cumulative prefixes
    assert files["final"]["created"] == json.loads(json.dumps(t.proto.created_log))
    uids = {r["uid"] for r in files["final"]["created"]}
    assert {r["uid"] for r in files["final"]["settled"]} <= uids
    hist = json.loads((tmp_path / "aggregation_history_final.json").read_text())
    by_uid = {r["uid"]: r["diag"] for r in files["final"]["created"]}
    for rec in hist:
        for cl, u, wdiag in zip(rec["clients"], rec["updates"], rec["window_diag"]):
            assert wdiag == by_uid[f"c{cl}-u{u}"]
