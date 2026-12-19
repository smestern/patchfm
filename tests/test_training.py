"""Checkpoints that survive interruption, stopping, and the metrics history."""

import json
import shutil
from datetime import datetime
from pathlib import Path

import pytest
import torch

from patchfm.model.chronos2 import META_FILE, load_model
from patchfm.model.training import (EMA, STATE_FILE, History, Stopper, deadline, find_last, load_train_state,
                                    load_yaml, lr_factor, param_groups, plot_progress, save_last, shard_changes)

SMALL = "autogluon/chronos-2-small"
CFG = {"warmup_steps": 10, "max_steps": 100, "min_lr_frac": 0.1, "lr": 1e-4}


@pytest.fixture
def trained(tmp_path):
    """chronos-2-small with a few optimizer steps taken, and its run dir."""
    try:
        model, meta = load_model(SMALL, "fixed", device="cpu")
    except OSError as e:
        pytest.skip(f"{SMALL} unavailable: {e}")
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=CFG["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(CFG))
    for _ in range(3):
        sum(p.float().pow(2).mean() for p in model.parameters()).backward()   # any loss: we test state, not fit
        opt.step()
        opt.zero_grad()
        sched.step()
    return model, meta, opt, sched, tmp_path


def _fresh_opt(model):
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=CFG["lr"])
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(CFG))


def test_save_and_resume_restores_state(trained):
    model, meta, opt, sched, run = trained
    save_last(model, opt, sched, 3, 0.5, run, meta, horizon=1024)
    ckpt = find_last(run)
    assert ckpt == run / "last" and not (run / "last.tmp").exists() and not (run / "last.old").exists()
    model2, _ = load_model(ckpt, device="cpu")
    opt2, sched2 = _fresh_opt(model2)
    st = load_train_state(ckpt, opt2, sched2)
    assert st["step"] == 3 and st["best_val_loss"] == 0.5
    assert sched2.last_epoch == sched.last_epoch and sched2.get_last_lr() == sched.get_last_lr()
    a, b = opt.state_dict()["state"], opt2.state_dict()["state"]
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k]["exp_avg"], b[k]["exp_avg"])
    for (n, p), (_, q) in zip(model.named_parameters(), model2.named_parameters()):
        torch.testing.assert_close(p, q, msg=n)


def test_find_last_survives_a_kill_mid_save(trained):
    model, meta, opt, sched, run = trained
    save_last(model, opt, sched, 3, 0.5, run, meta, horizon=1024)
    save_last(model, opt, sched, 4, 0.5, run, meta, horizon=1024)
    # killed while writing the next one: last.tmp has weights but no train_state.pt
    shutil.copytree(run / "last", run / "last.tmp")
    (run / "last.tmp" / STATE_FILE).unlink()
    assert find_last(run) == run / "last"
    # killed after last/ -> last.old/ but before last.tmp/ -> last/: the newer complete copy wins
    shutil.rmtree(run / "last.tmp")
    shutil.copytree(run / "last", run / "last.tmp")
    meta_tmp = json.loads((run / "last.tmp" / META_FILE).read_text())
    (run / "last.tmp" / META_FILE).write_text(json.dumps({**meta_tmp, "step": 5}))
    (run / "last").rename(run / "last.old")
    assert find_last(run) == run / "last.tmp"
    # the next save cleans up whatever it finds
    save_last(model, opt, sched, 6, 0.5, run, meta, horizon=1024)
    assert find_last(run) == run / "last" and not (run / "last.old").exists() and not (run / "last.tmp").exists()
    assert find_last(run / "nothing_here") is None


def test_deadline():
    now = datetime(2026, 10, 10, 22, 30)
    assert deadline(now=now) is None
    assert deadline("23:00", now=now) == datetime(2026, 10, 10, 23, 0)
    assert deadline("08:00", now=now) == datetime(2026, 10, 11, 8, 0)      # tomorrow morning
    assert deadline(max_hours=2, now=now) == datetime(2026, 10, 11, 0, 30)
    assert deadline("23:00", max_hours=2, now=now) == datetime(2026, 10, 10, 23, 0)


def test_stopper_stop_file_and_deadline(tmp_path):
    (tmp_path / "STOP").touch()                 # stale file from a previous session is ignored
    s = Stopper(tmp_path, install_signals=False)
    assert not (tmp_path / "STOP").exists() and s.check() is None
    (tmp_path / "STOP").touch()
    assert s.check() == "STOP file" and not (tmp_path / "STOP").exists()
    assert Stopper(tmp_path, until=datetime(2000, 1, 1), install_signals=False).check().startswith("time limit")


def test_history_drops_redone_steps_and_plots(tmp_path):
    h = History(tmp_path / "history.csv")
    for step in range(50, 501, 50):
        h.add("train", step, loss=1 / step, lr=1e-4, windows_per_s=30.0, grad_norm=20.0 / step ** 0.5)
        if step % 100 == 0:
            h.add("val", step, loss=2 / step, cc_crps=1.0, cc_pers_crps=5.0, cc_gamma=0.1, cc_coverage_80=0.7,
                  cc_rmse_median=3.0, cc_rmse_subthreshold=2.0, cc_spike_count_err=4.0, cc_gamma_early=0.3,
                  cc_peak_err_early=40.0 - step / 20, raw_loss=2.2 / step, raw_cc_crps=1.1, cc_below_q10=0.15,
                  cc_above_q90=0.05, **({"cc_vr": 0.9, "cc_vr_early": 0.5} if step >= 200 else {}))  # added mid-run
    resumed = History(tmp_path / "history.csv", resume_step=300)    # checkpoint was at step 300
    df = resumed.frame()
    assert df.step.max() == 300 and len(df[df.kind == "val"]) == 3
    plot_progress(df, tmp_path / "progress.png", "test", grad_clip=1.0)
    assert (tmp_path / "progress.png").stat().st_size > 10_000


def test_shard_changes(pilot_shards):
    """A run resumes only on the build it started on: a rebuild, a dandiset or new norm stats are reported."""
    m = json.loads((pilot_shards / "manifest.json").read_text())
    ids = sorted(d["id"] for d in m["dandisets"])
    run = {"shards_created": m["created"], "shards_dandisets": ids}
    assert shard_changes(run, m["norm_stats"], m) == []
    assert shard_changes({"shards_created": m["created"]}, None, m) == []        # runs from before these were saved
    out = shard_changes({**run, "shards_created": "2026-01-01T00:00:00"}, m["norm_stats"], m)
    assert len(out) == 1 and "rebuilt" in out[0]
    assert "dandisets" in shard_changes({**run, "shards_dandisets": ids[:-1] + ["999999"]}, m["norm_stats"], m)[0]
    old = json.loads(json.dumps(m["norm_stats"]))
    old["CC"]["response"]["mean"] -= 1.0
    del old["CC"]["stimulus"]
    out = shard_changes(run, old, m)
    assert any(s.startswith("CC response norm: mean") for s in out) and any("CC stimulus: new" in s for s in out)


def test_load_yaml_reads_exponent_floats():
    """PyYAML alone reads 1e-5 as a string, which crashed train.py at the optimizer."""
    assert load_yaml("1e-5") == 1e-5 and isinstance(load_yaml("5e-05"), float)
    assert load_yaml("-2E3") == -2000.0 and load_yaml("1.0e-5") == 1e-5
    assert load_yaml("500") == 500 and load_yaml("c2_ft_v3") == "c2_ft_v3" and load_yaml("[CC, I0]") == ["CC", "I0"]
    cfg = load_yaml((Path(__file__).parents[1] / "configs" / "train.yaml").read_text())
    for k in ("lr", "min_lr_frac", "weight_decay", "grad_clip"):
        assert isinstance(cfg[k], float), k


def test_ema_averages_restores_and_resumes(trained):
    model, meta, opt, sched, run = trained
    ema = EMA(model, decay=0.9)
    ema.updates = 100                                   # past the warm-up, so the decay is 0.9
    before = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)                                   # 0.9 * before + 0.1 * (before + 1)
    with ema.applied(model):
        for p, b in zip(model.parameters(), before):
            torch.testing.assert_close(p, b + 0.1)
    for p, b in zip(model.parameters(), before):        # the model gets its own weights back
        torch.testing.assert_close(p, b + 1.0)
    save_last(model, opt, sched, 3, 0.5, run, meta, horizon=1024, ema=ema)
    again = EMA(model, decay=0.99)                      # starts from the current weights...
    st = load_train_state(find_last(run), *_fresh_opt(model), ema=again)
    for a, b in zip(again.shadow, ema.shadow):          # ...then takes the saved average, keeping its own decay
        torch.testing.assert_close(a, b)
    assert again.decay == 0.99 and again.updates == 101 and st["step"] == 3
    save_last(model, opt, sched, 4, 0.5, run, meta, horizon=1024)
    assert "ema" not in load_train_state(find_last(run), *_fresh_opt(model), ema=again)   # runs without EMA


def test_ema_warmup_forgets_the_start(trained):
    """A fresh average moves 90% of the way on its first update, instead of 0.1% with decay 0.999."""
    model, *_ = trained
    ema = EMA(model, decay=0.999)
    p0 = next(model.parameters()).detach().clone()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)                                   # decay min(0.999, 1/10)
    torch.testing.assert_close(ema.shadow[0], p0 + 0.9)
    assert ema.updates == 1


def test_param_groups_give_heads_their_own_lr():
    """Backbone groups at the optimizer's lr, cell embedder / spike head at lr x embedder_lr_mult, a sample head at
    sample_lr (or the embedder's lr without it); no weight decay on biases and norms."""
    from torch import nn
    m = nn.Module()
    m.encoder, m.cell_embedder, m.sample_head = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4)
    lrs = [(len(g["params"]), g.get("lr"), g["weight_decay"]) for g in param_groups(m, 0.01, 1e-5, 50, 5e-4)]
    assert lrs == [(1, None, 0.01), (1, None, 0.0), (1, 1e-5 * 50, 0.01), (1, 1e-5 * 50, 0.0),
                   (1, 5e-4, 0.01), (1, 5e-4, 0.0)]
    assert [g.get("lr") for g in param_groups(m, 0.01, 1e-5, 50)][-2:] == [1e-5 * 50] * 2


def test_ema_loads_by_name_whatever_the_order_of_the_parts():
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    forked, reloaded = torch.nn.Module(), torch.nn.Module()
    forked.head, forked.reader = a, b                        # the reader attached to a loaded model
    reloaded.reader, reloaded.head = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    ema = EMA(reloaded, 0.9)
    ema.load_state_dict(EMA(forked, 0.9).state_dict())
    with ema.applied(reloaded):
        for part in ("head", "reader"):
            torch.testing.assert_close(getattr(reloaded, part).weight, getattr(forked, part).weight)
    with pytest.raises(ValueError, match="match"):
        ema.load_state_dict(EMA(a, 0.9).state_dict())
