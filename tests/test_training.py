"""Checkpoints that survive interruption, stopping, and the metrics history."""

import json
import shutil
from datetime import datetime

import pytest
import torch

from patchfm.model.chronos2 import META_FILE, load_model
from patchfm.model.training import (STATE_FILE, History, Stopper, deadline, find_last, load_train_state,
                                    lr_factor, param_groups, plot_progress, save_last)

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
        h.add("train", step, loss=1 / step, lr=1e-4, windows_per_s=30.0)
        if step % 100 == 0:
            h.add("val", step, loss=2 / step, cc_crps=1.0, cc_pers_crps=5.0, cc_gamma=0.1, cc_coverage_80=0.7,
                  cc_rmse_median=3.0, cc_rmse_subthreshold=2.0, cc_spike_count_err=4.0)
    resumed = History(tmp_path / "history.csv", resume_step=300)    # checkpoint was at step 300
    df = resumed.frame()
    assert df.step.max() == 300 and len(df[df.kind == "val"]) == 3
    plot_progress(df, tmp_path / "progress.png", "test")
    assert (tmp_path / "progress.png").stat().st_size > 10_000
