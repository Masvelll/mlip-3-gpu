"""Local checks for the campaign, summary and launcher. No CUDA runtime required."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import campaign as c
from replicas import run_batch
import summarize as s


class CampaignTests(unittest.TestCase):
    def test_modes(self):
        args = argparse.Namespace(binary="baseline", candidate="pipe12")
        with patch.object(c, "args", args, create=True):
            for mode in ("ne1", "ne8.c1", "p4.k15", "np2.vglobal8", "e16.i0.alt"):
                exe, mps, ranks, replicas, flags = c.options(mode)
                self.assertEqual((mps, ranks, replicas), s.decode(mode)[:3])
                self.assertEqual(exe, "pipe12" if mode.endswith(".alt") else "baseline")
            self.assertEqual(c.options("p4.k15")[4]["MLIP_MPS_SKIN"], "1.5")
            for bad in ("e0", "p3", "np8.v", "p2.alt.alt", "ne1.s2", "e4.c1.c4", "e1.k0"):
                with self.assertRaises(ValueError):
                    c.options(bad)

    def test_decks(self):
        for case in c.CASES:
            check, small = c.lammps(case, "fp64", 0, 0, cpu=True)
            run, full = c.lammps(case, "fp32", 100, 2, verify=True)
            self.assertLessEqual(small, full)
            self.assertIn("gpu=false precision=fp64", check)
            self.assertIn("run 0\n", check)
            self.assertIn("run 100 pre no", run)
            self.assertLess(run.index("shell sh ../done.sh"), run.index("write_dump"))
            self.assertIn("fx fy fz type", run)
        carbon, _ = c.lammps("c990", "fp32", 30, 2)
        self.assertIn("create 3000 20261114 ", carbon)
        quartz, atoms = c.lammps("quartz26", "fp32", 1, 0)
        self.assertIn("quartz_relaxed_2x.data", quartz)
        self.assertEqual(atoms, 15552)
        self.assertIn("neighbor 1.5 bin", c.lammps("al64", "fp32", 10, 0, skin="1.5")[0])

    def test_compare(self):
        ref = ([1., 2., 3.], [0.]*3, [0.]*7)
        self.assertEqual(c.compare("c990", "fp32", ref, ref)["max_errors"], [0.]*3)
        for i, err in enumerate((1e-4, 2e-4, 2.)):
            changed = [list(v) for v in ref]
            changed[i][-1] += err
            with self.assertRaises(ValueError):
                c.compare("c990", "fp32", changed, ref)
        with self.assertRaises(ValueError):
            list(s.accuracy("test", {("c990", "fp32", "static"): [
                dict(atoms=1, max_errors=[float("nan"), 0., 0.], limits=[1., 1., 1.])]}))

    def test_wave_requires_all_participants(self):
        # The second replica ends last. The wave lasts three seconds.
        row = dict(case="c990", precision="fp32", mode="e2", rep=1, mps=True,
                   ranks=1, replicas=2, pids=[11, 12], clients=[11, 12],
                   steps=90, wall_s=3., aggregate_sps=60., loop_sps=45.,
                   runs=[dict(start_ns=0, end_ns=2*10**9, seconds=2.),
                         dict(start_ns=10**9, end_ns=3*10**9, seconds=2.)])
        s.check_wave(row, 90, False)
        for corruption in (dict(wall_s=2.), dict(clients=[11]), dict(pids=[12, 12]),
                           dict(steps=45), dict(aggregate_sps=90.), dict(ranks=2)):
            with self.assertRaises(ValueError):
                s.check_wave(dict(row, **corruption), 90, False)
        with self.assertRaises(ValueError):
            s.check_wave(row, 90, True)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.out = self.work / "batch"
        self.deck = self.work / "in"
        self.deck.write_text("test")
        self.env = dict(os.environ, PATH=str(self.work)+os.pathsep+os.environ["PATH"],
                        CUDA_VISIBLE_DEVICES="0", SLURM_CPUS_PER_TASK="1")
        self.worker = self.work / "worker"
        self.worker.write_text("""#!/bin/sh
echo "rank 0 -> node:GPU0/1"
echo "Loop time of 1 on 1 procs for 1 steps with 1 atoms"
echo "Status of client {PID: $$, UID: 123} is ACTIVE" >> "$CUDA_MPS_LOG_DIRECTORY/server.log"
""")
        self.worker.chmod(0o700)
        control = self.work / "nvidia-cuda-mps-control"
        control.write_text("""#!/bin/sh
if [ "$1" = "-d" ]; then
    echo "$CUDA_MPS_PIPE_DIRECTORY" > "$CUDA_MPS_LOG_DIRECTORY/start"
else
    read action
    echo "$action" > "$CUDA_MPS_LOG_DIRECTORY/stop"
fi
""")
        control.chmod(0o700)

    def launch(self, seeds=(15, 16)):
        return run_batch(self.worker, self.deck, self.out, seeds, 1, True, self.env)

    def test_batch_and_daemon_lifetime(self):
        result = self.launch()
        self.assertEqual(result, json.loads((self.out / "batch.json").read_text()))
        self.assertEqual([r["seed"] for r in result["runs"]], [15, 16])
        self.assertEqual((self.out / "mps/stop").read_text().strip(), "quit")
        self.assertFalse(Path((self.out / "mps/start").read_text().strip()).exists())
        with self.assertRaises(FileExistsError):
            self.launch()

    def test_cleanup_on_failure(self):
        self.worker.write_text("#!/bin/sh\nexit 3\n")
        with self.assertRaises(RuntimeError):
            self.launch()
        self.assertEqual((self.out / "mps/stop").read_text().strip(), "quit")
        self.assertFalse((self.out / "batch.json").exists())

    def test_missing_attachment(self):
        self.worker.write_text(self.worker.read_text().replace("PID: $$", "PID: 0"))
        with self.assertRaisesRegex(RuntimeError, "MPS client PIDs"):
            self.launch()

    def test_invalid_inputs(self):
        for invalid in ([], [5, 5], [0], [900000001]):
            with self.assertRaises(ValueError):
                self.launch(invalid)
        self.env["CUDA_VISIBLE_DEVICES"] = "0,1"
        with self.assertRaises(ValueError):
            self.launch()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
