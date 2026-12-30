"""Offline training experiment checks. The binary dump test additionally needs NumPy."""
from pathlib import Path
import tempfile
import unittest

import angular
import control
import ensemble
import fit
import quartz
import radial
import summarize as report


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "src" / "gpu"


class FitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def test_holdout(self):
        row = (HERE / "tiny.cfg").read_bytes()
        train, other = (self.directory / name for name in ("train", "other"))
        train.write_bytes(row)
        different_label = row.replace(b"-5.0", b"-6.0")
        others = [row.replace(b"1   0    2.0", f"1   0    {3+i}.0".encode()) for i in range(16)]
        other.write_bytes(b"\n".join([different_label, *others, *others]))
        self.assertEqual(fit.holdout(train, other), b"\n".join(others))
        other.write_bytes(b"\n".join([row, different_label, *others[:-1]]))
        with self.assertRaises(ValueError):
            fit.holdout(train, other)

    def test_validation(self):
        lines = (["E 1.0"] + ["F 0"] * 3 + ["S -2"] * 9) * 16
        pred = list(lines)
        pred[0] = "E 1.5"
        delta = fit.compare_predictions(pred, lines)
        self.assertEqual(delta["E"], dict(count=16, maximum=0.5, rms=0.125))
        self.assertEqual(delta["F"]["maximum"], 0)
        for bad in (lines[1:], ["E nan"] + lines[1:], ["S 1"] + lines[1:]):
            with self.assertRaises(ValueError):
                fit.compare_predictions(bad, lines)

    def test_dispatch(self):
        mma = "GPU training: Tensor Core derivatives (FP64)"
        sparse = "GPU training: sparse CUDA derivatives (FP64)"
        reference = "GPU training: ordinary CUDA derivatives (FP64)"
        self.assertEqual(fit.derivative(sparse, "fast"), "sparse")
        self.assertEqual(fit.derivative(mma, "fast"), "mma")
        self.assertEqual(fit.derivative(mma, "peer"), "mma")
        self.assertEqual(fit.derivative(mma+" traced moments", "linear"), "mma")
        self.assertEqual(fit.derivative(sparse+" FP64 MMA moments", "angular"), "sparse")
        with self.assertRaises(ValueError):
            fit.derivative(mma+" FP64 MMA moments", "linear")
        with self.assertRaises(ValueError):
            fit.derivative(sparse+" traced moments", "angular")
        self.assertEqual(fit.derivative(reference, "control"), "control")
        self.assertEqual(fit.derivative("", "ordered"), "regular")
        for log, mode in ((sparse, "mma"), (mma, "ordered"), (reference, "fast"),
                          (mma+sparse, "fast"), ("", "fast"), (mma, "sparse")):
            with self.assertRaises(ValueError):
                fit.derivative(log, mode)

    def test_batch_worker(self):
        screen = """GPU training: packed chain
GPU training: loss and gradient of 96 of 96 configurations on 1 GPU(s)
GPU training: Tensor Core derivatives (FP64)
GPU training: least squares
GPU training: forward
BFGS iter 0: f=0.25
BFGS loop timing: 0.27 s, 1 iterations, 1 evaluations
BFGS reused 1 of 2 loss and gradient requests
training complete"""
        result = ensemble.verify_fit(screen, 96)
        regular = screen.replace("packed chain", "packed chain (ordered)").replace("Tensor Core derivatives", "")
        self.assertEqual(ensemble.verify_fit(regular, 96, True)["derivative"], "regular")
        with self.assertRaises(ValueError):
            ensemble.verify_fit(screen, 96, True)
        with self.assertRaises(ValueError):
            ensemble.verify_fit(regular, 96)
        self.assertEqual((result["iterations"], result["requests"]), (1, 2))
        for token in ("training complete", "BFGS iter", "packed chain", "GPU training: forward",
                      "BFGS reused", "least squares", "Tensor Core derivatives", "1 GPU(s)"):
            with self.assertRaises(ValueError):
                ensemble.verify_fit(screen.replace(token, ""), 96)
        with self.assertRaises(ValueError):
            ensemble.verify_fit(screen.replace("0.25", "1e999"), 96)

    def test_batch_layout(self):
        fixed = "GPU training: fixed linear batch budget 8192 MiB\n"
        line = "GPU training: Tensor Core derivatives (compensated TF32), 512 site slots, 3 batches\n"
        self.assertEqual(ensemble.batch_layout(line, None), (512, 3))
        self.assertEqual(ensemble.batch_layout(fixed + line, 8192), (512, 3))
        self.assertEqual(ensemble.batch_layout(fixed, 8192, True), (None, None))
        with self.assertRaises(ValueError):
            ensemble.batch_layout(fixed + line, 8192, True)
        self.assertEqual(ensemble.batch_layout(line.replace("3 batches", "1 batch"), None), (512, 1))
        for log, budget in [(line, 8192), (fixed + line, None), (fixed + line, 4096),
                            (line + line.replace("3 batches", "4 batches"), None),
                            (line.replace("512", "0"), None)]:
            with self.assertRaises(ValueError):
                ensemble.batch_layout(log, budget)

    def test_cpu_control(self):
        grad = "GPU training: forward\n"
        cpu = "least squares: on the CPU\n"
        gpu = "GPU training: least squares\n"
        fit.verify_linear(grad+cpu, True)
        fit.verify_linear(grad+gpu, False)
        for value in (True, False):
            for bad in (cpu, gpu, grad, grad+cpu+gpu, grad+(gpu if value else cpu)):
                with self.assertRaises(ValueError):
                    fit.verify_linear(bad, value)

    def test_angular_and_training_errors(self):
        self.assertEqual(report.angular("normal"), "direct")
        self.assertEqual(report.angular("packed chain, Horner derivatives, traced moments"), "trace")
        self.assertEqual(report.angular("FP64 MMA moments"), "fp64_mma")
        self.assertEqual(report.angular("compensated MMA moments"), "tf32_mma")
        self.assertEqual(report.angular("traced moments\nFP64 MMA moments"), "fp64_mma+trace")
        log = "".join(f"{key}   absolute difference = {i}\n" for i in range(5)
                      for key in ("Maximal", "Average", "RMS"))
        self.assertEqual(report.training_errors(log)[14], 4)
        for bad in (log.splitlines()[0], log.replace(" = 0", " = nan", 1)):
            with self.assertRaises(ValueError):
                report.training_errors(bad)

    def test_metrics(self):
        log = """GPU training: forward
GPU training: forward
BFGS iter 0: f=3.0
BFGS iter 1: f=1e-05
step limit reached
BFGS loop timing: 3.50 s, 2 iterations, 2 evaluations: loss and gradient 2.00 s, reduction 0.02 s, BFGS update 0.33 s, saving the potential 0.15 s, least squares 1.00 s, other 0.00 s
BFGS reused 1 of 3 loss and gradient requests
training complete
"""
        err = "".join(f"RMS   absolute difference = {i}\n" for i in range(5))
        result = report.fit_metrics(log, err)
        self.assertEqual(result["last_loss"], 1e-5)
        self.assertEqual(result["requests"], 3)
        self.assertEqual(result["validation_S_RMS"], 4)
        for bad in ("training complete", "1 of 3", "iter 1:", "GPU training:", "least squares"):
            with self.assertRaises(ValueError):
                report.fit_metrics(log.replace(bad, "?", 1), err)
        with self.assertRaises(ValueError):
            report.fit_metrics(log, err.splitlines()[0])

    def test_summary_rejects_missing_repeat(self):
        rows = [dict(mode="base", rep=i, seconds=t) for i, t in enumerate([8, 1, 5], 1)]
        def summarize(seq):
            return list(report.summary(seq, ("mode",), ("seconds",)))
        self.assertEqual(summarize(rows)[0]["seconds"], 5)
        with self.assertRaises(ValueError):
            summarize(rows[1:])

    def test_matrix_checks(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy")
        def dump(name, *values):
            path = self.directory / name
            np.array(values, dtype="<f8").tofile(str(path))
            return path
        base = dump("base", 1, 2, 0, 4, 8, 8)
        alt = dump("alt", 1, 1, 9, 4, 8, 6)
        self.assertEqual(report.matrix_errors(alt, base, 2), (0.25, 0.25))
        for bad in (dump("short", 1, 1), dump("nan", 1, 1, 0, 4, np.nan, 1)):
            with self.assertRaises(ValueError):
                report.matrix_errors(bad, base, 2)

    def test_generators(self):
        control.generate(SOURCE, self.directory)
        self.assertIn("ordinary CUDA derivatives", (self.directory / "profile.cu").read_text())
        updated = (self.directory / "mtpr_cuda_jac.cuh").read_text()
        self.assertEqual(updated.count(control.CONTRACT), 1)
        factors = self.directory / "factors"
        control.generate(SOURCE, factors, independent=True)
        self.assertIn("MLIP_BENCH_ANGULAR_MMA", (factors / "profile.cu").read_text())
        self.assertEqual((SOURCE / "mtpr_cuda_jac.cuh").read_bytes(),
                         (factors / "mtpr_cuda_jac.cuh").read_bytes())
        with self.assertRaises(FileExistsError):
            control.generate(SOURCE, self.directory)
        src = (SOURCE / "mtpr_cuda.cu").read_text()
        self.assertIn("RAD_MMA", radial.make(src, "radmma"))
        self.assertNotIn("RAD_MMA", radial.make(src, "radloop"))
        for mode in ("radmma", "radloop"):
            stage = radial.make(src, mode).split("// ---- stage 0b:")[1].split("// ---- stage 1:")[0]
            self.assertEqual(stage.count("for (int j = tid;"), 2)
            self.assertEqual(stage.count("if (FAST) ipw[j]"), 1)
        with self.assertRaises(ValueError):
            radial.make(src, "typo")

    def test_angular_prototypes(self):
        for mode in angular.MODES:
            dest = self.directory / mode
            angular.generate(SOURCE, mode, dest)
            if mode == "train-tf32":
                code = (dest / "profile.cu").read_text()
                self.assertIn("compensated MMA moments", code)
            else:
                code = (dest / "mtpr_cuda.cu").read_text()
                self.assertIn("mom_mma", code)
                self.assertIn("tiles=nullptr", (dest / "mtpr_chain.h").read_text())
                self.assertIn("upload.tile_offset = plan.append_tiles(cbuf)", code)
                self.assertIn("c.tiles = device + tile_offset", code)
                self.assertEqual("ax=__shfl_sync" in code, mode == "infer-lane")
            self.assertEqual("tf_prod(ah,al,bh,d)" in code, mode.endswith("tf32"))
            with self.assertRaises(FileExistsError):
                angular.generate(SOURCE, mode, dest)
        with self.assertRaises(ValueError):
            angular.generate(SOURCE, "typo", self.directory)

    def test_quartz_geometry(self):
        data = self.directory / "atoms.data"
        data.write_text("0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\nAtoms # atomic\n\n" +
                        "".join(f"{i+1} {1 if i%3 == 0 else 2} 1 2 3\n" for i in range(72)))
        quartz.generate(data, self.directory)
        for n, cfgs, atoms in ((4, 1, 72), (96, 96, 216)):
            path = self.directory / f"sub{n}.in.cfg"
            cfg = list(fit.records(path))
            self.assertEqual(len(cfg), cfgs)
            self.assertTrue(all(int(row.split()[2]) == atoms for row in cfg))


if __name__ == "__main__":
    unittest.main()
