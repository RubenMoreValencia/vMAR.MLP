"""Independent native C23 smoke contracts; requires VMAR_MLP_LIBRARY."""
import math
import os
import unittest

from vmar_mlp import NativeLibrary, Network, temporal_windows


@unittest.skipUnless(os.getenv("VMAR_MLP_LIBRARY"), "Set VMAR_MLP_LIBRARY to native C23 shared library")
class PublicContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = NativeLibrary()

    def test_multi_output_and_gradient(self):
        with Network(self.native, (2, 4, 2), ("tanh", "identity"), seed=17) as net:
            self.assertEqual(len(net.predict([1., 0.])), 2)
            loss, gradient = net.loss_gradient([[1., 0.], [0., 1.]],
                                               [[.2, .3], [.8, .7]])
            self.assertTrue(math.isfinite(loss))
            self.assertEqual(len(gradient), net.parameter_count)
            before = net.parameters
            net.step([[1., 0.]], [[.2, .3]], step=.01)
            self.assertNotEqual(before, net.parameters)

    def test_recovery(self):
        with Network(self.native, (2, 1), ["identity"], seed=1) as net:
            net.parameters = (2., 3., 0.)
            scores, choice = net.evaluate_actions([1.], [[1.], [2.]], [True, True])
            self.assertEqual(scores, (5., 8.))
            self.assertEqual(choice, 1)

    def test_temporal_windows(self):
        x, y = temporal_windows(self.native, [[1., 4.], [2., 5.], [3., 6.]], 2)
        self.assertEqual(x, ((1., 4., 2., 5.),))
        self.assertEqual(y, ((3., 6.),))

    def test_memory_and_train(self):
        with Network(self.native, (1, 2, 1), ["tanh", "identity"], seed=17) as net:
            report = net.dynamic_step([[0.], [1.]], [[0.], [1.]], step=.02)
            self.assertIn(report["accepted"], (0, 1))
            self.assertEqual(len(net.memory), net.parameter_count)
            result = net.train([[0.], [1.]], [[0.], [1.]],
                               target_time=.2, nominal_step=.05)
            self.assertGreaterEqual(len(result["trace"]), 2)
            self.assertTrue(math.isfinite(result["final_loss"]))

    def test_four_dynamics_modes(self):
        for mode in ("baseline", "observe", "coupled", "controlled"):
            with self.subTest(mode=mode):
                with Network(self.native, (1, 2, 1), ["tanh", "identity"]) as net:
                    report = net.dynamic_step([[0.], [1.]], [[0.], [1.]],
                                              mode=mode, step=.02)
                    self.assertEqual(report["accepted"], 1)


if __name__ == "__main__":
    unittest.main()
