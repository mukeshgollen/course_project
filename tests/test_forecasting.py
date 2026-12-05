"""Tests for the forecasting package. Skipped when PyTorch is not installed."""
import math
import unittest
import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tracking.forecasting.dataset import (DT, HISTORY, FUTURE, WARMUP, episode,
                                              forecasting_config, windows)
    from tracking.forecasting.model import PSUTrajectron, VARIANTS, bhattacharyya, rotate
    from tracking.forecasting.evaluate import IDEAL, inside_level_sets, constant_acceleration_forecasts
    from tracking.forecasting.trajectron_pp.mgcvae import MultimodalGenerativeCVAE
    from tracking.forecasting.trajectron_pp.model_utils import ModeKeys


def small_batch(n=8):
    generator = torch.Generator().manual_seed(0)
    hist = torch.randn(n, HISTORY+1, 6, generator=generator) + torch.tensor([9., 14, 0, 0, 0, 0])
    scale = torch.linspace(0.1, 0.5, HISTORY+1)
    hist_cov = (scale[None, :, None, None]*torch.eye(6)).repeat(n, 1, 1, 1)
    return dict(hist=hist, hist_cov=hist_cov,
                fut_pos=hist[:, -1:, :2] + torch.randn(n, FUTURE, 2, generator=generator),
                fut_vel=torch.randn(n, FUTURE, 2, generator=generator),
                fut_cov=0.1*torch.eye(2).repeat(n, FUTURE, 1, 1))


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class ForecastingTests(unittest.TestCase):
    def test_windows_are_aligned_and_causal(self):
        length = 120
        # Encode the time index in every value.
        ramp = np.arange(length, dtype=np.float32)
        data = dict(est=np.tile(ramp[None, :, None], (1, 1, 6)),
                    true=np.tile(ramp[None, :, None], (1, 1, 6)),
                    cov=np.tile(ramp[None, :, None, None], (1, 1, 6, 6)),
                    policy=np.array(['waypoints']), dt=DT)
        w = windows(data)
        now = w['hist'][:, -1, 0]
        self.assertGreaterEqual(now.min()*DT, WARMUP)
        np.testing.assert_array_equal(w['hist'][:, :, 0], now[:, None]+np.arange(-HISTORY, 1))
        np.testing.assert_array_equal(w['hist_cov'][:, :, 0, 0], w['hist'][:, :, 0])
        np.testing.assert_array_equal(w['fut_pos'][:, :, 0], now[:, None]+np.arange(1, FUTURE+1))
        np.testing.assert_array_equal(w['fut_cov'][:, :, 0, 0], w['fut_pos'][:, :, 0])

    def test_episode_matches_simulation_shapes(self):
        est, cov, true = episode(('waypoints', 3, forecasting_config(duration=4.)))
        self.assertEqual(est.shape, (21, 6))
        self.assertEqual(cov.shape, (21, 6, 6))
        self.assertEqual(true.shape, (21, 6))
        self.assertGreater(np.linalg.eigvalsh(cov).min(), 0)

    def test_bhattacharyya_distance(self):
        zero, one = torch.zeros(2), torch.eye(2)
        self.assertAlmostEqual(bhattacharyya(zero, one, zero, one).item(), 0, places=6)
        mean = torch.tensor([2., 0])
        self.assertAlmostEqual(bhattacharyya(mean, one, zero, one).item(), 0.5, places=6)
        # Equal means, variances 1 and 4: ln((1+4)/(2*1*2)) in two dimensions.
        self.assertAlmostEqual(bhattacharyya(zero, one, zero, 4*one).item(), math.log(1.25), places=6)

    def test_rotation_preserves_geometry(self):
        batch = small_batch()
        turned = rotate(batch, torch.full((8,), math.pi/2))
        centre = torch.tensor([12., 12.])
        before, after = batch['hist'][..., :2]-centre, turned['hist'][..., :2]-centre
        torch.testing.assert_close(after[..., 0], -before[..., 1], atol=1e-5, rtol=0)
        torch.testing.assert_close(after[..., 1], before[..., 0], atol=1e-5, rtol=0)
        torch.testing.assert_close(turned['hist'][..., 3], batch['hist'][..., 2], atol=1e-5, rtol=0)
        torch.testing.assert_close(turned['hist_cov'], batch['hist_cov'], atol=1e-6, rtol=0)

    def test_history_encoder_matches_upstream(self):
        model = PSUTrajectron('psu')
        _, standard = model.inputs(small_batch()['hist'], small_batch()['hist_cov'])
        first = torch.zeros(8, dtype=torch.long)
        upstream = MultimodalGenerativeCVAE.encode_node_history(model, ModeKeys.PREDICT, standard, first)
        torch.testing.assert_close(model.encode_node_history(ModeKeys.PREDICT, standard, None), upstream)

    def test_every_variant_trains_one_step(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model = PSUTrajectron(variant)
                model.step_annealers()
                loss, _, _ = model.loss(small_batch())
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                gradients = [p.grad for p in model.registrar.parameters() if p.grad is not None]
                self.assertTrue(gradients and all(torch.isfinite(g).all() for g in gradients))

    def test_forecast_is_a_valid_world_frame_mixture(self):
        batch = small_batch()
        model = PSUTrajectron('psu')
        shift = torch.tensor([3., -2.])
        moved = batch['hist'].clone()
        moved[..., :2] += shift
        torch.manual_seed(0)
        weights, means, cov = model.forecast(batch['hist'], batch['hist_cov'])
        torch.manual_seed(0)
        _, moved_means, _ = model.forecast(moved, batch['hist_cov'])
        self.assertEqual(means.shape, (8, FUTURE, 25, 2))
        torch.testing.assert_close(weights.sum(-1), torch.ones(8, FUTURE))
        self.assertGreater(torch.linalg.eigvalsh(cov).min().item(), 0)
        torch.testing.assert_close(moved_means-means, shift.expand_as(means), atol=1e-4, rtol=0)
        # Integrated position variance cannot shrink along the horizon.
        self.assertTrue((cov[:, 1:, :, 0, 0] >= cov[:, :-1, :, 0, 0]-1e-7).all())

    def test_only_covariance_variants_read_covariance(self):
        batch = small_batch()
        for variant, uses in (('nll', False), ('input', True)):
            model = PSUTrajectron(variant)
            outputs = []
            for factor in (1., 9.):
                torch.manual_seed(0)
                outputs.append(model.forecast(batch['hist'], factor*batch['hist_cov'])[1])
            self.assertEqual(not torch.equal(*outputs), uses)

    def test_checkpoint_round_trip(self):
        import tempfile, os
        batch = small_batch()
        model = PSUTrajectron('psu')
        model.fit_normalisation(batch['hist_cov'])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'm.pt')
            torch.save(model.checkpoint(), path)
            restored = PSUTrajectron.restore(path)
        torch.manual_seed(0)
        a = model.forecast(batch['hist'], batch['hist_cov'])[1]
        torch.manual_seed(0)
        torch.testing.assert_close(restored.forecast(batch['hist'], batch['hist_cov'])[1], a)

    def test_level_sets_are_calibrated_for_a_correct_gaussian(self):
        generator = torch.Generator().manual_seed(0)
        N = 4000
        weights = torch.ones(N, 1, 1)
        means = torch.zeros(N, 1, 1, 2)
        cov = torch.tensor([[2., .5], [.5, 1.]]).repeat(N, 1, 1, 1, 1)
        truth = torch.randn(N, 1, 2, generator=generator) @ torch.linalg.cholesky(cov[0, 0, 0]).T
        inside = inside_level_sets(truth, weights, means, cov, 500, generator).float().mean((1, 2))
        np.testing.assert_allclose(inside.numpy(), IDEAL, atol=0.025)

    def test_constant_acceleration_baseline_matches_predictor(self):
        from tracking.ugv_predictor import UGVTrajectoryPredictor
        batch = small_batch(2)
        _, means, covs = next(constant_acceleration_forecasts(batch, 0.3))
        mean, cov = UGVTrajectoryPredictor(DT, FUTURE*DT, 0.3).predict(
            batch['hist'][1, -1].double().numpy(), batch['hist_cov'][1, -1].double().numpy())
        np.testing.assert_allclose(means[1, :, 0].numpy(), mean[1:, :2], atol=1e-4)
        np.testing.assert_allclose(covs[1, :, 0].numpy(), cov[1:, :2, :2], atol=1e-4)


if __name__ == '__main__':
    unittest.main()
