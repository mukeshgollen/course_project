"""Trajectron++ for one agent, optionally given the propagated state uncertainty.

The network is the authors' Trajectron++ CVAE (vendored in `trajectron_pp/`),
configured as in their pedestrian setup but with edges and maps switched off.
The two additions of Ivanovic et al. (arXiv:2110.03267) are implemented here:

1. covariance features appended to every history state (variants `input`, `psu`);
2. a Bhattacharyya-distance term between the predicted mixture and
   N(true future position, estimator covariance) (variant `psu`).

Their released PSU-TF repository holds no code, so the choice of covariance
features and the unit weight of the distance term are ours.
"""
from types import SimpleNamespace
import warnings
import torch
from tracking.forecasting.dataset import DT, HISTORY, FUTURE
from tracking.forecasting.trajectron_pp.mgcvae import MultimodalGenerativeCVAE
from tracking.forecasting.trajectron_pp.model_registrar import ModelRegistrar
from tracking.forecasting.trajectron_pp.model_utils import ModeKeys, mutual_inf_mc

# Upstream's GMM2D predates PyTorch's argument-validation convention.
warnings.filterwarnings('ignore', message='.*GMM2D.*arg_constraints')

NODE = 'UGV'
# name: (covariance in the input, distance term in the loss)
VARIANTS = dict(nll=(False, False),     # Trajectron++
                input=(True, False),    # covariance as input only
                psu=(True, True))       # covariance as input and distance term
# Position/velocity/acceleration scales of the authors' pedestrian setup.
SCALE = (3.0, 3.0, 2.0, 2.0, 1.0, 1.0)
VELOCITY_SCALE = 2.0
WORLD_CENTRE = (12.0, 12.0)
COVARIANCE_FEATURES = 9


def hyperparameters(use_covariance):
    """Authors' `eth_vel` pedestrian settings; deviations are marked."""
    state = dict(position=['x', 'y'], velocity=['x', 'y'], acceleration=['x', 'y'])
    if use_covariance:
        state['uncertainty'] = [str(i) for i in range(COVARIANCE_FEATURES)]
    return dict(
        kl_min=0.07, kl_weight=100.0, kl_weight_start=0, kl_crossover=400,
        kl_sigmoid_divisor=4, k=1, k_eval=25,
        rnn_kwargs=dict(dropout_keep_prob=0.75), MLP_dropout_keep_prob=0.9,
        enc_rnn_dim_history=32, enc_rnn_dim_future=32, dec_rnn_dim=128,
        q_z_xy_MLP_dims=None, p_z_x_MLP_dims=32, GMM_components=1,
        log_p_yt_xz_max=6, N=1, K=25, tau_init=2.0, tau_final=0.05,
        tau_decay_rate=0.997, use_z_logit_clipping=True, z_logit_clip_start=0.05,
        z_logit_clip_final=5.0, z_logit_clip_crossover=300, z_logit_clip_divisor=5,
        log_histograms=False,
        # Deviations: our window lengths, one agent, no map, and a position
        # distribution (needed to compare with the estimator covariance).
        minimum_history_length=HISTORY, maximum_history_length=HISTORY,
        prediction_horizon=FUTURE, incl_robot_node=False, edge_encoding=False,
        use_map_encoding=False,
        state={NODE: state}, pred_state={NODE: dict(velocity=['x', 'y'])},
        dynamic={NODE: dict(name='SingleIntegrator', distribution=True, limits={})})


def covariance_features(cov):
    """[..., 6, 6] -> [..., 9]: log std of x and y, and their correlation, for p, v, a."""
    features = []
    for i in (0, 2, 4):
        var_x = cov[..., i, i].clamp_min(1e-12)
        var_y = cov[..., i+1, i+1].clamp_min(1e-12)
        features += [0.5*var_x.log(), 0.5*var_y.log(),
                     cov[..., i, i+1]/(var_x*var_y).sqrt()]
    return torch.stack(features, dim=-1)


def rotate(batch, angle):
    """Rotate each window by `angle` about the world centre (data augmentation)."""
    c, s = angle.cos(), angle.sin()
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    blocks = torch.block_diag(torch.ones(2, 2), torch.ones(2, 2), torch.ones(2, 2)).to(angle) > 0
    R6 = torch.zeros(len(angle), 6, 6).to(angle)
    R6[:, blocks] = R.reshape(len(angle), 4).repeat(1, 3)
    centre = angle.new_tensor(WORLD_CENTRE)
    shift = torch.cat([centre, centre.new_zeros(4)])
    out = dict(batch)
    out['hist'] = torch.einsum('nij,ntj->nti', R6, batch['hist']-shift) + shift
    out['hist_cov'] = torch.einsum('nij,ntjk,nlk->ntil', R6, batch['hist_cov'], R6)
    if 'fut_pos' in batch:
        out['fut_pos'] = torch.einsum('nij,ntj->nti', R, batch['fut_pos']-centre) + centre
        out['fut_vel'] = torch.einsum('nij,ntj->nti', R, batch['fut_vel'])
        out['fut_cov'] = torch.einsum('nij,ntjk,nlk->ntil', R, batch['fut_cov'], R)
    return out


def bhattacharyya(mean_p, cov_p, mean_q, cov_q):
    """Closed-form Bhattacharyya distance between 2D Gaussians (broadcasting)."""
    def determinant(m):
        return (m[..., 0, 0]*m[..., 1, 1] - m[..., 0, 1]*m[..., 1, 0]).clamp_min(1e-16)
    average = 0.5*(cov_p + cov_q)
    d = mean_p - mean_q
    det = determinant(average)
    mahalanobis = (average[..., 1, 1]*d[..., 0]**2 + average[..., 0, 0]*d[..., 1]**2
                   - (average[..., 0, 1]+average[..., 1, 0])*d[..., 0]*d[..., 1]) / det
    return (mahalanobis/8 + 0.5*det.log()
            - 0.25*(determinant(cov_p).log() + determinant(cov_q).log()))


class PSUTrajectron(MultimodalGenerativeCVAE):
    """Authors' CVAE with the uncertainty-aware training loss and a direct interface."""

    def __init__(self, variant='input', device='cpu'):
        self.variant = variant
        self.use_covariance, self.use_distance = VARIANTS[variant]
        env = SimpleNamespace(robot_type=None, scenes=[SimpleNamespace(dt=DT)])
        self.registrar = ModelRegistrar(None, device)
        super().__init__(env, NODE, self.registrar, hyperparameters(self.use_covariance),
                         device, edge_types=[])
        self.set_annealing_params()
        self.feature_mean = torch.zeros(COVARIANCE_FEATURES, device=device)
        self.feature_std = torch.ones(COVARIANCE_FEATURES, device=device)

    def fit_normalisation(self, hist_cov):
        """Set covariance-feature statistics from training data."""
        features = covariance_features(hist_cov).reshape(-1, COVARIANCE_FEATURES)
        self.feature_mean = features.mean(0).to(self.device)
        std = features.std(0)
        self.feature_std = torch.where(std > 1e-4, std, torch.ones_like(std)).to(self.device)

    def encode_node_history(self, mode, node_hist, first_history_indices):
        """Same result as upstream for full-length histories, without a Python loop."""
        outputs, _ = self.node_modules[NODE + '/node_history_encoder'](node_hist)
        keep = self.hyperparams['rnn_kwargs']['dropout_keep_prob']
        return torch.nn.functional.dropout(outputs, p=1.-keep,
                                           training=mode == ModeKeys.TRAIN)[:, -1]

    def inputs(self, hist, hist_cov):
        """Return world-frame inputs and their standardised version.

        Positions are standardised relative to the current estimate.
        """
        reference = torch.zeros_like(hist[:, -1:])
        reference[..., :2] = hist[:, -1:, :2]
        raw, standard = hist, (hist - reference)/hist.new_tensor(SCALE)
        if self.use_covariance:
            features = covariance_features(hist_cov)
            raw = torch.cat([raw, features], -1)
            standard = torch.cat([standard, (features-self.feature_mean)/self.feature_std], -1)
        return raw, standard

    def encode(self, mode, hist, hist_cov, fut_vel=None):
        raw, standard = self.inputs(hist, hist_cov)
        labels = None if fut_vel is None else fut_vel/VELOCITY_SCALE
        x, _, y_e, _, _, present = self.obtain_encoded_tensors(
            mode=mode, inputs=raw, inputs_st=standard, labels=labels, labels_st=labels,
            first_history_indices=None, neighbors=None, neighbors_edge_value=None,
            robot=None, map=None)
        return x, y_e, present

    def loss(self, batch):
        """Negative training objective and its two data terms."""
        mode = ModeKeys.TRAIN
        x, y_e, present = self.encode(mode, batch['hist'], batch['hist_cov'], batch['fut_vel'])
        z, kl = self.encoder(mode, x, y_e)
        mixture = self.p_y_xz(mode, x, None, None, present, z, FUTURE,
                              self.hyperparams['k'], num_components=self.hyperparams['K'])
        log_p = mixture.log_prob(batch['fut_pos']).clamp(max=self.hyperparams['log_p_yt_xz_max'])
        log_likelihood = log_p.sum(-1).mean()
        distance = bhattacharyya(mixture.mus, mixture.get_covariance_matrix(),
                                 batch['fut_pos'][None, :, :, None],
                                 batch['fut_cov'][None, :, :, None])
        distance = (mixture.log_pis.exp()*distance).sum(-1).sum(-1).mean()
        objective = -self.kl_weight*kl + mutual_inf_mc(self.latent.p_dist) + log_likelihood
        if self.use_distance:
            objective = objective - distance
        return -objective, log_likelihood.detach(), distance.detach()

    @torch.no_grad()
    def forecast(self, hist, hist_cov):
        """World-frame position mixture for each window.

        Returns weights [N, FUTURE, 25], means [N, FUTURE, 25, 2] and
        covariances [N, FUTURE, 25, 2, 2], at times DT ... FUTURE*DT.
        """
        mode = ModeKeys.PREDICT
        x, _, present = self.encode(mode, hist, hist_cov)
        self.latent.p_dist = self.p_z_x(mode, x)
        z, samples, components = self.latent.sample_p(1, mode, full_dist=True)
        mixture, _ = self.p_y_xz(mode, x, None, None, present, z, FUTURE, samples, components)
        return mixture.log_pis[0].exp(), mixture.mus[0], mixture.get_covariance_matrix()[0]

    def checkpoint(self):
        return dict(variant=self.variant, weights=self.registrar.model_dict.state_dict(),
                    feature_mean=self.feature_mean.cpu(), feature_std=self.feature_std.cpu())

    @classmethod
    def restore(cls, path, device='cpu'):
        saved = torch.load(path, map_location=device, weights_only=True)
        model = cls(saved['variant'], device)
        model.registrar.model_dict.load_state_dict(saved['weights'])
        model.feature_mean = saved['feature_mean'].to(device)
        model.feature_std = saved['feature_std'].to(device)
        return model
