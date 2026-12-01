from logging import getLogger
import math
import numpy as np
import torch
logger = getLogger()

class FrequencyLoss(torch.nn.Module):
    """Frequency loss.

    Modified from: 
    `<https://github.com/EndlessSora/focal-frequency-loss/blob/master/focal_frequency_loss/focal_frequency_loss.py>`_.

    Args:
        loss_gamma (float): the exponent to control the sharpness of the frequency distance. Defaults to 1.
        matrix_gamma (float): the scaling factor of the spectrum weight matrix for flexibility. Defaults to 1.
        patch_factor (int): the factor to crop image patches for patch-based frequency loss. Defaults to 1.
        ave_spectrum (bool): whether to use minibatch average spectrum. Defaults to False.
        with_matrix (bool): whether to use the spectrum weight matrix. Defaults to False.
        log_matrix (bool): whether to adjust the spectrum weight matrix by logarithm. Defaults to False.
        batch_matrix (bool): whether to calculate the spectrum weight matrix using batch-based statistics. Defaults to False.
    """

    def __init__(self,
                 loss_gamma=1.,
                 matrix_gamma=1.,
                 patch_factor=1,
                 ave_spectrum=False,
                 with_matrix=False,
                 log_matrix=False,
                 batch_matrix=False):
        super(FrequencyLoss, self).__init__()
        self.loss_gamma = loss_gamma
        self.matrix_gamma = matrix_gamma
        self.patch_factor = patch_factor
        self.ave_spectrum = ave_spectrum
        self.with_matrix = with_matrix
        self.log_matrix = log_matrix
        self.batch_matrix = batch_matrix

    def tensor2freq(self, x):
        # crop image patches
        patch_factor = self.patch_factor
        _, _, h, w = x.shape
        assert h % patch_factor == 0 and w % patch_factor == 0, (
            'Patch factor should be divisible by image height and width')
        patch_list = []
        patch_h = h // patch_factor
        patch_w = w // patch_factor
        for i in range(patch_factor):
            for j in range(patch_factor):
                patch_list.append(x[:, :, i * patch_h:(i + 1) * patch_h, j * patch_w:(j + 1) * patch_w])

        # stack to patch tensor
        y = torch.stack(patch_list, 1).float()  # NxPxCxHxW

        # perform 2D FFT (real-to-complex, orthonormalization)
        freq = torch.fft.fft2(y, norm='ortho')
        # shift low frequency to the center
        freq = torch.fft.fftshift(freq, dim=(-2, -1))
        # stack the real and imaginary parts along the last dimension
        freq = torch.stack([freq.real, freq.imag], -1)
        return freq

    def loss_formulation(self, recon_freq, real_freq, matrix=None):
        # frequency distance using (squared) Euclidean distance
        tmp = (recon_freq - real_freq) ** 2

        #  Real and Imag components of the loss function
        loss = torch.sqrt(tmp[..., 0] + tmp[..., 1] + 1e-12) ** self.loss_gamma
        if self.with_matrix:
            # spectrum weight matrix
            if matrix is not None:
                # if the matrix is predefined
                weight_matrix = matrix.detach()
            else:
                # if the matrix is calculated online: continuous, dynamic, based on current Euclidean distance
                matrix_tmp = (recon_freq - real_freq) ** 2
                matrix_tmp = torch.sqrt(matrix_tmp[..., 0] + matrix_tmp[..., 1]) ** self.matrix_gamma

                # whether to adjust the spectrum weight matrix by logarithm
                if self.log_matrix:
                    matrix_tmp = torch.log(matrix_tmp + 1.0)

                # whether to calculate the spectrum weight matrix using batch-based statistics
                if self.batch_matrix:
                    matrix_tmp = matrix_tmp / matrix_tmp.max()
                else:
                    matrix_tmp = matrix_tmp / matrix_tmp.max(-1).values.max(-1).values[:, :, :, None, None]

                matrix_tmp[torch.isnan(matrix_tmp)] = 0.0
                matrix_tmp = torch.clamp(matrix_tmp, min=0.0, max=1.0)
                weight_matrix = matrix_tmp.clone().detach()

            assert weight_matrix.min().item() >= 0 and weight_matrix.max().item() <= 1, (
                'The values of spectrum weight matrix should be in the range [0, 1], '
                'but got Min: %.10f Max: %.10f' % (weight_matrix.min().item(), weight_matrix.max().item()))
            # dynamic spectrum weighting (Hadamard product)
            loss = weight_matrix * loss
        return loss

    def forward(self, pred, target, matrix=None, **kwargs):
        """Forward function to calculate frequency loss.

        Args:
            pred (torch.Tensor): Predicted tensor with shape (N, C, H, W).
            target (torch.Tensor): Target tensor with shape (N, C, H, W).
            matrix (torch.Tensor, optional): Element-wise spectrum weight matrix.
                Defaults to None.
        """
        pred_freq = self.tensor2freq(pred)
        target_freq = self.tensor2freq(target)

        # whether to use minibatch average spectrum
        if self.ave_spectrum:
            pred_freq = torch.mean(pred_freq, 0, keepdim=True)
            target_freq = torch.mean(target_freq, 0, keepdim=True)

        # calculate frequency loss
        return self.loss_formulation(pred_freq, target_freq, matrix)

def radial_mask(height, width, name, r1, r2=None):
    """ Centred bool mask [H, W], 1 = kept. Radii are ratios of the half size
    (same convention as MFM data/frequency_filter.py): 0 = DC, 1 = Nyquist
    along an axis, sqrt(2) = spectrum corner; r2 = None means infinity. """
    yy = (torch.arange(height, dtype=torch.float32) - height // 2) / max(height // 2, 1)
    xx = (torch.arange(width, dtype=torch.float32) - width // 2) / max(width // 2, 1)
    r = torch.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2)
    r2 = math.inf if r2 is None else r2
    if name == 'lowpass':
        keep = r < r1
    elif name == 'highpass':
        keep = r >= r1
    elif name == 'bandpass':
        keep = (r >= r1) & (r < r2)
    elif name == 'bandstop':
        keep = (r < r1) | (r >= r2)
    else:
        raise ValueError(name)
    return keep


class MFMMaskGenerator:
    """ MFM default: random low-pass or high-pass filter with a fixed circular
    cutoff. `mask_radius1` / `mask_radius2` are ratios of the half size; the
    band [r1, r2) is removed by the low-pass and kept by the high-pass
    (r2 = None: everything above r1). """

    needs_image = False

    def __init__(self, input_size=224, mask_radius1=0.15, mask_radius2=None, sample_ratio=0.5):
        assert mask_radius1 > 0 and (mask_radius2 is None or mask_radius2 > mask_radius1), \
            f'need 0 < mask_radius1 < mask_radius2, got {mask_radius1}, {mask_radius2}'
        self.input_size = input_size
        self.sample_ratio = sample_ratio
        # low-pass: keep the centre, i.e. remove the band [r1, r2)
        self.mask = radial_mask(input_size, input_size, 'bandstop', mask_radius1, mask_radius2)

    def __call__(self, img=None):
        if torch.rand(1).item() < self.sample_ratio:
            return self.mask.clone()  # low-pass
        return ~self.mask  # high-pass


class LowPassMaskGenerator:
    """ MFM low-pass / high-pass filter with a random circular cutoff: the
    radius is drawn uniformly from [radius_min, radius_max] for every image.
    Radii are ratios of the half size (1.0 = Nyquist). """

    needs_image = False

    def __init__(self, input_size=224, radius_min=0.15, radius_max=None, sample_ratio=0.5):
        self.input_size = input_size
        self.sample_ratio = sample_ratio
        # default upper bound: Nyquist (largest circle inside the spectrum)
        self.radius_min = float(radius_min)
        self.radius_max = 1.0 if radius_max is None else float(radius_max)
        assert 0 <= self.radius_min <= self.radius_max, \
            f'invalid cutoff range [{self.radius_min}, {self.radius_max}]'

    def __call__(self, img=None):
        name = 'lowpass' if torch.rand(1).item() < self.sample_ratio else 'highpass'
        r = torch.empty(1).uniform_(self.radius_min, self.radius_max).item()
        return radial_mask(self.input_size, self.input_size, name, r1=r)


class FrequencyUSFM:
    """ USFM band-stop: remove random annuli until the kept area < kept_area """

    needs_image = False

    def __init__(self, input_size=224, center_protect=3, base_bw=4,
                 increase_factor=0.5, max_increase=16, kept_area=0.65):
        self.input_size = input_size
        self.kept_area = kept_area
        n = input_size
        c = n // 2
        yy, xx = np.ogrid[:n, :n]
        dist = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)

        f_mask_group = []
        start, end, bw = c - center_protect, c + center_protect, base_bw
        while start >= 0:
            r = end - c
            rap = np.ones((n, n), dtype=np.float32)
            rap[(dist >= r - bw) & (dist <= r)] = 0.0  # stop annulus [r-bw, r]
            f_mask_group.append(torch.from_numpy(rap))
            start, end = c - bw, c + bw
            bw = bw + min(int(bw * increase_factor), max_increase)

        rap_mask = [(f_mask_group[i + 1] - f_mask_group[i] + 1).clamp(0, 1)
                    for i in range(len(f_mask_group) - 1)]
        self.f_mask_group = torch.stack(rap_mask, dim=0).bool()

    def __call__(self, img=None):
        m = torch.ones_like(self.f_mask_group[0])
        for i in torch.randperm(len(self.f_mask_group)).tolist():
            m &= self.f_mask_group[i]
            if m.float().mean() < self.kept_area:
                break
        return m

class FreqMaskBag:
    """ Bag of mask generators: each call draws one generator (with `weights`,
    uniform by default) and returns its mask. """

    def __init__(self, generators, names, weights=None):
        assert len(generators) > 0
        self.generators = generators
        self.names = names
        w = torch.ones(len(generators)) if weights is None else torch.as_tensor(weights, dtype=torch.float)
        assert len(w) == len(generators) and (w >= 0).all() and w.sum() > 0, \
            f'freq_mask.weights must be {len(generators)} non-negative values, got {weights}'
        self.weights = w / w.sum()

    def __len__(self):
        return len(self.generators)

    def sample(self):
        """ Index of the generator to use for the next image """
        if len(self.generators) == 1:
            return 0
        return torch.multinomial(self.weights, 1).item()

    def __call__(self, img=None):
        """ [H, W] bool mask in the centred spectrum, 1 = kept. `img` is only
        used by data-adaptive generators (folk) """
        gen = self.generators[self.sample()]
        return gen(img) if gen.needs_image else gen()

    def __repr__(self):
        parts = ', '.join(f'{n}: {w:.2f}' for n, w in zip(self.names, self.weights.tolist()))
        return f'{type(self).__name__}({parts})'


def make_freq_mask_generator(cfg, crop_size):
    """ Build a FreqMaskBag from the `freq_mask` config section, or None if
    disabled. `name` is one generator name or a list of them; `weights`
    (optional, same length) sets the probability of drawing each one. """
    cfg = cfg or {}
    if not cfg.get('enable', False):
        return None
    names = cfg.get('name', 'default')
    names = list(names) if isinstance(names, (list, tuple)) else [names]
    bag = FreqMaskBag([get_mask(n, crop_size, cfg) for n in names], names,
                      cfg.get('weights', None))
    logger.info(f'frequency masking enabled: {bag}')
    return bag


def get_mask(name, crop_size, cfg):
    if name == 'default':
        gen = MFMMaskGenerator(
            input_size=crop_size,
            mask_radius1=cfg.get('mask_radius1', 0.15),
            mask_radius2=cfg.get('mask_radius2', None),
            sample_ratio=cfg.get('sample_ratio', 0.5))
    elif name.lower() == 'lf':
        lf = cfg.get('lf', None) or {}
        gen = LowPassMaskGenerator(
            input_size=crop_size,
            radius_min=lf.get('radius_min', 0.15),
            radius_max=lf.get('radius_max', None),
            sample_ratio=cfg.get('sample_ratio', 0.5))
    elif name.lower() == 'usfm':
        usfm = cfg.get('usfm', None) or {}
        gen = FrequencyUSFM(
            input_size=crop_size,
            center_protect=usfm.get('center_protect', 3),
            base_bw=usfm.get('base_bw', 4),
            increase_factor=usfm.get('increase_factor', 0.5),
            max_increase=usfm.get('max_increase', 16),
            kept_area=usfm.get('kept_area', 0.65))
    else:
        raise ValueError(f'unknown freq_mask.name: {name}')
    return gen


def resample_freq_mask(mask, out_hw):
    """ Resample a centred [h, w] mask onto a centred grid of size out_hw.

    Frequencies are matched in units of each grid's Nyquist frequency, so a
    mask built for the crop size removes the same relative band of a larger
    (full-resolution) image.
    """
    mask = torch.as_tensor(mask)

    def index(n_out, n_src):
        nu = (torch.arange(n_out) - n_out // 2) / (n_out / 2)
        idx = torch.round(nu * (n_src / 2)).long() + n_src // 2
        return idx.clamp(0, n_src - 1)

    return mask[index(out_hw[0], mask.shape[0])][:, index(out_hw[1], mask.shape[1])]


@torch.no_grad()
def filter_image(x, mask):
    """ Filter one [C, H, W] image with a centred [H, W] mask, 1 = kept.
    An image with values above 1 is first rescaled to [0, 1] per channel
    (each channel divided by its own maximum); the input is not modified. """
    if x.max() > 1:
        x = x / x.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    x_freq = torch.fft.fftshift(torch.fft.fft2(x.float()), dim=(-2, -1))
    x_freq = x_freq * mask.to(x_freq.real.dtype)
    x = torch.fft.ifft2(torch.fft.ifftshift(x_freq, dim=(-2, -1))).real
    return x
