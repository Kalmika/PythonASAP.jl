"""Julia ASAP bridge: learn and apply a sparse correlated-noise covariance.

ASAP factorizes the empirical covariance of a stack of frames as
C ≈ inv(Kᵀ·K) with K = P·R (P a permutation, R a sparse triangular factor), so that:
    C·x   = K⁻¹·(K⁻ᵀ·x)
    C⁻¹·x = Kᵀ·(K·x)

This module encapsulates every juliacall interaction with the ASAP /
PythonASAP packages so that the rest of the codebase only manipulates
numpy arrays.
"""

import numpy as np
from juliacall import Main as jl

# Default learning parameters (see notebook/inverse_problem_plot.ipynb)
DEFAULT_STRUCTURE = "RowWiseLower"
DEFAULT_SCAN = "multiscale"
DEFAULT_N_COEFS = 7 #To be optimized automated

#TODO: Lancer Julia en multi-theard -> Regarder comment faire

def _load_julia_modules():
    jl.seval("using ASAP")
    jl.seval("using PythonASAP")

# Should be not used and be done in Julia
def _as_julia_frame(array):
    """ASAP requires 1-based contiguous linear indexing: Fortran-ordered Float64."""
    return np.asfortranarray(array, dtype=np.float64)


class AsapCovarianceModel:
    """A covariance model learned by ASAP, held as its sparse factor K.

    The factor is learned once from a stack of frames (`learn`) and then
    applied frame by frame through `apply_covariance` / `apply_precision`.
    """

    def __init__(self, factor, frame_shape):
        self._K = factor
        self._Kt = jl.adjoint(factor)
        self.frame_shape = tuple(frame_shape)

    @classmethod
    def learn(cls, frames, valid_pixel_mask, n_coefs=DEFAULT_N_COEFS,
              scan=DEFAULT_SCAN, center=None, structure=DEFAULT_STRUCTURE):
        """Learns the sparse covariance factor from a stack of frames.

        Args:
            frames (np.ndarray): (H, W, n_frames) data stack.
            valid_pixel_mask (np.ndarray): (H, W) boolean mask of valid pixels.
            n_coefs (int): maximum number of non-zeros per row of the factor.
            scan (str): pixel ordering strategy (e.g. "multiscale").
            center (tuple, optional): (i, j) scan origin; defaults to the frame center.
            structure (str): sparse structure type (e.g. "RowWiseLower").

        Returns:
            AsapCovarianceModel: the learned model.
        """
        if frames.ndim != 3:
            raise ValueError("frames must be a 3D array (H, W, n_frames).")
        if valid_pixel_mask.shape != frames.shape[:2]:
            raise ValueError("valid_pixel_mask must match the frame shape (H, W).")

        _load_julia_modules()
        frames_f = _as_julia_frame(frames) # FIX ME (try np.float32)
        mask_f = np.asfortranarray(valid_pixel_mask) # FIX ME
        if center is None:
            center = (frames.shape[0] // 2, frames.shape[1] // 2)

        # 1. Sparse structure: ≤ n_coefs non-zeros/row, scan starting from `center`
        sparse_structure = jl.PythonASAP.build(
            structure, mask_f, scan, int(n_coefs),
            jl.CartesianIndex(tuple(int(c) for c in center)), # Check if center are in right order
        )
        # Concentrer les opération de colonne/ligne en Julia/ASAP plutot que python

        # 2. Empirical covariance of the frames (never materialized).
        # Build the per-frame views through a Julia function taking the array as an
        # argument: avoids creating a global in Main (which PythonCall refuses to
        # create in a fresh process, only to reassign if it already exists).
        frame_views = jl.seval("f -> [view(f, :, :, i) for i in axes(f, 3)]")(frames_f) # SLOW
        # ASAP qui doit faire la copie
        sample_cov = jl.ASAP.SampleCovariance(jl.ASAP.FrameSet(frame_views, mask_f))
        # frames python ordre non changé + ajouter où est la dim temporel -> ASAP

        # 3. Learning: mdl = inv(Kᵀ·K) ≈ cov
        model = jl.PythonASAP.learn(jl.PythonASAP.inv_Rt_R(sparse_structure), sample_cov)
        factor = jl.inv(jl.ASAP.cholesky_factor(model))

        return cls(factor, frames.shape[:2])

    def apply_covariance(self, frame):
        """C·x = K⁻¹·(K⁻ᵀ·x) on a single (H, W) frame."""
        x = _as_julia_frame(frame) # 
        return np.array(jl.ASAP.ldiv(self._K, jl.ASAP.ldiv(self._Kt, x)))

    def apply_precision(self, frame):
        """C⁻¹·x = Kᵀ·(K·x) on a single (H, W) frame."""
        x = _as_julia_frame(frame)
        return np.array(jl.ASAP.lmul(self._Kt, jl.ASAP.lmul(self._K, x)))

    # TODO: 
    def apply_K(self, frame):
        x = _as_julia_frame(frame)
        return np.array(jl.ASAP.lmul(self._K, x))

    # TODO: 
    def apply_Kt(self, frame):
        x = _as_julia_frame(frame)
        return np.array(jl.ASAP.lmul(self._Kt, x))

    def sample(self, rng=None):
        """Draws one realisation ~ N(0, C) as K⁻¹·ε with ε ~ N(0, I)."""
        rng = np.random.default_rng() if rng is None else rng
        epsilon = _as_julia_frame(rng.standard_normal(self.frame_shape))
        return np.array(jl.ASAP.ldiv(self._K, epsilon))
