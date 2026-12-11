"""Render in-plane rotations of Omniglot observations for the pinned Monty adapter."""

import numpy as np
from scipy.ndimage import rotate
from scipy.special import cosdg, sindg


def _about_center(points, center, angle):
    # Coordinates are (column, row), with row increasing down the page.
    c, s = cosdg(angle), sindg(angle)
    return (points - center) @ np.array([[c, -s], [s, c]]) + center


def rotate_input(image, locations, angle, patch_size):
    """Apply the same counterclockwise rotation to a white-background raster and path.

    Locations are the original continuous stroke points retained by upright training.
    """
    angle = float(angle) % 360
    if not np.isfinite(angle):
        raise ValueError("rotation angle must be finite")
    if angle == 0:
        return image, locations

    height, width = image.shape
    diagonal = np.hypot(height, width)
    border = int(np.ceil((diagonal - min(height, width)) / 2)) + patch_size
    padded = np.pad(image, border, constant_values=True)
    # scipy defaults to its input dtype. Supply float before interpolation,
    # then classify the interpolated pixels once. False denotes ink.
    sampled = rotate(padded.astype(np.float32), angle, reshape=False, order=1,
                     mode="constant", cval=1.0, prefilter=False)
    center = (np.array(padded.shape[::-1]) - 1) / 2
    return sampled >= 0.5, _about_center(locations + border, center, angle)


def install_rotation_input():
    """Use the repaired renderer in this process. Call before building an experiment."""
    from tbp.monty.frameworks.environments.two_d_data import OmniglotEnvironment

    if getattr(OmniglotEnvironment, "_rotation_input_installed", False):
        return
    upright_loader = OmniglotEnvironment.load_new_character_data

    def load_new_character_data(self):
        # The pinned loader also selects valid training points and sets max_steps.
        # Always start with this same subset, including its order and duplicates.
        angle = self.current_rotation_angle
        self.current_rotation_angle = 0.0
        try:
            image, locations = upright_loader(self)
        finally:
            self.current_rotation_angle = angle
        return rotate_input(image, locations, angle, self.patch_size)

    OmniglotEnvironment.load_new_character_data = load_new_character_data
    OmniglotEnvironment._rotation_input_installed = True
