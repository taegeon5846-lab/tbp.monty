"""Use one XY plane for the Omniglot motor trajectory and the camera patch."""

from functools import lru_cache, wraps

import numpy as np
import quaternion as qt
from scipy.spatial.transform import Rotation

from tbp.monty.frameworks.environments.embodied_data import OmniglotEnvironmentInterface
from tbp.monty.frameworks.environments.two_d_data import OmniglotEnvironment
from tbp.monty.frameworks.utils.transform_utils import scipy_to_numpy_quat


@lru_cache(maxsize=1)
def install_sensor_frame():
    """Install the planar sensor and its pose labels for this Python process."""
    original_get_state = OmniglotEnvironment.get_state
    original_change_object = OmniglotEnvironmentInterface.change_object_by_idx
    identity = qt.quaternion(1, 0, 0, 0)

    @wraps(original_get_state)
    def get_state(env):
        state = original_get_state(env)
        agent = state["agent_id_0"]
        agent.rotation = identity
        for sensor in agent.sensors.values():
            x, y, z = sensor.position
            # DepthTo3DLocations uses positive camera Y toward the image top.
            sensor.position = np.array([x, -y, z])
            sensor.rotation = identity
        return state

    @wraps(original_change_object)
    def change_object(interface, idx):
        original_change_object(interface, idx)
        angle = float(interface.env.current_rotation_angle)
        # A counterclockwise image rotation is a positive world Z rotation.
        quat_xyzw = Rotation.from_euler("z", angle, degrees=True).as_quat()
        interface.primary_target.update(
            rotation=scipy_to_numpy_quat(quat_xyzw),
            euler_rotation=np.array([0.0, 0.0, angle]),
            quat_rotation=quat_xyzw,
        )

    OmniglotEnvironment.get_state = get_state
    OmniglotEnvironmentInterface.change_object_by_idx = change_object
