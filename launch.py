import mujoco
import mujoco.viewer
import numpy as np
from robot_descriptions import so_arm101_mj_description

if __name__ == "__main__":
    path = so_arm101_mj_description.MJCF_PATH    
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    
    data.qpos[:] = 0.0
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            j = 0.5
            for i in range(1, model.nu):
                data.ctrl[i] = 1.57 * j
                j *= -1

            mujoco.mj_step(model, data)
            viewer.sync()
