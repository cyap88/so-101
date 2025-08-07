import mujoco
import mujoco.viewer
import numpy as np
from robot_descriptions import so_arm101_mj_description

# Sourced from 
# - https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/tutorial.ipynb#scrollTo=4z-7KN_fFme- 
# - https://www.youtube.com/watch?v=ieOY0dR44iE
# - https://mujoco.readthedocs.io/en/stable/python.html
# - https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.xml

if __name__ == "__main__":

    #mjcf path to xml file changed to the xml from TheRobotStudio's SO-101 
    path = so_arm101_mj_description.MJCF_PATH    

    #edited xml file to include ctrl_range in each actuator part
    # path = "/home/cyap88/.cache/robot_descriptions/SO-ARM100/Simulation/SO101/so101_new_calib (Copy).xml"
    
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)

    #reset poses of all the parts
    data.qpos[:] = 0.0
    mujoco.mj_forward(model, data)

    num_actuators = model.nu
    freq = 0.5 
    amp = 0.3

    #array of phase offsets for each actuator joint
    # phase = 2*np.pi*np.random.rand(num_actuators)
    phase = np.linspace(0, 2*np.pi, num_actuators, endpoint=False)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        
        while viewer.is_running():
            #array of desired angles each actuator will try to reach
            target = amp * np.sin(phase + 2*np.pi*freq*data.time)

            for i in range(1, num_actuators - 2):

                lo, hi = model.actuator_ctrlrange[i]
                data.ctrl[i] = float(np.clip(target[i], lo, hi))
            
            mujoco.mj_step(model, data)
            viewer.sync() #actually syncs changes to the gui

