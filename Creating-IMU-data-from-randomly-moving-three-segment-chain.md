1. Define a system using a xml file. The system should be a three segment kinematic with double hinge joints. Make sure to include links / bodies for where you imagine the IMUs (acc + gyro) to be placed. Also, let's skip the 6 DoF global joint for now, and assume that the chain is fixed in space and only the hinge joints rotate randomly. You may check out the `io/examples` for some examples xmls. Then, load the system using `x_xy.io.load_sys_from_xml`.

2. Use the `x_xy.algorithms.random_angle_over_time` function to create a trajectory of generalized coordinates vector `q`.

3. Use `x_xy.forward_kinematics_transforms` to compute the trajectory of maximal coordinates / link transforms `x`. Make sure to use `jax.jit` for the `forward_kinematics_transforms` function. How large is the speedup? Make sure to vectorize across time (using `jax.vmap`) instead of a for-loop. How large is the speedup?

4. Use `render.py` and `x` to create an animation.

5. Use `sensors.py` and `x` to create the associated IMU measurements that would be measure of IMUs if they were rigidly attached to the link frames. Use the links / bodies you specifically defined for that cause. You can find their index in the `x` Transform using the method `sys.name_to_idx` which maps body names to associated indices.

Compare the IMU measurements to the animation. Do the measurements make sense?
Post your result here! :)