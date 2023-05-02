```python
import x_xy


three_seg_seg2 = r"""
<x_xy model="three_seg_seg2">
    <options gravity="0 0 9.81" dt="0.01"/>
    <worldbody>
        <body name="seg2" joint="free">
            <body name="seg1" joint="rr">
                <body name="imu1" joint="frozen"/>
            </body>
            <body name="seg3" joint="rr">
                <body name="imu2" joint="frozen"/>
            </body>
        </body>
    </worldbody>
</x_xy>
"""


def _rr_transform(q, params):
    q = jnp.squeeze(q)
    axis = params
    rot = x_xy.maths.quat_rot_axis(axis, q)
    return x_xy.base.Transform.create(rot=rot)


rr_joint = x_xy.algorithms.JointModel(
    _rr_transform, rcmg_draw_fn=x_xy.algorithms.jcalc._draw_rxyz
)
x_xy.algorithms.register_new_joint_type("rr", rr_joint, 1)

# by default `joint_params` gets initialized to zeros
# so replace with desired joint axes during setup of the
# system

@jax.vmap
def draw_random_joint_axis(key):
    J = jax.random.uniform(key, (3,), minval=-1.0, maxval=1.0)
    Jnorm = jax.numpy.linalg.norm(J)
    return J / Jnorm

def setup_fn(key, sys: x_xy.base.System) -> x_xy.base.System:

    def replace_params(joint_params, new_params, name: str):
        i = sys.name_to_idx(name)
        return joint_params.at[i].set(new_params)

    # randomize joint axes
    joint_axes = draw_random_joint_axis(jax.random.split(key))
    joint_params = sys.links.joint_params
    joint_params = replace_params(joint_params, joint_axes[0], "seg1")
    joint_params = replace_params(joint_params, joint_axes[1], "seg3")

    return sys.replace(
        links=sys.links.replace(joint_params=joint_params)
    )

```