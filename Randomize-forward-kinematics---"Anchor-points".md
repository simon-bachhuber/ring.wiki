```python

import x_xy

# `seg2` as anchor
three_seg_seg2 = r"""
<x_xy model="seg2">
    <options gravity="0 0 9.81" dt="0.01"/>
    <worldbody>
        <body name="seg2" joint="free">
            <body name="seg1" joint="ry">
                <body name="imu1" joint="frozen"/>
            </body>
            <body name="seg3" joint="rz">
                <body name="imu2" joint="frozen"/>
            </body>
        </body>
    </worldbody>
</x_xy>
"""

# `imu1` as anchor
three_seg_imu1 = r"""
<x_xy model="imu1">
    <options gravity="0 0 9.81" dt="0.01"/>
    <worldbody>
        <body name="imu1" joint="free">
            <body name="seg1" joint="frozen">
                <body name="seg2" joint="ry">
                    <body name="seg3" joint="rz">
                        <body name="imu2" joint="frozen"/>
                    </body>
                </body>
            </body>
        </body>
    </worldbody>
</x_xy>
"""

# `imu2` as anchor
three_seg_imu2 = r"""
<x_xy model="imu2">
    <options gravity="0 0 9.81" dt="0.01"/>
    <worldbody>
        <body name="imu2" joint="free">
            <body name="seg3" joint="frozen">
                <body name="seg2" joint="rz">
                    <body name="seg1" joint="ry">
                        <body name="imu1" joint="frozen"/>
                    </body>
                </body>
            </body>
        </body>
    </worldbody>
</x_xy>
"""


def setup_fn(key, sys: x_xy.base.System) -> x_xy.base.System:
    key, consume = jax.random.split(key)
    new_pos = jax.random.uniform(consume, (sys.num_links(), 3), minval=-0.3, maxval=0.3)
    ts = sys.links.transform1.replace(pos=new_pos)
    return sys.replace(links=sys.links.replace(transform1=ts))


def finalize_fn_imu_data(key, q, x, sys):
    imu_seg_attachment = {"imu1": "seg1", "imu2": "seg3"}

    X = {}
    for imu, seg in imu_seg_attachment.items():
        key, consume = jax.random.split(key)
        X[seg] = x_xy.algorithms.imu(
            x.take(sys.name_to_idx(imu), 1), sys.gravity, sys.dt, consume, True
        )
    return X


def finalize_fn_rel_pose_data(key, _, x, sys):
    dustin_sys = x_xy.io.load_sys_from_str(dustin_exp_xml)
    y = x_xy.algorithms.rel_pose(dustin_sys, x, sys)
    return y


def finalize_fn(key, q, x, sys):
    X = finalize_fn_imu_data(key, q, x, sys)
    y = finalize_fn_rel_pose_data(key, q, x, sys)
    return X, y


def main():
    config = x_xy.algorithms.RCMG_Config(
        t_min=0.05, t_max=0.3, dang_min=0.1, dang_max=3.0, dpos_max=0.3
    )

    # build 3 generators
    gens = []
    for sys_str in [three_seg_imu1, three_seg_imu2, three_seg_seg2]:
        gen = x_xy.algorithms.build_generator(
            x_xy.io.load_sys_from_str(sys_str), config, setup_fn, finalize_fn
        )
        gens.append(gen)

    # batch them together
    gen = x_xy.algorithms.batch_generator(gens, 3 * [160])

    rnno = rnno_v2(x_xy.io.load_sys_from_str(dustin_exp_xml))

```