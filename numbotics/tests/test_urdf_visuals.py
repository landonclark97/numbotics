import uuid

import numpy as np

import numbotics.physics as phys


def test_urdf_visual_alpha_creates_transparent_material(tmp_path):
    urdf_path = tmp_path / "transparent_box.urdf"
    urdf_path.write_text(
        """
<robot name="transparent_box">
  <material name="transparent_blue">
    <color rgba="0.1 0.2 0.8 0.25"/>
  </material>
  <link name="base">
    <visual>
      <geometry>
        <box size="1 1 1"/>
      </geometry>
      <material name="transparent_blue"/>
    </visual>
  </link>
</robot>
""".strip()
    )

    phys.World(name=f"urdf_alpha_{uuid.uuid4().hex}")
    chain = phys.GraphChain.from_urdf(str(urdf_path))
    visual_shape = chain._links[0]._visual_shape

    np.testing.assert_allclose(visual_shape.color, np.array([0.1, 0.2, 0.8, 0.25]))
    assert visual_shape.material.transparent is True
    assert visual_shape.material.opacity == 0.25
