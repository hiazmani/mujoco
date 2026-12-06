# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Plane-capsule contact frame of MJX (JAX and Warp) against MuJoCo C.

The first contact tangent of a plane-capsule contact is the capsule axis projected
onto the plane. This steers the friction directions of a pyramidal cone. Used to
guard the backport of the C behavior into MJX-JAX and the bundled MuJoCo Warp.
"""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import mujoco
from mujoco import mjx
from mujoco.mjx._src import io as mjx_io
import mujoco.mjx.warp as mjxw
import numpy as np

_XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="5 5 .1" euler="{euler}"/>
    <body>
      <freejoint/>
      <geom type="capsule" size=".08 .28"/>
    </body>
  </worldbody>
</mujoco>
"""

# tilt of the capsule axis from the plane normal (rad); the projection norm is sin(tilt)
_TILTS = (0.01, 0.05, 0.3, 0.5, 0.7, 1.2, 1.5)


def _place(m, d, tilt, azimuth):
  """Capsule axis tilted by `tilt` from the plane normal, lower end 1 mm into the plane."""
  mujoco.mj_forward(m, d)
  normal = d.geom_xmat[0].reshape(3, 3)[:, 2]
  ref = np.cross(normal, [1.0, 0.3, 0.2])
  ref /= np.linalg.norm(ref)
  ref2 = np.cross(normal, ref)
  axis = np.cos(tilt) * normal + np.sin(tilt) * (
      np.cos(azimuth) * ref + np.sin(azimuth) * ref2
  )
  quat = np.zeros(4)
  mujoco.mju_quatZ2Vec(quat, axis)
  height = 0.28 * abs(axis @ normal) + 0.08 - 0.001
  d.qpos[:7] = [*(normal * height), *quat]
  mujoco.mj_forward(m, d)
  return axis


class PlaneCapsuleFrameTest(parameterized.TestCase):

  @parameterized.product(
      impl=('jax', 'warp'),
      euler=('0 0 0', '20 -15 0'),
      tilt=_TILTS,
  )
  def test_frame_matches_c(self, impl, euler, tilt):
    if impl == 'warp' and not mjxw.WARP_INSTALLED:
      self.skipTest('Warp not installed.')
    if impl == 'warp' and not mjx_io.has_cuda_gpu_device():
      self.skipTest('No CUDA GPU device available.')
    m = mujoco.MjModel.from_xml_string(_XML.format(euler=euler))
    d = mujoco.MjData(m)
    _place(m, d, tilt, 0.7)
    self.assertEqual(d.ncon, 1)  # only the lower end touches the plane
    mx = mjx.put_model(m, impl=impl)
    if impl == 'jax':
      dx = mjx.put_data(m, d)
      dx = jax.jit(lambda mm, dd: mjx.collision(mm, mjx.kinematics(mm, dd)))(mx, dx)
      contact = dx._impl.contact
      active = np.asarray(contact.dist) < 0
      frames = np.asarray(contact.frame)[active]
    else:
      dx = mjx.put_data(m, d, impl='warp', naconmax=16, njmax=64)
      dx = mjx.forward(mx, dx)
      nacon = int(np.asarray(dx._impl.nacon).reshape(-1)[0])
      self.assertEqual(nacon, d.ncon)
      frames = np.asarray(dx._impl.contact__frame)[:nacon]
    np.testing.assert_allclose(
        frames.reshape(-1, 9), d.contact.frame[: d.ncon], atol=5e-5
    )

  @parameterized.product(impl=('jax', 'warp'), tilt=(0.0, 1e-9, 1e-6, 1e-4))
  def test_aligned_axis_frame_is_orthonormal(self, impl, tilt):
    """Axis (nearly) along the normal: C's tangent is rounding noise; ours stays orthonormal."""
    if impl == 'warp' and not mjxw.WARP_INSTALLED:
      self.skipTest('Warp not installed.')
    if impl == 'warp' and not mjx_io.has_cuda_gpu_device():
      self.skipTest('No CUDA GPU device available.')
    m = mujoco.MjModel.from_xml_string(_XML.format(euler='0 0 0'))
    d = mujoco.MjData(m)
    _place(m, d, tilt, 0.7)
    mx = mjx.put_model(m, impl=impl)
    if impl == 'jax':
      dx = mjx.put_data(m, d)
      dx = jax.jit(lambda mm, dd: mjx.collision(mm, mjx.kinematics(mm, dd)))(mx, dx)
      contact = dx._impl.contact
      frames = np.asarray(contact.frame)[np.asarray(contact.dist) < 0]
    else:
      dx = mjx.put_data(m, d, impl='warp', naconmax=16, njmax=64)
      dx = mjx.forward(mx, dx)
      nacon = int(np.asarray(dx._impl.nacon).reshape(-1)[0])
      frames = np.asarray(dx._impl.contact__frame)[:nacon]
    self.assertNotEmpty(frames)
    for frame in frames.reshape(-1, 3, 3):
      np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-5)


if __name__ == '__main__':
  absltest.main()
