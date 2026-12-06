# SO-101 sample robot: attribution

The SO-101 follower arm description and meshes come from **TheRobotStudio/SO-ARM100**
(https://github.com/TheRobotStudio/SO-ARM100), licensed under the
**Apache License 2.0** (full text in `LICENSE` beside this file).

Source: `Simulation/SO101/so101_new_calib.urdf` and its `assets/*.stl`, at
commit `385e8d7c68e24945df6c60d9bd68837a4b7411ae` (2025-07-02).

Changes made for Caliper Studio (Apache-2.0 §4(b)):
- mesh paths rewritten from `assets/…` to `so101/…`;
- every mesh decimated to 50 % of its triangles (`fast-simplification`;
  bounding boxes move by at most 1.5 mm) to keep the app and repository small;
- the `gripper_frame_link` inertial block (mass 1e-9 kg, zero inertia) removed,
  which makes that tool frame massless; Caliper's doctor flags the original as
  error A002.

The kinematics, joint limits and every other element are unchanged.
