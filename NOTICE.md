# Sources and licences

- `bhl/model/legs.xml`, `bhl/model/meshes_legs/` and the leg and pelvis parts of `bhl/model/hybrid.xml` and `bhl/model/meshes_hybrid/`
  are adapted from [Berkeley-Humanoid-Lite-Assets](https://github.com/HybridRobotics/Berkeley-Humanoid-Lite-Assets) by the Berkeley
  Humanoid Lite authors, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes: converted to MuJoCo models with
  a floor, sensors and actuators; shoulder weights added; the trunk cut down to the pelvis in the hybrid. The adapted models are shared
  under the same licence.
- The torso and arms of the hybrid are from [berkeley-humanoid-lite-arm](https://github.com/berkeley-humanoids/berkeley-humanoid-lite-arm)
  (MIT, © 2025 The Berkeley Humanoid Lite Project Developers).
- `robot/snapshot/` is a copy of [Berkeley-Humanoid-Lite](https://github.com/HybridRobotics/Berkeley-Humanoid-Lite) and
  [Berkeley-Humanoid-Lite-Lowlevel](https://github.com/HybridRobotics/Berkeley-Humanoid-Lite-Lowlevel) code with the lab's changes. See
  `robot/snapshot/LICENCE`.
- `policy_biped_4Nm` is from the lab's fork, [rmlresearch/Humaniod](https://github.com/rmlresearch/Humaniod). Our policies were trained from it.
