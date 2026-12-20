# elbo_lerobot

LeRobot workspace for the [Elbo](https://github.com/AtharvaBhorpe/elbo) leader and follower arms: calibrate, teleoperate, record, train (ACT, Diffusion, SmolVLA) and roll out.
Elbo is a six-axis conversion of the NormaCore ElRobot. The arm itself, its printable parts and its ROS 2 workspace are in the [elbo](https://github.com/AtharvaBhorpe/elbo) repository.

![The Elbo leader (black) and follower (orange)](https://github.com/AtharvaBhorpe/elbo/raw/main/docs/images/elbo-leader-and-follower-pose.webp)

Each arm has six arm joints and a gripper: seven Feetech ST3215 motors, IDs 1 to 7.
LeRobot has no Elbo class, so `plugin/` adds two: `elbo_follower` and `elbo_leader`.

## Setup

This workspace stands alone: the calibrator and the arm's model come from the [elbo](https://github.com/AtharvaBhorpe/elbo) repository as one pinned pixi dependency (`elbo-description`), so no clone of it is needed. In this folder:

```bash
pixi install
pixi run test
cp local.env.example local.env
```

Set your devices in `local.env`. Git does not track this file.

| Setting | Meaning | Find it with |
| --- | --- | --- |
| `ELBO_FOLLOWER_PORT` | The follower's controller board | `ls /dev/serial/by-id` |
| `ELBO_LEADER_PORT` | The leader's controller board | `ls /dev/serial/by-id` |
| `ELBO_WRIST_CAM` | The wrist camera | `ls /dev/v4l/by-id` |
| `ELBO_CAMERAS` | Optional: more cameras or another resolution | |
| `ELBO_FOXGLOVE_LAYOUT` | Id of the **Elbo twin** layout in your Foxglove account | Import `foxglove/elbo_twin.json` in Foxglove |

`ELBO_CALIBRATION_DIR` (default `calibration/` in this folder) and `ELBO_TWIN` are set under `[activation.env]` in `pixi.toml`.

> [!WARNING]
> Check which board is the follower before anything moves:
> run `pixi run check-arm follower`, move one joint of the follower by hand, run it again. The number must change.
> If it does not, swap the two ports in `local.env`.

> [!WARNING]
> Unplug every other Feetech arm, or make sure no other workspace uses the same port.
> Another workspace's tasks would drive Elbo's motors as a different robot.

## 1. Calibrate

Both arms use the Elbo calibrator, which runs in its own pixi environment (`calibrate`, on LeRobot 0.6.1: 0.7.0 rewrote the motor layer the calibrator uses). You move each joint by hand to both stops.
It switches torque off, so support the arm. It rewrites the motors' stored zero and limits and asks before it does.

```bash
pixi run calibrate-follower
```

```bash
pixi run calibrate-leader
```

- The follower's result is stored in `calibration/elbo_tool/` (`elbo.json` and its ROS files). Copy it to the `elbo` ROS workspace's `config/hardware/` if you also use the arm from ROS.
- The leader's result is stored in `calibration/elbo_tool/leader.json` and `calibration/leader.json`. The second step of `calibrate-leader` aligns the leader to the follower, so the same pose on both arms gives the same joint angles.
- Calibrate the follower first. After calibrating the follower again, run `pixi run align-leader`.
- Old datasets and policies do not fit a follower that was calibrated again.

## 2. Foxglove: the twin and the buttons

Start the server once and leave it running, then open the Foxglove desktop app on it:

```bash
pixi run ui
```

```bash
pixi run foxglove
```

It opens the layout **Elbo twin** from your Foxglove account. Import `foxglove/elbo_twin.json` there once and put the layout's id in `local.env`.

- **3D view:** the follower is drawn solid. The ghost on top is the leader, or in replay and rollout the command the follower gets.
- **While no stage runs,** both arms are shown as you move them by hand, and nothing is written to a motor. This is the check after a calibration: the model must stand like the arm, and with both arms in the same pose the two models must overlap.
- **Buttons** run the same tasks as sections 3 and 4: Teleoperate, and one tab each for Record, Replay, Train and Rollout. Edit the request beside a button first (dataset name, task text, episodes, policy).
- **One stage at a time.** Stop ends it; the follower's motors then switch off, so support it first. While recording, Stop finishes and saves the dataset, and Next episode / Redo episode do what the arrow keys do in a terminal.
- **Record continues** a dataset that already exists.
- **Replay** shows the live wrist camera, and in its tab the episode's recorded video playing in step, so you can compare the two.
- The stage's output is in the Log panel, its state and your datasets in the status panel, and the training loss in the Train tab.

Every task also works from a terminal as below, without `ui` running; it then serves the 3D view itself. Stop `ui` before running a task in a terminal, because both need the arms' ports.

### On the robot computer

On the computer the arm is plugged into, the server can start with the computer, so nobody has to log in. Install it once:

```bash
pixi run -e robot install-service
```

- **Update:** `pixi run -e robot update` stops the server, pulls this repository (`git pull --ff-only`), installs the `robot` and `calibrate` environments, and starts the server again. If the pull or an install fails, the server still starts again with the code that is there, and the task ends with an error.
- **Log:** `journalctl --user -u elbo-ui -f`
- **Lingering:** a user service only starts at boot if the user is allowed to linger. Check with `loginctl show-user $USER -p Linger`; it must read `Linger=yes`. If it reads `no`, an administrator runs `sudo loginctl enable-linger $USER`.

## 3. Teleoperate

Put both arms in the same pose first. When teleoperation starts, the follower moves to the leader's pose at once.

```bash
pixi run teleoperate
```

Foxglove shows the wrist camera either way. To see it in the Rerun viewer as well:

```bash
pixi run teleoperate-cameras
```

The follower's position gain is 32 (the servo's factory value, set in `plugin/lerobot_robot_elbo/elbo.py`). If it buzzes, lower it there; LeRobot's own default is 16.

## 4. Record, train, roll out

```bash
pixi run record "Pick up the cube and place it in the bin" cube_to_bin 10
```

```bash
pixi run train cube_to_bin act
```

```bash
pixi run rollout cube_to_bin act
```

- Datasets stay local in `datasets/<name>`; checkpoints go to `outputs/train/<policy>_<name>`.
- `train` and `rollout` also take `diffusion` and `smolvla`. SmolVLA needs the task text at rollout: `pixi run rollout cube_to_bin smolvla "Pick up the cube and place it in the bin"`.
- `pixi run replay cube_to_bin 0` replays one recorded episode on the follower.
- `pixi run train-dashboard` shows the training curves.

## Not tested yet

Run on Elbo: calibration of both arms, teleoperation, a two-episode recording and its replay, all from a terminal.
The Foxglove buttons were tested by a client that calls the same services: Train ran to its checkpoint with log and loss in the panels, a second stage was refused while it ran, and Stop interrupted it.
Not run yet: Teleoperate, Record, Replay and Rollout started from the buttons, a full training, and rollout in any form.

## License

[Apache-2.0](LICENSE). Elbo is derived from the NormaCore ElRobot; see the [elbo](https://github.com/AtharvaBhorpe/elbo) repository for the attribution.
