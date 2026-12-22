# elbo_lerobot

LeRobot workspace for the [Elbo](https://github.com/AtharvaBhorpe/elbo) leader and follower arms: calibrate, teleoperate, record, train (ACT, Diffusion, SmolVLA) and roll out.
Elbo is a six-axis conversion of the NormaCore ElRobot. The arm itself, its printable parts and its ROS 2 workspace are in the [elbo](https://github.com/AtharvaBhorpe/elbo) repository.

![The Elbo leader (black) and follower (orange)](https://github.com/AtharvaBhorpe/elbo/raw/main/docs/images/elbo-leader-and-follower-pose.webp)

Each arm has six arm joints and a gripper: seven Feetech ST3215 motors, IDs 1 to 7.
LeRobot has no Elbo class, so `plugin/` adds two: `elbo_follower` and `elbo_leader`.

## Setup

You do not need a clone of the [elbo](https://github.com/AtharvaBhorpe/elbo) repository. The calibrator and the arm's model come from it as one pinned pixi dependency, `elbo-description`. The workspace has three pixi environments. Install the one that fits the computer:

| Environment | For | Holds |
| --- | --- | --- |
| `robot` | The Raspberry Pi the arm is plugged into (the robot computer) | Motors, camera, LeRobot's control loops, the Foxglove server |
| `desk` | A laptop that only looks, trains and serves the policy | `foxglove` (starts the Foxglove desktop app, which pixi does not install), `train`, `serve-policy` |
| `default` | One computer with the arm plugged in that does everything | Both of the above. linux-64 only, so the Pi uses `robot` |

Do these steps on the robot computer, in this order. The robot computer uses the `robot` environment, and `pixi run -e robot update` installs it again later.

1. Make sure that your user is in the `dialout` and `video` groups. Without them, the user cannot open the arms and the camera. If the user is not in both groups, an administrator runs `sudo usermod -aG dialout,video $USER`. Then log in again.
2. Clone this repository to `~/Projects/elbo_lerobot`. Install pixi so that it is at `~/.pixi/bin/pixi`. Use exactly these two paths, because the service unit `deploy/elbo-ui.service` names them (`WorkingDirectory=%h/Projects/elbo_lerobot`, `ExecStart=%h/.pixi/bin/pixi run -e robot ui`).
3. Install the environment and create `local.env` with the commands below. Then fill in the robot computer block in `local.env`, `ELBO_SET` and `ELBO_CALIBRATION_REPO` included.

```bash
pixi install -e robot
cp local.env.example local.env
```

4. Bring this set's calibration from the private calibration repository. The command needs `ELBO_SET` and a clone of that repository at `ELBO_CALIBRATION_REPO`. It keeps an existing `local.env`. If this computer already has a follower calibration that differs from the backup, the command refuses and names both. `pixi run -e robot restore-calibration --force` replaces the calibration on this computer.

```bash
pixi run -e robot restore-calibration
```

5. Check the install:

```bash
pixi run -e robot test
```

On a laptop with no arm, see "Use the arm from a laptop" below. On one computer with the arm plugged in, `pixi install`, `pixi run test` and `pixi run <task>` use `default`. Sections 1 and 3 write their commands that way. On the robot computer, add `-e robot`, for example `pixi run -e robot teleoperate`.

Set your devices in `local.env`. Git does not track this file. `local.env.example` has one block for the robot computer and one for a laptop.

| Setting | Where | Meaning | Find it with |
| --- | --- | --- | --- |
| `ELBO_FOLLOWER_PORT` | Robot computer | The follower's controller board | `ls /dev/serial/by-id` |
| `ELBO_LEADER_PORT` | Robot computer | The leader's controller board | `ls /dev/serial/by-id` |
| `ELBO_WRIST_CAM` | Robot computer | The wrist camera | `ls /dev/v4l/by-id` |
| `ELBO_CAMERAS` | Robot computer | Optional: more cameras or another resolution | |
| `ELBO_SET` | Robot computer | Which set this is: the folder `sets/<ELBO_SET>` in the private calibration repository | |
| `ELBO_CALIBRATION_REPO` | Robot computer | The clone of that repository (default `~/Projects/elbo_calibration`) | |
| `ELBO_UI_HOST` | Robot computer | The address that the Foxglove server listens on: the computer's Tailscale address. Without it, the server listens on this computer only. The server refuses any value that means every address (`0.0.0.0`, `::`, `0`, or a name that resolves to one of them), because the server can move the arm | `tailscale ip -4` |
| `HF_USER` | Both | The Hugging Face account that owns the datasets | Log in once with `pixi run -e robot hf auth login` (laptop: `-e desk`) |
| `ELBO_ROBOT` | Laptop | The robot computer's name on Tailscale (default: this computer) | `tailscale status` |
| `ELBO_FOXGLOVE_LAYOUT` | Laptop | Id of the **Elbo twin** layout in your Foxglove account | Import `foxglove/elbo_twin.json` in Foxglove |

`pixi.toml` sets two more variables under `[activation.env]`: `ELBO_CALIBRATION_DIR` and `ELBO_TWIN`. `ELBO_CALIBRATION_DIR` holds the calibration of both arms, and backups and restores use it. Its default is `calibration/` in this folder.

> [!WARNING]
> Check which board is the follower before anything moves.
>
> 1. If the Foxglove server runs, stop it first (section 1). The server holds the arms' ports.
> 2. Run `pixi run check-arm follower`.
> 3. Move one joint of the follower by hand.
> 4. Run `pixi run check-arm follower` again. The number must change.
> 5. If the number does not change, swap the two ports in `local.env`.

> [!WARNING]
> Unplug every other Feetech arm, or make sure that no other workspace uses the same port.
> Otherwise, the tasks of another workspace can drive Elbo's motors as a different robot.

### Upgrading LeRobot

`pixi.toml` pins `lerobot == 0.7.1` and Python 3.12. Three other pins depend on the LeRobot version. When the LeRobot version changes, check each of them by hand:

- `rustypot == 1.16.0` is the motor layer. The Elbo calibrator was tested with this version, and it is the lowest version that the calibrator accepts. LeRobot 0.7.1 allows 1.13.1 up to, not including, 2. The pin is the same on linux-64 and on the Pi's linux-aarch64.
- `huggingface-hub == 1.33.0` and `datasets == 5.2.0` make the Pi and the laptop read and write the same dataset format. The Pi records and uploads, and a laptop downloads and trains. These are the newest versions that LeRobot 0.7.1 allows on both platforms. `diffusers`, which the `diffusion` extra brings, excludes huggingface-hub 2.

LeRobot also limits `foxglove-sdk`, which the twin uses: LeRobot 0.7.1 allows up to 0.32. The lock holds 0.25.3, the version that the twin and the Foxglove layout were used with.

Two task flags also depend on LeRobot:

- `record` passes `--dataset.no_stamp=true`. Without it, LeRobot appends the date and time to a new dataset's name, and the upload misses `$HF_USER/<name>`. Because of this flag, the task first refuses a new recording under a name that Hugging Face already has (section 4).
- `train` and `train-resume` pass `--trackio.push_to_hub=false` (section 4).

## Use the arm from a laptop

The arm, its leader and its camera are plugged into the robot computer, which runs the Foxglove server. The laptop needs no calibration, no device port and no copied file. It only has to reach the robot computer over Tailscale.

Before you start, put three things on the laptop that pixi does not provide:

- pixi itself.
- The Foxglove desktop app, signed in to your account.
- Tailscale, logged in to the same network as the robot computer.

Import `foxglove/elbo_twin.json` once in your Foxglove account. Then run these commands on the laptop. Before the last command, put the layout's id in `local.env` as `ELBO_FOXGLOVE_LAYOUT`.

```bash
git clone https://github.com/AtharvaBhorpe/elbo_lerobot.git && cd elbo_lerobot
pixi install -e desk
cp local.env.example local.env   # set ELBO_ROBOT, HF_USER and ELBO_FOXGLOVE_LAYOUT
pixi run -e desk foxglove
```

Then press Teleoperate.

What runs where:

| On the robot computer | On the laptop |
| --- | --- |
| Teleoperate, Record, Replay, the rollout's control loop, Recalibrate | Foxglove, `train`, `serve-policy` |

Datasets go from the robot computer to Hugging Face, and the laptop trains from there (section 4). Any connected laptop can press a button. Only one stage runs at a time. The server refuses a start from another laptop until that stage has ended. If the follower is holding, the server also refuses it until the follower is released.

## 1. Calibrate

Both arms use the Elbo calibrator from `elbo-description`, on the same LeRobot 0.7.1 as everything else. You move each joint by hand to both stops. The calibrator rewrites the zero and limits stored in the motors, and asks before it does.

> [!WARNING]
> The calibrator switches torque off. Support the arm before you start a calibration.

On the robot computer, the Foxglove server holds both arms' ports while it is idle. The Recalibrate and Align leader buttons (section 2) work while the server runs. Before you run `check-arm`, a calibrate task or `align-leader` from a terminal, stop the server with `systemctl --user stop elbo-ui`. When you are done, start it again with `systemctl --user start elbo-ui`. On one computer that runs `pixi run ui` itself, stop `ui` instead.

```bash
pixi run calibrate-follower
```

```bash
pixi run calibrate-leader
```

- The calibrator stores the follower's result in `calibration/elbo_tool/`: `elbo.json` and its ROS files. If you also use the arm from ROS, copy the result to `config/hardware/` in the `elbo` ROS workspace.
- The calibrator stores the leader's result in `calibration/elbo_tool/leader.json` and `calibration/leader.json`. The second step of `calibrate-leader` aligns the leader to the follower, so the same pose on both arms gives the same joint angles.
- Calibrate the follower first. After you calibrate the follower again, run `pixi run align-leader`. After Recalibrate follower, the Foxglove log tells you to press Align leader.
- Old datasets and policies do not fit a follower that was calibrated again.
- After you calibrate from a terminal, run `pixi run backup-calibration` (it needs `ELBO_SET`). Only a calibration from the Foxglove buttons is backed up automatically. `restore-calibration` refuses to overwrite a calibration that differs from the backup.
- A backup takes the whole calibration folder, so it also keeps the calibrator's `*.servo-before.json` files. They hold the values that the motors had before each calibration run, saved before the run's first write. You can recover from them.
- If a calibration fails, the calibrator writes the previous values back. It then says for each joint whether the values hold. Exit code 4 means that the restore did not complete, or that the calibrator found a joint's memory lock closed. The values of that joint may not survive a power cycle. The calibrator's lines name the joints. Fix the cause (cable, power). Then stop the server and run `pixi run check-arm follower`. For a leader, align the leader instead: press Align leader with the server running, or run `pixi run align-leader` with the server stopped. Align leader writes the leader's calibration again from its record.
- `check-arm follower` runs the calibrator's read-only check for a follower that has a record. It compares the calibration stored in each motor with the record, shows alarms, and writes nothing.

Do the first calibration after the move to LeRobot 0.7.1 on the follower, in this order. On LeRobot 0.7.1, the calibrator has only run against simulated servos.

1. Stop the server: `systemctl --user stop elbo-ui`. The server holds the follower's port, and the steps below open it.
2. Run `pixi run check-arm follower`. The motors must hold the record (exit code 0).
3. Run `pixi run calibrate-follower --joint gripper`. At the end, decline: type anything but `WRITE_CALIBRATION`. The calibrator must say that the previous calibration was restored and verified.
4. Run `pixi run calibrate-follower --joint gripper` again. At the end, accept.
5. Switch the arm's power off and on. Run `pixi run check-arm follower` again. The motors must hold the new record.
6. Start the server: `systemctl --user start elbo-ui`.

Then align the leader and back up the calibration:

7. Press Align leader in Foxglove. The server runs again after step 6, so the button works.
8. Run `pixi run backup-calibration`.

## 2. Foxglove: the twin and the buttons

The server runs on the robot computer. Start it once and leave it running. "On the robot computer" below shows how to make it start with the computer. Then, from a laptop, open the Foxglove desktop app on it:

```bash
pixi run -e robot ui
```

```bash
pixi run -e desk foxglove
```

The second command opens the layout **Elbo twin** from your Foxglove account, on the computer that `ELBO_ROBOT` names. Import `foxglove/elbo_twin.json` there once, and put the layout's id in `local.env`.

- In the 3D view, the follower is solid. The ghost on top is the leader. In replay and rollout, the ghost is the command that the follower gets.
- While no stage runs, the view shows both arms as you move them by hand, and the server writes nothing to a motor. Use this to check a calibration: the model must stand like the arm. With both arms in the same pose, the two models must overlap.
- The buttons run the same tasks as sections 3 and 4: Teleoperate, and one tab each for Record, Replay, Train and Rollout. Before you press a button, edit the request beside it (dataset name, task text, episodes, policy). The server checks what you type. The dataset name takes letters, digits, `_`, `-` and `.`, and starts with a letter or digit. The task text takes letters, digits, spaces and `. , - _` (up to 200 characters). Numbers must be in a sensible range.
- **Train** works only on a computer that has the `train` task (the `default` environment). The robot computer refuses it. Train on the laptop from a terminal (section 4).
- **Rollout** needs the laptop's policy server. Run `serve-policy` on the laptop, and paste the request that it prints beside the button (section 4).
- **Recalibrate follower / leader** need `RECALIBRATE` typed between the quotes of the request, because the old calibration stops fitting datasets and policies. If the arm's record has changed at the end, the server backs up the new calibration to the private calibration repository. It does this also when the calibrator wrote the calibration and then failed to switch the torque off (exit code 1). If the calibration stops before the calibrator writes the new values, the calibrator puts the previous values back. The log then tells you what to do next:
  - Exit code 4: the restore did not complete. The calibrator's lines above name the joints.
  - Stop sends SIGTERM or kills the calibrator: the restore may not have completed. After a kill, the calibrator may print no lines.
  - Stop's first Ctrl-C (exit code -2, a warning): the calibrator's lines above say whether the previous values are back.
  - The previous values are back only if the calibrator printed this line: "Previous calibration restored and verified on <joints>. The servos' values from before this run are saved in <file>." A shorter line that names only some joints is not enough.
  - For these cases, the log tells you to stop the server and run `check-arm follower` for the follower, or to press Align leader for the leader. The log gives the `check-arm` command with the environment that the server runs in, for example `pixi run -e robot check-arm follower` on the robot computer. After Ctrl-C, the log tells you to do this only if the previous values are not back.
  - If the record is missing at the end, the calibrator stopped while it replaced the record. The motors can hold values that no record describes. Calibrate that arm again. The old record is in `<id>.<time>.previous.json`.
  - If the arm had no record before and has none at the end, no calibration was saved. Calibrate that arm again before you use it. If the calibrator saved `<id>.<time>.servo-before.json` in this run, the log names the file. The file holds the servos' values from before the run.
  - If Recalibrate leader changes the leader's record but ends with an error or by Stop, the alignment after the calibrator may not have run. The log tells you to press Align leader. Press Align leader before you teleoperate.
- If Stop or a signal ends Align leader, the leader can be half written. Press Align leader again before you teleoperate.
- The calibrator's questions appear in the log. Type the answer beside the Answer button, and press it. The Answer button works only during a recalibration, and takes printable text up to 100 characters.
- Only one stage runs at a time. From any laptop, another start is refused with "Press Stop first". Any connected laptop may press Stop.
- **Stop** ends the running stage. The server writes nothing to a motor, but the stage's own end may. Support the follower before you stop Teleoperate or Record. Ending Teleoperate or Record with Stop lets the follower go slack (those stages switch its torque off when they end). After Rollout or Replay, the follower holds until Release.
- During a recalibration, wait 15 seconds before you press Stop a second time. After Stop, the calibrator puts the previous calibration back, and a harder stop can cut that short.
- If the stage does not end, press Stop once more after 2 seconds (15 seconds during a recalibration). That Stop sends SIGTERM, and the Stop after it kills the stage.
- During a recording, the first Stop finishes and saves the dataset, and the next Stop interrupts it. Next episode / Redo episode do what the arrow keys do in a terminal.
- When a stage ends, what the follower does depends on the stage. Teleoperate and Record switch its motors off, so it goes slack. Support the follower before you press Stop in these stages, and before the last episode of a recording ends. Replay and Rollout leave the follower powered at its last pose.
- After every stage that used the arms, the server reads the follower's torque and writes nothing. The status says `holding` if any motor is still on, for example after a stage that crashed or was killed. It also says `holding` if the follower does not answer.
- **Release** is the only button that lets a holding follower go slack. It works only while the status says `holding` and no stage runs. Support the follower before you press Release. Nothing else starts while the follower is holding. If Release fails because the motors have no power or the port cannot be opened, the log says so. The server then counts the follower as holding until it can read the follower.
- **Record** continues a dataset that already exists, here or on Hugging Face, unless it was recorded with another video codec.
- **Replay** shows the live wrist camera. Its tab plays the episode's recorded video in step, so you can compare the two. If the dataset is not on this computer, the server downloads it first, and the status shows this as a state. When Replay ends, the follower holds its last pose. Support the follower before you press Release.
- The Log panel shows the stage's output. The status panel shows its state and your datasets: the episodes, and whether each is fully on Hugging Face. The Train tab shows the training loss.

Every task also works from a terminal as below, without `ui` running. The task then serves the 3D view itself. Before you run a task in a terminal, stop `ui`, because both need the arms' ports.

### On the robot computer

On the computer that the arm is plugged into, the server can start with the computer, so nobody has to log in. Install the service once:

```bash
pixi run -e robot install-service
```

The task installs a systemd user unit that runs `pixi run -e robot ui`. The unit puts `~/.pixi/bin` on its `PATH` for the stages that the server starts. While idle, the server never writes to a motor.

- Stop the running stage before you run `pixi run -e robot update`, because the task refuses while the server runs a stage. The server names the running stage in `.elbo-ui.stage` in this folder. If the server crashed and left that file behind, the refusal names it. Delete the file and run `update` again.
- When no stage runs, `update` stops the server and pulls this repository (`git pull --ff-only`). It installs the `robot` environment, installs the unit file again if it changed, and starts the server again. If the pull or an install fails, the server still starts again with the code that is there, and the task ends with an error. The task also ends with an error if the server does not start.
- `journalctl --user -u elbo-ui -f` shows the server's log. If the server exits because there is no calibration on this computer, or because `ELBO_UI_HOST` names every address, the service does not restart. Fix the cause and run `systemctl --user restart elbo-ui`. If a name in `ELBO_UI_HOST` does not resolve yet (Tailscale still starting), the server tries it again every 5 seconds.
- A user service starts at boot only if the user is allowed to linger. Check with `loginctl show-user $USER -p Linger`. It must read `Linger=yes`. If it reads `no`, an administrator runs `sudo loginctl enable-linger $USER`.
- If you stop the service during a stage (`systemctl --user stop elbo-ui`, a reboot), the server ends the stage the way Stop does. A recording finishes and uploads. A stage that was already told to stop is not told again. The server waits up to 120 seconds for the stage, also for what the stage does after its process ends (the torque read, a calibration backup, a stamp upload). During that wait, the server ignores Ctrl-C and a second stop of the service, and the log says so.
- If that stage was a rollout or replay, or did not end in time, the follower stays powered. When the server is back, the status says `holding`. Support the arm before you press Release.

## 3. Teleoperate

> [!WARNING]
> Put both arms in the same pose before you start. When teleoperation starts, the follower moves to the leader's pose at once.
> When teleoperation ends, the follower's motors switch off and the follower goes slack. Support the follower before it ends.

```bash
pixi run teleoperate
```

Foxglove shows the wrist camera with both tasks. To see the camera in the Rerun viewer too, run:

```bash
pixi run teleoperate-cameras
```

The follower's position gain is 32, the servo's factory value, set in `plugin/lerobot_robot_elbo/elbo.py`. If the follower buzzes, lower the gain there. LeRobot's own default is 16.

### Self-collision guard

Within its joint limits, Elbo can hit itself. For example, with the other joints at zero, the gripper reaches the turret at about 84 degrees of elbow. The follower checks every goal against the CAD shapes before it sends the goal to the motors. This applies to teleoperate, record, replay and rollout. The code is in `plugin/lerobot_robot_elbo/guard.py`.

If a goal would make the arm touch itself, the follower stops at the last clear pose and the log shows `Self-collision guard: the follower waits`. To continue, move the leader back out of that pose.

> [!WARNING]
> The guard does not know the table, the cables or any object near the arm. It also does not check the gripper's own parts or two links that share a joint.
> It checks the straight way from one goal to the next. After a large jump, the joints do not arrive together, and the arm can leave that way. Put both arms in the same pose before you start.

- The guard needs the follower's calibration record (`calibration/elbo_tool/elbo.json`). Without the record, the follower does not connect.
- The guard uses the hard jaws in the `elbo-description` model. If you fit another gripper, change the model first.
- A recording saves the leader's action, not the goal that the guard sent. Do not keep an episode in which the guard stopped the follower.

## 4. Record, train, roll out

Record runs on the robot computer. Train and the policy server run on the laptop. Datasets are on Hugging Face under `$HF_USER/<name>`.

```bash
pixi run -e robot record "Pick up the cube and place it in the bin" cube_to_bin 10
```

```bash
pixi run -e desk train cube_to_bin act
```

```bash
pixi run -e desk serve-policy cube_to_bin act
```

> [!WARNING]
> After a rollout or a replay, the follower holds. However it ends (it finished, someone pressed Stop, the laptop or the network was lost), the follower keeps its motors on and holds its position. The status shows `holding`.
>
> Nothing else starts until a person supports the arm and presses Release. Release is the only thing that makes a holding follower slack. Stop does not. If the server starts and finds the follower powered, it starts in `holding`. A rollout that never switched the follower on (no policy server answered) leaves it as it was. Support the arm before you press Release.

- `record` writes `datasets/<name>` on the robot computer and uploads it to `$HF_USER/<name>`. Log in once with `pixi run -e robot hf auth login`. `HF_USER` is set in `local.env`. A recording from the Record button in Foxglove also gets a stamp of the follower's calibration. A recording from a terminal (`pixi run record`) gets no stamp. If the upload fails, the recording stays and the status says that it is not uploaded.
- `pixi run -e robot free-space <name>` deletes the local copy, but only if it is fully uploaded, calibration stamp included. If Hugging Face does not have the stamp, the task uploads the stamp first.
- Support the follower before a recording ends. When a recording ends, by its episode count or by Stop, the follower goes slack.
- If the dataset is not on this computer, the Replay button downloads the whole dataset first. A terminal `replay` downloads only the files of the requested episode. A continued recording from the Record button in Foxglove also downloads the dataset first. A continued recording from a terminal (`pixi run record ... true`) does not: LeRobot 0.7.1 then fetches only the dataset's metadata. In a terminal, download the dataset first with the `hf download` command in the next item.
- The `record` task refuses a new recording (`resume` false) under a name that Hugging Face already has, because LeRobot would upload over that dataset. It also refuses when it cannot reach Hugging Face. To add episodes to that dataset, press Record in Foxglove. The button downloads the dataset first. In a terminal, do these steps instead (the refusal shows them with your account and environment):
  1. Download the dataset: `pixi run -e robot hf download <HF_USER>/<name> --repo-type dataset --local-dir datasets/<name>`. Use the value of `HF_USER` from `local.env`.
  2. Continue the recording: `pixi run -e robot record "<task>" <name> <episodes> true`.
- A dataset recorded with another video codec is not continued. The Record, Replay and Rollout buttons warn when the follower's calibration has changed since the dataset was recorded. They still start. The terminal tasks `record`, `replay` and `rollout` do not check. A dataset that has no stamp (recorded only from a terminal) gets no warning. When the Record button adds episodes to such a dataset, the server stamps it with the follower's calibration at that time. From then on, the buttons check it.
- **Train** reads the dataset from Hugging Face. Checkpoints go to `outputs/train/<policy>_<name>`. Train also takes `diffusion` and `smolvla`. `pixi run -e desk train-dashboard` shows the training curves.
- LeRobot 0.7.1 tracks every run with Trackio, and would sync it to a Hugging Face Space of the logged-in account. `train` and `train-resume` pass `--trackio.push_to_hub=false`, so the training curves stay on the laptop, in Trackio's local database.
- To put the project on a private Space afterwards, log in with `pixi run -e desk hf auth login`. Then run `pixi run -e desk trackio sync --project elbo_lerobot --space-id <your account>/elbo-trackio --private`. To sync every run while it trains, change `--trackio.push_to_hub=false` to `true` in both tasks in `pixi.toml`. Without `--trackio.space_id`, LeRobot then uses the private Space `<your account>/lerobot-trackio`.
- **Rollout** goes through the policy server. On the laptop, `serve-policy <name> [policy] [checkpoint]` (policy `act` or `smolvla`, checkpoint `last` by default) listens on the laptop's Tailscale address and prints a request. Paste the request beside the Rollout button in Foxglove. The robot computer runs the control loop and asks the laptop for actions.
- SmolVLA needs the task text: the instruction that the dataset was recorded with. Diffusion cannot be rolled out through the policy server. A policy can move an arm joint at most 5 degrees per step, and the gripper at most 5 % of its travel, whatever the policy asks for.
- `pixi run -e robot replay cube_to_bin 0` replays one recorded episode on the follower. After the replay, the follower holds its last pose.

On one computer with the arm plugged in (`default`), the same tasks run without `-e`. The Rollout button runs `pixi run rollout <name> <server> [policy] [task] [duration]`, where `server` is the laptop that runs `serve-policy`.

## Tested and not tested

Run so far:

- The test suite, on a laptop in the `default`, `robot` and `desk` environments, with LeRobot 0.7.1.
- On the Raspberry Pi 4 (Ubuntu, aarch64), on 2026-12-21, with LeRobot 0.7.1 at commit 027a476: installing the `robot` environment from the lock, importing PyTorch 2.15.0, LeRobot 0.7.1 and rustypot 1.16.0, the calibrator's help text (it shows `--check`), and the test suite (423 passed, 2 skipped).
- The self-collision guard on the same Raspberry Pi, on 2026-12-22, at commit 37068d3, with no arm connected: the test suite (434 passed, 2 skipped), and the 2693 commands of two recordings. The guard changed none of them. It took 2.6 ms per command on average and 12.4 ms at most. While the test suite also ran, it took 3.9 ms on average and 20.0 ms at most. A command at 30 per second has 33 ms.
- The calibrator on LeRobot 0.7.1, against simulated servos only (in the `elbo` repository). Here, its help text.

Not tested yet:

- The self-collision guard on a real arm.
- The calibrator on LeRobot 0.7.1 with the arm: its read-only check, a declined and an accepted calibration, and the restore (see section 1 for the order).
- Every stage with the arm plugged into the Raspberry Pi: teleoperate, record at 30 frames per second, replay, rollout and recalibrate.
- Installing the service on the Pi, the service at boot, and `update`.
- Uploading to and downloading from Hugging Face, and the refusal of a new recording under a name Hugging Face already has.
- The policy server with a real checkpoint (ACT and SmolVLA), and training with LeRobot 0.7.1 (runs kept local by Trackio).
- The hold when the laptop or Wi-Fi is lost during a rollout, the hold after a replay, and the Release button.
- Stop's SIGTERM and kill, the torque read after a stage that crashed, and stopping the service during a recording.
- Using the arm from a second laptop, and two laptops at once.
- The same stages with the arm plugged into a laptop (`default`). Earlier runs on such a laptop came before datasets moved to Hugging Face and the rollout was rebuilt: calibration, teleoperation, a two-episode recording and its replay from a terminal, and a Train stage from the Foxglove buttons. So they do not count as tested for this version.
- The action turnaround of a rollout on the Pi: not measured yet. To be filled in: seconds from an observation sent to the action received.

## License

[Apache-2.0](LICENSE). Elbo is derived from the NormaCore ElRobot. See the [elbo](https://github.com/AtharvaBhorpe/elbo) repository for the attribution.
