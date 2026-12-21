# elbo_lerobot

LeRobot workspace for the [Elbo](https://github.com/AtharvaBhorpe/elbo) leader and follower arms: calibrate, teleoperate, record, train (ACT, Diffusion, SmolVLA) and roll out.
Elbo is a six-axis conversion of the NormaCore ElRobot. The arm itself, its printable parts and its ROS 2 workspace are in the [elbo](https://github.com/AtharvaBhorpe/elbo) repository.

![The Elbo leader (black) and follower (orange)](https://github.com/AtharvaBhorpe/elbo/raw/main/docs/images/elbo-leader-and-follower-pose.webp)

Each arm has six arm joints and a gripper: seven Feetech ST3215 motors, IDs 1 to 7.
LeRobot has no Elbo class, so `plugin/` adds two: `elbo_follower` and `elbo_leader`.

## Setup

This workspace stands alone: the calibrator and the arm's model come from the [elbo](https://github.com/AtharvaBhorpe/elbo) repository as one pinned pixi dependency (`elbo-description`), so no clone of it is needed. There are three pixi environments; install the one that fits the computer:

| Environment | For | Holds |
| --- | --- | --- |
| `robot` | The Raspberry Pi the arm is plugged into (the robot computer) | Motors, camera, LeRobot's control loops, the Foxglove server |
| `desk` | A laptop that only looks, trains and serves the policy | `foxglove` (starts the Foxglove desktop app, which pixi does not install), `train`, `serve-policy` |
| `default` | One computer with the arm plugged in that does everything | Both of the above. linux-64 only: the Pi cannot use it, it uses `robot` |

On the robot computer, in the order you do it (the `robot` environment is the one it needs; `pixi run -e robot update` installs it again later):

1. The user must be in the `dialout` and `video` groups to open the arms and the camera. If it is not, an administrator runs `sudo usermod -aG dialout,video $USER`; log in again afterwards.
2. Clone this repository to `~/Projects/elbo_lerobot` and install pixi so that it is at `~/.pixi/bin/pixi`. The service unit `deploy/elbo-ui.service` names exactly these two paths (`WorkingDirectory=%h/Projects/elbo_lerobot`, `ExecStart=%h/.pixi/bin/pixi run -e robot ui`).
3. Install, and create `local.env` with the robot computer block filled in (`ELBO_SET` and `ELBO_CALIBRATION_REPO` included):

```bash
pixi install -e robot
cp local.env.example local.env
```

4. Bring this set's calibration from the private calibration repository (it needs `ELBO_SET`, and a clone of that repository at `ELBO_CALIBRATION_REPO`; an existing `local.env` is kept). If this computer already has a follower calibration that differs from the backup's, it refuses and names both; `pixi run -e robot restore-calibration --force` replaces it:

```bash
pixi run -e robot restore-calibration
```

5. Check the install:

```bash
pixi run -e robot test
```

On a laptop with no arm, see "Use the arm from a laptop" below. On one computer with the arm plugged in, `pixi install`, `pixi run test` and `pixi run <task>` use `default`. Sections 1 and 3 write their commands that way; on the robot computer add `-e robot` (`pixi run -e robot teleoperate`).

Set your devices in `local.env`. Git does not track this file. `local.env.example` has one block for the robot computer and one for a laptop.

| Setting | Where | Meaning | Find it with |
| --- | --- | --- | --- |
| `ELBO_FOLLOWER_PORT` | Robot computer | The follower's controller board | `ls /dev/serial/by-id` |
| `ELBO_LEADER_PORT` | Robot computer | The leader's controller board | `ls /dev/serial/by-id` |
| `ELBO_WRIST_CAM` | Robot computer | The wrist camera | `ls /dev/v4l/by-id` |
| `ELBO_CAMERAS` | Robot computer | Optional: more cameras or another resolution | |
| `ELBO_SET` | Robot computer | Which set this is: the folder `sets/<ELBO_SET>` in the private calibration repository | |
| `ELBO_CALIBRATION_REPO` | Robot computer | That repository's clone (default `~/Projects/elbo_calibration`) | |
| `ELBO_UI_HOST` | Robot computer | The address the Foxglove server listens on: the computer's Tailscale address. Without it the server listens on this computer only. Any value that means every address (`0.0.0.0`, `::`, `0`, or a name that resolves to one of them) is refused (the server can move the arm) | `tailscale ip -4` |
| `HF_USER` | Both | The Hugging Face account that owns the datasets | Log in once with `pixi run -e robot hf auth login` (laptop: `-e desk`) |
| `ELBO_ROBOT` | Laptop | The robot computer's name on Tailscale (default: this computer) | `tailscale status` |
| `ELBO_FOXGLOVE_LAYOUT` | Laptop | Id of the **Elbo twin** layout in your Foxglove account | Import `foxglove/elbo_twin.json` in Foxglove |

`ELBO_CALIBRATION_DIR` (default `calibration/` in this folder; both arms' calibration, backed up and restored from there) and `ELBO_TWIN` are set under `[activation.env]` in `pixi.toml`.

> [!WARNING]
> Check which board is the follower before anything moves:
> run `pixi run check-arm follower`, move one joint of the follower by hand, run it again. The number must change.
> If the Foxglove server runs, stop it first (section 1): it holds the arms' ports.
> If it does not, swap the two ports in `local.env`.

> [!WARNING]
> Unplug every other Feetech arm, or make sure no other workspace uses the same port.
> Another workspace's tasks would drive Elbo's motors as a different robot.

### Upgrading LeRobot

`lerobot == 0.7.1` and Python 3.12 are pinned. Three other pins in `pixi.toml` depend on the LeRobot version, so check each by hand when it changes:

- `rustypot == 1.16.0`: the motor layer, the version the Elbo calibrator was tested with and the lowest it accepts (LeRobot 0.7.1 allows 1.13.1 up to, not including, 2); the same on linux-64 and on the Pi's linux-aarch64.
- `huggingface-hub == 1.33.0` and `datasets == 5.2.0`: pinned so that the Pi and the laptop read and write the same dataset format: the Pi records and uploads while a laptop downloads and trains. They are the newest LeRobot 0.7.1 allows on both platforms: huggingface-hub 2 is excluded by `diffusers`, which the `diffusion` extra brings.

`foxglove-sdk` (the twin) is bounded by LeRobot too: 0.7.1 allows up to 0.32. The lock holds 0.25.3, the version the twin and the Foxglove layout were used with. Two task flags also depend on LeRobot: `record` passes `--dataset.no_stamp=true` (without it LeRobot appends the date and time to a new dataset's name, and the upload misses `$HF_USER/<name>`; so the task first refuses a new recording under a name Hugging Face already has, see section 4), and `train` and `train-resume` pass `--trackio.push_to_hub=false` (see section 4).

## Use the arm from a laptop

The arm, its leader and its camera are plugged into the robot computer, which runs the Foxglove server. A laptop needs nothing of the arm: no calibration, no device port, no copied file. It only has to reach the robot computer over Tailscale.

Before you start, the laptop needs three things that pixi does not provide: pixi itself, the Foxglove desktop app installed and signed in to your account, and Tailscale logged in to the same network as the robot computer. Then, on the laptop:

```bash
git clone https://github.com/AtharvaBhorpe/elbo_lerobot.git && cd elbo_lerobot
pixi install -e desk
cp local.env.example local.env   # set ELBO_ROBOT, HF_USER and ELBO_FOXGLOVE_LAYOUT
pixi run -e desk foxglove
```

Import `foxglove/elbo_twin.json` once in your Foxglove account and put the layout's id in `local.env` as `ELBO_FOXGLOVE_LAYOUT` before the last command. Then press Teleoperate.

What runs where:

| On the robot computer | On the laptop |
| --- | --- |
| Teleoperate, Record, Replay, the rollout's control loop, Recalibrate | Foxglove, `train`, `serve-policy` |

Datasets go from the robot computer to Hugging Face, and the laptop trains from there (section 4). Any connected laptop can press a button; one stage runs at a time, and another laptop's start is refused until that stage has ended and, if the follower is holding, it has been released.

## 1. Calibrate

Both arms use the Elbo calibrator (from `elbo-description`, on the same LeRobot 0.7.1 as everything else). You move each joint by hand to both stops.
It switches torque off, so support the arm. It rewrites the motors' stored zero and limits and asks before it does.

On the robot computer, the Foxglove server holds both arms' ports while it is idle. The Recalibrate and Align leader buttons (section 2) work while the server runs. Before you run `check-arm` or a calibrate task from a terminal, stop the server with `systemctl --user stop elbo-ui`. Start it again with `systemctl --user start elbo-ui` when you are done. On one computer that runs `pixi run ui` itself, stop `ui` instead.

```bash
pixi run calibrate-follower
```

```bash
pixi run calibrate-leader
```

- The follower's result is stored in `calibration/elbo_tool/` (`elbo.json` and its ROS files). Copy it to the `elbo` ROS workspace's `config/hardware/` if you also use the arm from ROS.
- The leader's result is stored in `calibration/elbo_tool/leader.json` and `calibration/leader.json`. The second step of `calibrate-leader` aligns the leader to the follower, so the same pose on both arms gives the same joint angles.
- Calibrate the follower first. After calibrating the follower again, run `pixi run align-leader` (the Foxglove log says so after Recalibrate follower: press Align leader).
- Old datasets and policies do not fit a follower that was calibrated again.
- After calibrating from a terminal, run `pixi run backup-calibration` (needs `ELBO_SET`). Only a calibration from the Foxglove buttons is backed up by itself, and `restore-calibration` refuses to overwrite a calibration that differs from the backup. A backup takes the whole calibration folder, so it also keeps the calibrator's `*.servo-before.json` files: the values the motors held before each calibration run, saved before its first write, to recover from.
- If a calibration fails, the calibrator writes the previous values back and says per joint whether they hold. Exit code 4 means the restore did not complete, or a joint's memory lock was found closed (its values may not survive a power cycle): its lines name the joints. Fix the cause (cable, power). Then stop the server and run `pixi run check-arm follower`. For a leader, press Align leader instead: it writes the leader's calibration again from its record. `check-arm follower` runs the calibrator's read-only check for a follower that has a record: it compares the calibration stored in each motor with the record and shows alarms, and writes nothing.

The first calibration after the move to LeRobot 0.7.1 (the calibrator has only run against simulated servos on it), on the follower, in this order:

1. Stop the server: `systemctl --user stop elbo-ui`. The steps below open the follower's port, and the server holds it.
2. `pixi run check-arm follower`: the motors must hold the record (exit code 0).
3. `pixi run calibrate-follower --joint gripper`, and decline at the end (anything but `WRITE_CALIBRATION`): it must say the previous calibration was restored and verified.
4. `pixi run calibrate-follower --joint gripper` again, and accept.
5. Switch the arm's power off and on, then `pixi run check-arm follower` again: the motors must hold the new record.
6. Start the server: `systemctl --user start elbo-ui`.

Then press Align leader and run `pixi run backup-calibration`, as after every calibration from a terminal.

## 2. Foxglove: the twin and the buttons

The server runs on the robot computer. Start it once and leave it running (section "On the robot computer" below makes it start with the computer), then open the Foxglove desktop app on it from a laptop:

```bash
pixi run -e robot ui
```

```bash
pixi run -e desk foxglove
```

The second command opens the layout **Elbo twin** from your Foxglove account on the computer `ELBO_ROBOT` names. Import `foxglove/elbo_twin.json` there once and put the layout's id in `local.env`.

- **3D view:** the follower is drawn solid. The ghost on top is the leader, or in replay and rollout the command the follower gets.
- **While no stage runs,** both arms are shown as you move them by hand, and nothing is written to a motor. This is the check after a calibration: the model must stand like the arm, and with both arms in the same pose the two models must overlap.
- **Buttons** run the same tasks as sections 3 and 4: Teleoperate, and one tab each for Record, Replay, Train and Rollout. Edit the request beside a button first (dataset name, task text, episodes, policy). The server checks what you type: the dataset name takes letters, digits, `_`, `-` and `.`, and starts with a letter or digit; the task text takes letters, digits, spaces and `. , - _` (up to 200 characters); numbers must be in a sensible range.
- **Train** only works on a computer that has the `train` task (the `default` environment). On the robot computer it is refused; train on the laptop from a terminal (section 4).
- **Rollout** needs the laptop's policy server: run `serve-policy` there and paste the request it prints beside the button (section 4).
- **Recalibrate follower / leader** need `RECALIBRATE` typed between the quotes of the request, because the old calibration stops fitting datasets and policies. The calibrator's questions appear in the log; type the answer beside the Answer button and press it (only during a recalibration; printable text, up to 100 characters). When the arm's record has changed at the end, the new calibration is backed up to the private calibration repository, also when the calibrator wrote it and then failed to switch the torque off (exit code 1). If the calibrator ends with exit code 4, or Stop ends it with a signal, the log says that the restore of the previous calibration did not complete or may not have completed. The calibrator's lines above it name the joints. The log also says what to do: for the follower, stop the server and run `pixi run check-arm follower`; for the leader, press Align leader.
- **One stage at a time.** Another start is refused with "Press Stop first", from any laptop, and any connected laptop may press Stop. Stop ends the running stage; the server writes nothing to a motor, but the stage's own end may. Ending Teleoperate or Record with Stop lets the follower go slack (those stages switch its torque off when they end): support it first. After Rollout or Replay it holds until Release. If the stage does not end, press Stop once more after 2 seconds: it sends SIGTERM, and the time after that it kills the stage. During a recalibration, wait 15 seconds: after Stop the calibrator puts the previous calibration back, and a harder stop can cut that short. While recording, the first Stop finishes and saves the dataset (the next one interrupts it), and Next episode / Redo episode do what the arrow keys do in a terminal.
- **When a stage ends,** what the follower does depends on the stage. Teleoperate and Record switch its motors off, so it goes slack: support it before pressing Stop, and before the last episode of a recording ends. Replay and Rollout leave it powered at its last pose. After every stage that used the arms the server reads the follower's torque (nothing is written): any motor still on, for example after a stage that crashed or was killed, or a follower that does not answer, and the status says `holding`.
- **Release** is the only button that lets a holding follower go slack, and it works only while the status says `holding` and no stage runs. Support the follower first, then press it. Nothing else starts while the follower is holding. If Release fails because the motors have no power or the port cannot be opened, the log says so and the follower is still counted as holding until the server can read it.
- **Record continues** a dataset that already exists, here or on Hugging Face, unless it was recorded with another video codec.
- **Replay** shows the live wrist camera, and in its tab the episode's recorded video playing in step, so you can compare the two. If the dataset is not on this computer it is downloaded first; the status shows that as a state. When it ends the follower holds its last pose: support it, then press Release.
- The stage's output is in the Log panel, its state and your datasets in the status panel (episodes, and whether each is fully on Hugging Face), and the training loss in the Train tab.

Every task also works from a terminal as below, without `ui` running; it then serves the 3D view itself. Stop `ui` before running a task in a terminal, because both need the arms' ports.

### On the robot computer

On the computer the arm is plugged into, the server can start with the computer, so nobody has to log in. Install it once:

```bash
pixi run -e robot install-service
```

It installs a systemd user unit that runs `pixi run -e robot ui`, with `~/.pixi/bin` on its `PATH` for the stages it starts. While idle the server never writes to a motor.

- **Update:** `pixi run -e robot update` refuses while the server runs a stage (stop the stage first). The server names the running stage in `.elbo-ui.stage` in this folder; if the server crashed and left that file behind, the refusal names it: delete it and run `update` again. Otherwise it stops the server, pulls this repository (`git pull --ff-only`), installs the `robot` environment, installs the unit file again if it changed, and starts the server again. If the pull or an install fails, the server still starts again with the code that is there, and the task ends with an error. It also ends with an error if the server does not start.
- **Log:** `journalctl --user -u elbo-ui -f`. If the server exits because there is no calibration on this computer, or because `ELBO_UI_HOST` names every address, the service is not restarted; fix the cause and run `systemctl --user restart elbo-ui`. A name in `ELBO_UI_HOST` that does not resolve yet (Tailscale still starting) is retried every 5 seconds.
- **Lingering:** a user service only starts at boot if the user is allowed to linger. Check with `loginctl show-user $USER -p Linger`; it must read `Linger=yes`. If it reads `no`, an administrator runs `sudo loginctl enable-linger $USER`.
- **Stopping the service during a stage** (`systemctl --user stop elbo-ui`, a reboot) ends that stage: the server ends it the way Stop does (a recording finishes and uploads; a stage already told to stop is not told again) and waits up to 120 seconds for it, also for what the stage does after its process ends (the torque read, a calibration backup, a stamp upload). Pressing Ctrl-C or stopping the service again during that wait is ignored, and the log says so. After a rollout or replay, or a stage that did not end in time, the follower stays powered; when the server is back the status says `holding`. Support the arm and press Release.

## 3. Teleoperate

Put both arms in the same pose first. When teleoperation starts, the follower moves to the leader's pose at once. When it ends, the follower's motors switch off and it goes slack: support it.

```bash
pixi run teleoperate
```

Foxglove shows the wrist camera either way. To see it in the Rerun viewer as well:

```bash
pixi run teleoperate-cameras
```

The follower's position gain is 32 (the servo's factory value, set in `plugin/lerobot_robot_elbo/elbo.py`). If it buzzes, lower it there; LeRobot's own default is 16.

## 4. Record, train, roll out

Record runs on the robot computer, train and the policy server on the laptop. Datasets live on Hugging Face under `$HF_USER/<name>`.

```bash
pixi run -e robot record "Pick up the cube and place it in the bin" cube_to_bin 10
```

```bash
pixi run -e desk train cube_to_bin act
```

```bash
pixi run -e desk serve-policy cube_to_bin act
```

- **Datasets:** `record` writes `datasets/<name>` on the robot computer and uploads it to `$HF_USER/<name>` (log in once with `pixi run -e robot hf auth login`; `HF_USER` is set in `local.env`). A dataset also carries a stamp of the calibration it was recorded with. If the upload fails, the recording stays and the status says it is not uploaded. `pixi run -e robot free-space <name>` deletes the local copy, and only if it is fully uploaded, calibration stamp included (a stamp Hugging Face lacks is uploaded first). When a recording ends, by its episode count or by Stop, the follower goes slack. `replay` and a continued `record` download the dataset again when it is not there. A new recording (`resume` false) under a name that Hugging Face already has is refused, because LeRobot would upload over that dataset. It is also refused when Hugging Face cannot be reached. To add episodes to that dataset, press Record in Foxglove (it downloads the dataset first), or download it with `hf download $HF_USER/<name> --repo-type dataset --local-dir datasets/<name>` and record with `resume` true. A dataset recorded with another video codec is not continued. `replay` and `rollout` warn when the calibration has changed since the dataset was recorded; they still start.
- **Train** reads the dataset from Hugging Face; checkpoints go to `outputs/train/<policy>_<name>`. It also takes `diffusion` and `smolvla`. `pixi run -e desk train-dashboard` shows the training curves.
- **Training curves stay on the laptop.** LeRobot 0.7.1 tracks every run with Trackio and would sync it to a Hugging Face Space of the logged-in account; `train` and `train-resume` pass `--trackio.push_to_hub=false`, so runs stay in Trackio's local database. To put the project on a private Space afterwards (logged in with `pixi run -e desk hf auth login`): `pixi run -e desk trackio sync --project elbo_lerobot --space-id <your account>/elbo-trackio --private`. To sync every run while it trains, change `--trackio.push_to_hub=false` to `true` in both tasks in `pixi.toml`; without `--trackio.space_id` LeRobot then uses the private Space `<your account>/lerobot-trackio`.
- **Roll out through the policy server.** `serve-policy <name> [policy] [checkpoint]` (policy `act` or `smolvla`, checkpoint `last` by default) listens on the laptop's Tailscale address and prints a request. Paste it beside the Rollout button in Foxglove. The robot computer runs the control loop and asks the laptop for actions. SmolVLA needs the task text: the instruction the dataset was recorded with. Diffusion cannot be rolled out through the policy server. A policy can move a joint at most 5 degrees per step, whatever it asks for.
> [!WARNING]
> After a rollout or a replay the follower holds. However it ends (it finished, someone pressed Stop, the laptop or the network was lost), the follower keeps its motors on and holds its position, and the status shows `holding`. Nothing else starts until a person supports the arm and presses Release; that is the only thing that makes a holding follower slack. Stop does not. If the server starts and finds the follower powered, it starts in `holding`. A rollout that never switched the follower on (no policy server answered) leaves it as it was. Support the arm before pressing Release.

- `pixi run -e robot replay cube_to_bin 0` replays one recorded episode on the follower; afterwards it holds its last pose.

On one computer with the arm plugged in (`default`), the same tasks run without `-e`, and `pixi run rollout <name> <server> [policy] [task] [duration]` is what the Rollout button runs; `server` is the laptop that runs `serve-policy`.

## Tested and not tested

Run so far:

- The test suite, on a laptop in the `default`, `robot` and `desk` environments, with LeRobot 0.7.1.
- On the Raspberry Pi 4 (Ubuntu, aarch64), with LeRobot 0.7.0, before the move to 0.7.1: installing the `robot` environment, importing PyTorch and LeRobot, and the test suite. To be repeated with 0.7.1.
- The calibrator on LeRobot 0.7.1, against simulated servos only (in the `elbo` repository); here, its help text.

Not tested yet:

- The Raspberry Pi checks above with LeRobot 0.7.1, rustypot 1.16.0 and datasets 5.2.0.
- The calibrator on LeRobot 0.7.1 with the arm: its read-only check, a declined and an accepted calibration, and the restore (see section 1 for the order).
- Every stage with the arm plugged into the Raspberry Pi: teleoperate, record at 30 frames per second, replay, rollout and recalibrate.
- The service at boot, and `update`.
- Uploading to and downloading from Hugging Face, and the refusal of a new recording under a name Hugging Face already has.
- The policy server with a real checkpoint (ACT and SmolVLA), and training with LeRobot 0.7.1 (runs kept local by Trackio).
- The hold when the laptop or Wi-Fi is lost during a rollout, the hold after a replay, and the Release button.
- Stop's SIGTERM and kill, the torque read after a stage that crashed, and stopping the service during a recording.
- Using the arm from a second laptop, and two laptops at once.
- The same stages with the arm plugged into a laptop (`default`): the earlier runs on such a laptop (calibration, teleoperation, a two-episode recording and its replay from a terminal, and a Train stage from the Foxglove buttons) came before datasets moved to Hugging Face and the rollout was rebuilt, so they are not counted as tested for this version.
- Action turnaround of a rollout, measured on the Pi: not measured yet. (To be filled in: seconds from an observation sent to the action received.)

## License

[Apache-2.0](LICENSE). Elbo is derived from the NormaCore ElRobot; see the [elbo](https://github.com/AtharvaBhorpe/elbo) repository for the attribution.
