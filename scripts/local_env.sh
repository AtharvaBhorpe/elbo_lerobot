# Sourced by pixi on activation: loads this machine's devices from local.env.
# Without local.env the placeholders below make a task fail with a path that says what to set.
if [ -f "$PIXI_PROJECT_ROOT/local.env" ]; then
  set -a
  . "$PIXI_PROJECT_ROOT/local.env"
  set +a
fi
export ELBO_FOLLOWER_PORT="${ELBO_FOLLOWER_PORT:-/dev/serial/by-id/SET_ELBO_FOLLOWER_PORT_IN_local.env}"
export ELBO_LEADER_PORT="${ELBO_LEADER_PORT:-/dev/serial/by-id/SET_ELBO_LEADER_PORT_IN_local.env}"
export ELBO_WRIST_CAM="${ELBO_WRIST_CAM:-/dev/v4l/by-id/SET_ELBO_WRIST_CAM_IN_local.env}"
export ELBO_CAMERAS="${ELBO_CAMERAS:-{wrist: {type: opencv, index_or_path: $ELBO_WRIST_CAM, width: 640, height: 480, fps: 30, fourcc: MJPG\}\}}"
export ELBO_FOXGLOVE_LAYOUT="${ELBO_FOXGLOVE_LAYOUT:-}"
export ELBO_CALIBRATION_DIR="${ELBO_CALIBRATION_DIR:-$PIXI_PROJECT_ROOT/calibration}"
export ELBO_CALIBRATION_REPO="${ELBO_CALIBRATION_REPO:-$HOME/Projects/elbo_calibration}"
export ELBO_ROBOT="${ELBO_ROBOT:-127.0.0.1}"
