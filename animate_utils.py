"""
Shared animation code: draws the plate as a square, the ball as a moving dot
with a fading trail, and two small bars showing the current plate tilt
(alpha_x, alpha_y) as the episode plays. Used by both preview_env.py (before
training) and watch_trained.py (after training).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def animate_episode(history, plate_half_size, alpha_limit, title="", save_path=None, fps=20, max_frames=150):
    t_full = np.array(history["t"])
    x_full = np.array(history["x"]) * 100   # m -> cm for display
    y_full = np.array(history["y"]) * 100
    ax_cmd_full = np.array(history["alpha_x"])
    ay_cmd_full = np.array(history["alpha_y"])

    # Subsample so long episodes don't take forever to render/save - matplotlib
    # redraws every element (including text) on every single frame, so frame
    # count matters a lot more than you'd expect. This keeps the animation
    # close to real-time speed by adjusting the frame interval to match the
    # actual time gap between the points we kept.
    n_full = len(t_full)
    stride = max(1, n_full // max_frames)
    t, x, y = t_full[::stride], x_full[::stride], y_full[::stride]
    ax_cmd, ay_cmd = ax_cmd_full[::stride], ay_cmd_full[::stride]
    dt_between_frames = (t_full[1] - t_full[0]) * stride if n_full > 1 else 1 / fps
    playback_interval_ms = dt_between_frames * 1000

    half = plate_half_size * 100
    trail_len = 25  # how many past points to show fading behind the ball

    fig, (ax_plate, ax_tilt) = plt.subplots(
        1, 2, figsize=(10, 5), gridspec_kw={"width_ratios": [2, 1]}
    )

    # --- Left panel: top-down view of the plate ---
    ax_plate.add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, fill=False, edgecolor="black", linewidth=2))
    ax_plate.set_xlim(-half * 1.3, half * 1.3)
    ax_plate.set_ylim(-half * 1.3, half * 1.3)
    ax_plate.set_aspect("equal")
    ax_plate.set_title(title or "Ball position (top-down)")
    ax_plate.set_xlabel("x (cm)")
    ax_plate.set_ylabel("y (cm)")

    trail_line, = ax_plate.plot([], [], color="tab:blue", alpha=0.4, linewidth=1.5)
    ball_dot, = ax_plate.plot([], [], "o", color="tab:red", markersize=14)
    time_text = ax_plate.text(0.02, 0.96, "", transform=ax_plate.transAxes, va="top")

    # --- Right panel: current commanded tilt, as two horizontal bars ---
    ax_tilt.set_xlim(-alpha_limit * 1.2, alpha_limit * 1.2)
    ax_tilt.set_ylim(-1, 2)
    ax_tilt.set_yticks([0, 1])
    ax_tilt.set_yticklabels(["alpha_x", "alpha_y"])
    ax_tilt.axvline(0, color="gray", linewidth=0.8)
    ax_tilt.set_title("Commanded plate tilt (rad)")
    ax_tilt.set_xlabel("radians")

    bar_ax, = ax_tilt.barh([0], [0], height=0.5, color="tab:orange")
    bar_ay, = ax_tilt.barh([1], [0], height=0.5, color="tab:green")

    def init():
        trail_line.set_data([], [])
        ball_dot.set_data([], [])
        bar_ax.set_width(0)
        bar_ay.set_width(0)
        time_text.set_text("")
        return trail_line, ball_dot, bar_ax, bar_ay, time_text

    def update(frame):
        start = max(0, frame - trail_len)
        trail_line.set_data(x[start:frame + 1], y[start:frame + 1])
        ball_dot.set_data([x[frame]], [y[frame]])
        bar_ax.set_width(ax_cmd[frame])
        bar_ay.set_width(ay_cmd[frame])
        time_text.set_text(f"t = {t[frame]:.2f} s")
        return trail_line, ball_dot, bar_ax, bar_ay, time_text

    anim = animation.FuncAnimation(
        fig, update, frames=len(t), init_func=init, blit=False, interval=playback_interval_ms
    )

    plt.tight_layout()

    if save_path:
        print(f"Rendering {len(t)} frames to {save_path} — this can take 10-60s, please wait...")
        anim.save(save_path, writer="pillow", fps=1000 / playback_interval_ms)
        print(f"Saved animation to {save_path}")
    else:
        plt.show()

    plt.close(fig)  # release the figure - without this, repeated calls (e.g. batch_evaluate.py)
                     # can leave the process hanging on Windows instead of returning to the prompt

    return anim
