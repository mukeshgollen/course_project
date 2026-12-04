"""Animate one episode."""
import argparse
import matplotlib
from pursuit_evasion.config import Config
from pursuit_evasion.run_eval import episode, MAPS


def animate(log, cfg, out=None, stride=2):
    """Draw the episode; save to gif/mp4 if out is given, else show."""
    if out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
    from matplotlib.patches import Circle
    env, U, E, D = log["env"], log["U"], log["E"], log["D"]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set(xlim=(0, cfg.size), ylim=(0, cfg.size), aspect="equal")
    for x, y, r in env.obs:
        ax.add_patch(Circle((x, y), r, color="0.5"))
    ax.add_patch(Circle(env.goal, cfg.goal_r, color="g", alpha=0.4))
    pu, = ax.plot([], [], "b-", lw=1.5, label="U")
    pe, = ax.plot([], [], "r-", lw=1.5, label="E")
    pd, = ax.plot([], [], "--", color="orange", lw=1, label="D")
    mu, = ax.plot([], [], "bo")
    me, = ax.plot([], [], "ro")
    md, = ax.plot([], [], "^", color="orange")
    foot = ax.add_patch(Circle((0, 0), cfg.r_D, color="orange", alpha=0.1))
    cap = ax.add_patch(Circle((0, 0), cfg.r_c, color="r", fill=False))
    pl = [ax.plot([], [], "m-", alpha=0.25, lw=1)[0] for _ in range(cfg.K)]
    title = ax.set_title("")
    ax.legend(loc="upper right", fontsize=8)

    def update(i):
        """Update artists for frame i."""
        pu.set_data(U[:i + 1, 0], U[:i + 1, 1])
        pe.set_data(E[:i + 1, 0], E[:i + 1, 1])
        pd.set_data(D[:i + 1, 0], D[:i + 1, 1])
        mu.set_data([U[i, 0]], [U[i, 1]])
        me.set_data([E[i, 0]], [E[i, 1]])
        md.set_data([D[i, 0]], [D[i, 1]])
        foot.center, cap.center = D[i], E[i]
        p = log["preds"].get(i)
        for k, ln in enumerate(pl):
            ln.set_data(*(p[k].T if p is not None else ([], [])))
        title.set_text(f"{log['predictor']} | {log['map']} | {log['enemy']} | t={i * cfg.dt:.1f}s"
                       + (f" | {log['result']}" if i == len(U) - 1 else ""))
        return [pu, pe, pd, mu, me, md, foot, cap, title, *pl]

    frames = list(range(0, len(U), stride)) + [len(U) - 1]
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 * cfg.dt * stride, blit=False)
    if out:
        fps = int(1 / (cfg.dt * stride))
        anim.save(out, writer=FFMpegWriter(fps=fps) if out.endswith(".mp4") else PillowWriter(fps=fps))
        print(f"saved {out} ({log['result']})")
    else:
        plt.show()


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictor", default="lstm", choices=["none", "const_vel", "lstm", "oracle", "diffusion"])
    ap.add_argument("--map", default="corridor", choices=MAPS)
    ap.add_argument("--enemy", default=None, choices=["pursue", "intercept", "patrol", "mixed"])
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--render", default=None, help="output .gif or .mp4")
    a = ap.parse_args()
    cfg = Config()
    animate(episode(cfg, a.predictor, a.seed, a.map, a.enemy), cfg, a.render)


if __name__ == "__main__":
    main()
