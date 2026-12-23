"""Play an RLBench task and show the front and CoMET side cameras live.
Usage: python watch_cameras.py [task] [episodes] [--shadows]
--shadows uses CoMET's own renderer: closer to its real images, but much slower."""
import sys
import tkinter as tk

from PIL import Image, ImageTk
from pyrep.const import RenderMode
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.utils import name_to_task_class

from src.running.bt_runner import capture_camera_rgb, get_or_create_side_camera

args = [a for a in sys.argv[1:] if a != "--shadows"]
render = RenderMode.OPENGL3 if "--shadows" in sys.argv else RenderMode.OPENGL
task_name = args[0] if args else "basketball_in_hoop"
episodes = int(args[1]) if len(args) > 1 else 1
SIZE = 340  # width of each picture in the window

# Only the front camera is switched on; the side camera is added below.
cfg = ObservationConfig()
cfg.set_all_high_dim(False)
cfg.front_camera.rgb = True
cfg.front_camera.image_size = (256, 256)
cfg.front_camera.render_mode = render

env = Environment(MoveArmThenGripper(JointVelocity(), Discrete()),
                  obs_config=cfg, headless=False)
env.launch()
try:
    task = env.get_task(name_to_task_class(task_name))
    side_camera = get_or_create_side_camera(env._scene)
    side_camera.set_render_mode(render)

    window = tk.Tk()
    window.title("Front and side cameras")
    window.geometry("+1040+40")
    window.attributes("-topmost", True)
    labels = {}
    for name in ("Front", "Side"):
        tk.Label(window, text=name).pack()
        labels[name] = tk.Label(window)
        labels[name].pack()

    def show(name, rgb):
        photo = ImageTk.PhotoImage(Image.fromarray(rgb).resize((SIZE, SIZE)))
        labels[name].configure(image=photo)
        labels[name].image = photo  # keep a reference so it isn't discarded

    def on_step(obs):
        show("Front", obs.front_rgb)
        show("Side", capture_camera_rgb(side_camera))
        window.update()

    for i in range(episodes):
        print(f"Episode {i + 1}/{episodes}", flush=True)
        task.get_demos(1, live_demos=True, callable_each_step=on_step)
    print("Done", flush=True)
finally:
    env.shutdown()
