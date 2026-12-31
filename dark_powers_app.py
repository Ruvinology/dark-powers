"""Dark Powers: the app window.

Keep this file in the same folder as dark_powers.py, force_field.wav and
dark_powers.ico. Run it once, then click "Add icon to desktop": after that
you can open the app from the desktop, without PyCharm.
"""
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

FOLDER = Path(__file__).resolve().parent
PROGRAM = FOLDER / "dark_powers.py"
ICON = FOLDER / "dark_powers.ico"
SETTINGS = FOLDER / "app_settings.json"
CLIPS = Path.home() / "Videos" / "Dark powers"
WINDOWS = sys.platform == "win32"

BACK, PANEL, TEXT, SOFT = "#0d0f12", "#171a20", "#eef1f4", "#9aa3ad"
COLORS = {"Green": ("1", "#1eff46"), "Red": ("2", "#ff3b36"),
          "Purple": ("3", "#a04bff"), "Blue": ("4", "#2f8dff")}
MOVES = (("Charge", "Elbow bent, open hand up"),
         ("Blast", "Push your open hand out to the side"),
         ("Shield", "Cross your forearms, hands open"),
         ("Storm", "Raise both arms high"),
         ("Vanish", "Make a fist (two for shield or storm)"))
KEYS = "r  record      m  sound      f  full screen      1-4  color      q  quit"
LIBRARIES = {"cv2": "opencv-python", "torch": "torch", "ultralytics": "ultralytics"}
EXTRAS = {"mediapipe": "mediapipe", "sounddevice": "sounddevice",
          "imageio_ffmpeg": "imageio-ffmpeg"}


def python(window=False):
    """The Python of this project. On Windows, pythonw opens no black window."""
    here = Path(sys.executable)
    if WINDOWS:
        wanted = here.with_name("pythonw.exe" if window else "python.exe")
        if wanted.exists():
            return str(wanted)
    return str(here)


def missing(libraries):
    return [name for module, name in libraries.items()
            if importlib.util.find_spec(module) is None]


def load_settings():
    settings = {"color": "Green", "volume": 60, "shield": 100, "camera": 1, "status": True}
    try:
        saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
        settings.update({k: v for k, v in saved.items()
                         if k in settings and type(v) is type(settings[k])})
    except (OSError, ValueError, AttributeError):
        pass   # first start, or a damaged file: use the normal settings
    if settings["color"] not in COLORS:
        settings["color"] = "Green"
    settings["volume"] = min(100, max(0, settings["volume"]))
    settings["shield"] = min(200, max(0, settings["shield"]))
    settings["camera"] = min(4, max(1, settings["camera"]))
    return settings


def make_shortcut():
    """Ask Windows to put an icon on the desktop. Returns an error text or ''."""
    script = ("$d=[Environment]::GetFolderPath('Desktop');"
              "$s=(New-Object -ComObject WScript.Shell).CreateShortcut("
              "(Join-Path $d 'Dark Powers.lnk'));"
              "$s.TargetPath=$env:DP_PYTHON;"
              "$s.Arguments='\"'+$env:DP_APP+'\"';"
              "$s.WorkingDirectory=$env:DP_FOLDER;"
              "if(Test-Path $env:DP_ICON){$s.IconLocation=$env:DP_ICON};"
              "$s.Save()")
    places = {"DP_PYTHON": python(window=True), "DP_APP": str(Path(__file__).resolve()),
              "DP_FOLDER": str(FOLDER), "DP_ICON": str(ICON)}
    try:
        done = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                              env={**os.environ, **places}, capture_output=True, text=True,
                              timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        return "" if done.returncode == 0 else done.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as problem:
        return str(problem)


class App:
    def __init__(self, window):
        self.window = window
        self.running = None      # the powers program, while it is open
        self.lines = []          # what it printed
        self.ready = False
        saved = load_settings()
        self.color = tk.StringVar(value=saved["color"])
        self.volume = tk.IntVar(value=saved["volume"])
        self.shield = tk.IntVar(value=saved["shield"])
        self.camera = tk.IntVar(value=saved["camera"])
        self.status = tk.BooleanVar(value=saved["status"])
        # bigger on sharp screens, but never taller than the screen
        self.scale = min(window.winfo_fpixels("1i") / 96,
                         (window.winfo_screenheight() - 100) / 720)
        window.tk.call("tk", "scaling", self.scale * 96 / 72)
        window.title("Dark Powers")
        window.configure(bg=BACK)
        window.resizable(False, False)
        if WINDOWS and ICON.exists():
            window.iconbitmap(str(ICON))
        self.build()
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.animate()

    def px(self, size):
        return int(size * self.scale)

    # ---- the window ----------------------------------------------------

    def build(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Dark.Horizontal.TScale", background=PANEL, troughcolor="#2a2f38",
                        bordercolor=PANEL, lightcolor="#59616d", darkcolor="#59616d")
        style.configure("Dark.TCombobox", fieldbackground="#2a2f38", background="#2a2f38",
                        foreground=TEXT, arrowcolor=TEXT, bordercolor="#3a414c")
        style.map("Dark.TCombobox", fieldbackground=[("readonly", "#2a2f38")],
                  foreground=[("readonly", TEXT)])
        wide = self.px(720)
        self.art = tk.Canvas(self.window, width=wide, height=self.px(150), bg=BACK,
                             highlightthickness=0)
        self.art.pack()
        middle = tk.Frame(self.window, bg=BACK)
        middle.pack(fill="x", padx=self.px(20))
        left, right = self.panel(middle, "Moves"), self.panel(middle, "Settings")
        left.pack(side="left", fill="both", expand=True, padx=(0, self.px(6)))
        right.pack(side="left", fill="both", expand=True, padx=(self.px(6), 0))
        for name, move in MOVES:
            tk.Label(left, text=name, bg=PANEL, fg=TEXT, anchor="w",
                     font=("Segoe UI", 11, "bold")).pack(fill="x")
            tk.Label(left, text=move, bg=PANEL, fg=SOFT, anchor="w",
                     font=("Segoe UI", 10)).pack(fill="x", pady=(0, self.px(5)))
        self.build_settings(right)

        self.start_button = tk.Button(self.window, text="START", command=self.start, bd=0,
                                      highlightthickness=0,
                                      font=("Segoe UI", 16, "bold"), cursor="hand2",
                                      padx=self.px(20), pady=self.px(8))
        self.start_button.pack(fill="x", padx=self.px(20), pady=(self.px(14), self.px(6)))
        self.message = tk.Label(self.window, text="", bg=BACK, fg=SOFT, font=("Segoe UI", 10),
                                wraplength=self.px(670), justify="center")
        self.message.pack(fill="x", padx=self.px(20))
        bottom = tk.Frame(self.window, bg=BACK)
        bottom.pack(fill="x", padx=self.px(20), pady=(self.px(6), self.px(4)))
        self.link(bottom, "Open my clips", self.open_clips).pack(side="left")
        if WINDOWS:
            self.link(bottom, "Add icon to desktop", self.add_icon).pack(side="right")
        tk.Label(self.window, text=f"While it runs:   {KEYS}", bg=BACK, fg=SOFT,
                 font=("Segoe UI", 9)).pack(pady=(self.px(4), 0))
        tk.Label(self.window, text="Warning: flashing lights. Do not use it around anyone "
                 "who is sensitive to them.", bg=BACK, fg="#d8b45a",
                 font=("Segoe UI", 9)).pack(pady=(self.px(2), self.px(12)))
        self.color.trace_add("write", lambda *_: self.recolor())
        self.recolor()

    def panel(self, parent, title):
        frame = tk.Frame(parent, bg=PANEL, padx=self.px(16), pady=self.px(12))
        tk.Label(frame, text=title, bg=PANEL, fg=SOFT, anchor="w",
                 font=("Segoe UI", 10)).pack(fill="x", pady=(0, self.px(6)))
        return frame

    def link(self, parent, text, action):
        return tk.Button(parent, text=text, command=action, bg="#242932", fg=TEXT, bd=0,
                         highlightthickness=0, activebackground="#323945", activeforeground=TEXT, cursor="hand2",
                         font=("Segoe UI", 10), padx=self.px(12), pady=self.px(5))

    def build_settings(self, frame):
        def label(text):
            tk.Label(frame, text=text, bg=PANEL, fg=TEXT, anchor="w",
                     font=("Segoe UI", 11, "bold")).pack(fill="x")

        label("Color")
        row = tk.Frame(frame, bg=PANEL)
        row.pack(fill="x", pady=(self.px(3), self.px(9)))
        self.chips = {}
        for name, (_, shade) in COLORS.items():
            chip = tk.Radiobutton(row, text=name, value=name, variable=self.color,
                                  indicatoron=False, bg="#242932", fg=shade, bd=0,
                                  highlightthickness=0,
                                  selectcolor="#3a414c", activebackground="#323945",
                                  activeforeground=shade, font=("Segoe UI", 10, "bold"),
                                  padx=self.px(10), pady=self.px(4), cursor="hand2")
            chip.pack(side="left", padx=(0, self.px(5)))
        for text, variable, most in (("Sound", self.volume, 100),
                                     ("Shield sound", self.shield, 200)):
            line = tk.Frame(frame, bg=PANEL)
            line.pack(fill="x")
            tk.Label(line, text=text, bg=PANEL, fg=TEXT,
                     font=("Segoe UI", 11, "bold")).pack(side="left")
            number = tk.Label(line, bg=PANEL, fg=SOFT, font=("Segoe UI", 10))
            number.pack(side="right")

            def show(*_, number=number, variable=variable):
                number.config(text=f"{variable.get()}%")

            variable.trace_add("write", show)
            show()
            ttk.Scale(frame, from_=0, to=most, style="Dark.Horizontal.TScale",
                      value=variable.get(),
                      command=lambda v, variable=variable: variable.set(round(float(v)))
                      ).pack(fill="x", pady=(self.px(2), self.px(8)))
        line = tk.Frame(frame, bg=PANEL)
        line.pack(fill="x", pady=(self.px(2), self.px(6)))
        tk.Label(line, text="Camera", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 11, "bold")).pack(side="left")
        ttk.Combobox(line, textvariable=self.camera, values=(1, 2, 3, 4), width=4,
                     state="readonly", style="Dark.TCombobox").pack(side="right")
        tk.Checkbutton(frame, text="Show hand status in the corner", variable=self.status,
                       bg=PANEL, fg=TEXT, selectcolor="#2a2f38", activebackground=PANEL,
                       activeforeground=TEXT, font=("Segoe UI", 10), anchor="w",
                       bd=0, highlightthickness=0).pack(fill="x")

    def recolor(self):
        shade = COLORS[self.color.get()][1]
        text = "#ffffff" if self.color.get() in ("Purple", "Blue") else "#08110a"
        self.start_button.config(bg=shade, fg=text, activebackground=shade,
                                 activeforeground=text, disabledforeground=text)

    def animate(self):
        """Slow lightning behind the title. Resting while the powers run."""
        if self.running is None:
            wide, high = self.px(720), self.px(150)
            shade = COLORS[self.color.get()][1]
            red, green, blue = (int(shade[i:i + 2], 16) for i in (1, 3, 5))
            dim = "#%02x%02x%02x" % (red // 4, green // 4, blue // 4)
            self.art.delete("all")
            for _ in range(3):
                points, y = [], high * 0.5
                swing = high * 0.16
                for i in range(25):
                    y += random.uniform(-swing, swing) + (high * 0.5 - y) * 0.25
                    points += [wide * i / 24, y]
                self.art.create_line(*points, fill=dim, width=self.px(5), joinstyle="round")
                self.art.create_line(*points, fill=shade, width=1)
            self.art.create_text(wide / 2, high * 0.46, text="DARK POWERS", fill=TEXT,
                                 font=("Segoe UI", 34, "bold"))
            self.art.create_text(wide / 2, high * 0.78, fill=SOFT, font=("Segoe UI", 11),
                                 text="Stand back so the camera sees both arms and hands")
        self.window.after(450, self.animate)

    # ---- running the powers --------------------------------------------

    def command(self):
        command = [python(), "-u", str(PROGRAM), "--camera", str(self.camera.get() - 1),
                   "--color", COLORS[self.color.get()][0],
                   "--volume", f"{self.volume.get() / 100:.2f}",
                   "--shield-volume", f"{self.shield.get() / 100:.2f}"]
        return command if self.status.get() else command + ["--hide-status"]

    def start(self):
        if self.running:
            return
        lost = missing(LIBRARIES)
        if not PROGRAM.exists():
            return self.say("dark_powers.py is missing. Put it in the same folder as this app.",
                            True)
        if lost:
            return self.say("Something is not installed. In PyCharm's terminal, run:\n"
                            f"pip install {' '.join(lost)}", True)
        self.save()
        self.lines, self.ready = [], False
        try:
            self.running = subprocess.Popen(
                self.command(), cwd=FOLDER, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as problem:
            self.running = None
            return self.say(f"Could not start: {problem}", True)
        self.start_button.config(state="disabled", text="LOADING THE AI...")
        self.say("This can take half a minute, and longer the first time.")
        threading.Thread(target=self.listen, args=(self.running,), daemon=True).start()
        self.watch()

    def listen(self, program):
        """Collect what the program prints (in the background)."""
        for line in program.stdout:
            line = line.strip()
            if line == "READY":
                self.ready = True
            elif line:
                self.lines.append(line)

    def watch(self):
        """Look a few times a second whether the program is ready or closed."""
        if self.running.poll() is None:
            if self.ready and self.window.state() == "normal":
                self.window.withdraw()   # make room for the powers
            self.window.after(200, self.watch)
            return
        failed = not self.ready
        self.running = None
        self.start_button.config(state="normal", text="START")
        self.window.deiconify()
        self.window.lift()
        self.window.after(150, lambda: self.report(failed))

    def report(self, failed):
        """After closing: say what went wrong, or what was saved."""
        try:
            (FOLDER / "app_log.txt").write_text("\n".join(self.lines), encoding="utf-8")
        except OSError:
            pass
        if failed:
            last = self.lines[-1] if self.lines else "It closed without saying why."
            return self.say(f"It could not start: {last}\nMore details are in app_log.txt.", True)
        notes = [line for line in self.lines
                 if line.startswith(("Sound is off", "Finger tracking is off", "No shield sound",
                                     "The webcam stopped", "Could not"))]
        clips = sum(line.startswith("Saved:") for line in self.lines)
        if notes:
            self.say("\n".join(dict.fromkeys(notes)), True)
        elif clips:
            self.say(f"Saved {clips} clip{'s' if clips > 1 else ''}. "
                     "Click Open my clips to watch.")
        else:
            self.say("")

    def say(self, text, problem=False):
        self.message.config(text=text, fg="#ff9d8a" if problem else SOFT)

    # ---- buttons -------------------------------------------------------

    def open_clips(self):
        try:
            CLIPS.mkdir(parents=True, exist_ok=True)
            if WINDOWS:
                os.startfile(CLIPS)
            else:
                subprocess.Popen(["xdg-open", str(CLIPS)])
        except OSError as problem:
            self.say(f"Could not open {CLIPS}: {problem}", True)

    def add_icon(self):
        problem = make_shortcut()
        if problem:
            self.say(f"Could not add the icon: {problem}", True)
        else:
            self.say("Done! Look for Dark Powers on your desktop.")

    def save(self):
        settings = {"color": self.color.get(), "volume": self.volume.get(),
                    "shield": self.shield.get(), "camera": self.camera.get(),
                    "status": self.status.get()}
        try:
            SETTINGS.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        except OSError:
            pass   # the app works without saved settings

    def close(self):
        if self.running and not messagebox.askyesno(
                "Dark Powers", "The powers are still starting. Close anyway?"):
            return
        self.save()
        if self.running:
            self.running.terminate()
        self.window.destroy()


def main():
    if WINDOWS:   # sharp text, and our own icon in the taskbar
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DarkPowers.App")
        except (AttributeError, OSError):
            pass
    window = tk.Tk()
    app = App(window)
    extras = missing(EXTRAS)
    if extras:
        app.say("For all the powers and sounds, run this in PyCharm's terminal:\n"
                f"pip install {' '.join(extras)}", True)
    window.mainloop()


if __name__ == "__main__":
    main()
