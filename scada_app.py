import os
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from plc_sim import CiderSqueezyPLC


class CiderScadaApp:
    def __init__(self, root):
        self.root = root
        self.root.title("App")
        self.root.geometry("920x620")

        self.plc = CiderSqueezyPLC(
            data_dir="data",
            ckpt_path="checkpoints/cider_cnn_ckpt.pth",
            img_size=128,
        )
        self.running_timer = None
        self.photo_refs = []  # Evita que Python borre imágenes de tkinter

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)

        self.tab_main = ttk.Frame(self.notebook)
        self.tab_proc1 = ttk.Frame(self.notebook)
        self.tab_proc2 = ttk.Frame(self.notebook)
        self.tab_stats = ttk.Frame(self.notebook)
        self.tab_plc = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_main, text="1. Main Window")
        self.notebook.add(self.tab_proc1, text="2. Process: AI & Sorting")
        self.notebook.add(self.tab_proc2, text="3. Process: Press & Tank")
        self.notebook.add(self.tab_stats, text="4. Statistics")
        self.notebook.add(self.tab_plc, text="5. PLC Simulation")

        self._build_main_window()
        self._build_process1_window()
        self._build_process2_window()
        self._build_statistics_window()
        self._build_plc_sim_window()

        self.refresh_ui()

    # 1. Main Window
    def _build_main_window(self):
        f = self.tab_main

        style = ttk.Style()
        style.configure("Big.TButton", font=("Arial", 12, "bold"), padding=(24, 14))
        style.configure("Big.TCheckbutton", font=("Arial", 11))

        ttk.Label(f, text="SUPER SPEEDY CIDER SQUEEZY 6000", font=("Arial", 18, "bold")).pack(pady=(26, 20))

        ctrl = ttk.LabelFrame(f, text="Master Controls", padding=20)
        ctrl.pack(fill="x", padx=60, pady=10)

        btn_row = ttk.Frame(ctrl)
        btn_row.pack(anchor="center", pady=10)

        buttons = [
            ("START LINE", self.on_start),
            ("STOP LINE", self.on_stop),
            ("RESET BATCH", self.on_reset),
        ]

        for col, (label, cmd) in enumerate(buttons):
            ttk.Button(
                btn_row,
                text=label,
                command=cmd,
                style="Big.TButton",
                width=16,
            ).grid(row=0, column=col, padx=14, pady=10)

        chk_frame = ttk.Frame(ctrl)
        chk_frame.pack(anchor="center", pady=(12, 4))

        self.bypass_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            chk_frame,
            text="Flim & Flam Mode (Bypass Quality Filter)",
            variable=self.bypass_var,
            command=self.on_toggle_bypass,
            style="Big.TCheckbutton",
        ).pack(anchor="w", pady=4)

        self.loop_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            chk_frame,
            text="Loop Batch (Repeat infinitely)",
            variable=self.loop_var,
            command=self.on_toggle_loop,
            style="Big.TCheckbutton",
        ).pack(anchor="w", pady=4)

        self.lbl_main_status = ttk.Label(f, text="Status: IDLE", font=("Arial", 12, "bold"))
        self.lbl_main_status.pack(pady=24)

    # 2. Process Window 1: AI & Sorting
    def _build_process1_window(self):
        f = self.tab_proc1
        ttk.Label(f, text="Process 1: Conveyor Vision Inspection & Pneumatic Sorter", font=("Arial", 13, "bold")).pack(pady=10)

        body = ttk.Frame(f)
        body.pack(fill="both", expand=True, padx=20)

        self.lbl_apple_img = ttk.Label(body, text="[Apple Image]")
        self.lbl_apple_img.grid(row=0, column=0, rowspan=5, padx=15, pady=10)

        self.lbl_ai_pred = ttk.Label(body, text="AI Decision: -", font=("Arial", 11, "bold"))
        self.lbl_ai_pred.grid(row=0, column=1, sticky="w", pady=4)

        self.lbl_sorter = ttk.Label(body, text="Reject Actuator: OFF")
        self.lbl_sorter.grid(row=1, column=1, sticky="w", pady=4)

        self.lbl_counts = ttk.Label(body, text="Good: 0 | Rejected: 0 | Pressed: 0")
        self.lbl_counts.grid(row=2, column=1, sticky="w", pady=4)

        self.lbl_batch_prog = ttk.Label(body, text="Batch Progress: 0 / 0")
        self.lbl_batch_prog.grid(row=3, column=1, sticky="w", pady=4)

    # 3. Process Window 2: Pressing & Tank
    def _build_process2_window(self):
        f = self.tab_proc2
        ttk.Label(f, text="Process 2: Crusher, Cider Tank & Bottling Line", font=("Arial", 13, "bold")).pack(pady=10)

        self.lbl_press_state = ttk.Label(f, text="Crusher: OFF | Fill Valve: OFF | Bottles: 0", font=("Arial", 11))
        self.lbl_press_state.pack(pady=8)

        ttk.Label(f, text="Cider Tank Level (%):").pack(pady=(10, 2))
        self.tank_bar = ttk.Progressbar(f, orient="horizontal", length=420, mode="determinate", maximum=100)
        self.tank_bar.pack(pady=4)
        self.lbl_tank_pct = ttk.Label(f, text="15.0%")
        self.lbl_tank_pct.pack()

        ttk.Label(f, text="Overload / Pressure Risk (%):").pack(pady=(14, 2))
        self.risk_bar = ttk.Progressbar(f, orient="horizontal", length=420, mode="determinate", maximum=100)
        self.risk_bar.pack(pady=4)
        self.lbl_alarm = ttk.Label(f, text="Alarm Overload: NORMAL", font=("Arial", 11, "bold"))
        self.lbl_alarm.pack(pady=10)

    # 4. Statistics Window
    def _build_statistics_window(self):
        f = self.tab_stats
        ttk.Label(f, text="Statistics: Batch Yield & Model Evaluation", font=("Arial", 13, "bold")).pack(pady=10)
        self.lbl_stats_summary = ttk.Label(f, text="")
        self.lbl_stats_summary.pack(pady=6)

        img_row = ttk.Frame(f)
        img_row.pack(fill="both", expand=True, padx=15, pady=10)

        for idx, fname in enumerate(["loss_curve.png", "roc_curve.png"]):
            path = os.path.join("checkpoints", fname)
            lbl = ttk.Label(img_row, text=f"Missing {fname}")
            lbl.grid(row=0, column=idx, padx=10)
            if os.path.exists(path):
                im = Image.open(path).resize((380, 260))
                photo = ImageTk.PhotoImage(im)
                self.photo_refs.append(photo)
                lbl.configure(image=photo, text="")

    # 5. PLC Simulation Window
    def _build_plc_sim_window(self):
        f = self.tab_plc
        ttk.Label(f, text="PLC I/O Simulation & Manual Force", font=("Arial", 13, "bold")).pack(pady=10)

        self.bottle_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            f, text="Force S_Bottle_Present", variable=self.bottle_var, command=self.on_toggle_bottle
        ).pack(pady=4)

        self.lbl_io_dump = ttk.Label(f, text="", justify="left", font=("Consolas", 10))
        self.lbl_io_dump.pack(padx=20, pady=10, anchor="w")

    # Eventos y bucle
    def on_start(self):
        self.plc.start()
        if self.running_timer is None:
            self._tick()

    def on_stop(self):
        self.plc.stop()
        if self.running_timer is not None:
            self.root.after_cancel(self.running_timer)
            self.running_timer = None
        self.refresh_ui()

    def on_reset(self):
        if self.running_timer is not None:
            self.root.after_cancel(self.running_timer)
            self.running_timer = None
        self.plc.reset_batch()
        self.refresh_ui()

    def on_toggle_bypass(self):
        self.plc.inputs["Mode_QC_Bypass"] = self.bypass_var.get()
        self.refresh_ui()

    def on_toggle_loop(self):
        self.plc.loop_batch = self.loop_var.get()

    def on_toggle_bottle(self):
        self.plc.inputs["S_Bottle_Present"] = self.bottle_var.get()
        self.refresh_ui()

    def _tick(self):
        self.plc.step_cycle()
        self.refresh_ui()
        if self.plc.inputs["S_Start"] and not self.plc.inputs["S_Stop"]:
            self.running_timer = self.root.after(1200, self._tick)
        else:
            self.running_timer = None

    def refresh_ui(self):
        p = self.plc
        self.lbl_main_status.config(text=f"Status: {p.last_status}")

        if p.current_img_path and os.path.exists(p.current_img_path):
            im = Image.open(p.current_img_path).resize((180, 180))
            photo = ImageTk.PhotoImage(im)
            self.lbl_apple_img.configure(image=photo, text="")
            self.lbl_apple_img.image = photo

        verdict = "GOOD" if p.inputs["AI_Apple_OK"] else "BAD"
        self.lbl_ai_pred.config(text=f"AI Decision: {verdict} (Confidence: {p.last_confidence:.2f})")
        self.lbl_sorter.config(text=f"Reject Actuator: {'ACTIVE' if p.outputs['V_Reject_Actuator'] else 'OFF'}")
        self.lbl_counts.config(text=f"Good: {p.good_count} | Rejected: {p.rejected_count} | Pressed: {p.pressed_count}")

        processed = p.good_count + p.rejected_count
        total_batch = getattr(p, "total_batch_size", len(getattr(p, "image_pool", [])))
        self.lbl_batch_prog.config(text=f"Batch Progress: {processed} / {total_batch}")

        self.lbl_press_state.config(
            text=f"Crusher: {'ON' if p.outputs['M_Crusher'] else 'OFF'} | "
                 f"Fill Valve: {'OPEN' if p.outputs['V_Fill_Valve'] else 'CLOSED'} | "
                 f"Bottles Filled: {p.bottles_filled}"
        )
        self.tank_bar["value"] = p.tank_level
        self.lbl_tank_pct.config(text=f"{p.tank_level:.1f}%")
        self.risk_bar["value"] = p.overload_risk
        self.lbl_alarm.config(text=f"Alarm Overload: {'TRIPPED!' if p.outputs['Alarm_Overload'] else 'NORMAL'}")

        total = p.good_count + p.rejected_count
        rej_pct = (p.rejected_count / total * 100.0) if total > 0 else 0.0
        self.lbl_stats_summary.config(
            text=f"Total Inspected: {total} | Good: {p.good_count} | Rejected: {p.rejected_count} ({rej_pct:.1f}%)"
        )

        io_text = (
            f"INPUTS : {p.inputs}\n"
            f"OUTPUTS: {p.outputs}"
        )
        self.lbl_io_dump.config(text=io_text)


if __name__ == "__main__":
    root = tk.Tk()
    app = CiderScadaApp(root)
    root.mainloop()