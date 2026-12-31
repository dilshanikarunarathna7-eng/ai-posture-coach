import tkinter as tk
import pandas as pd
import os
import subprocess
import sys
import matplotlib.pyplot as plt

# Main Window
root = tk.Tk()

root.title("AI POSTURE COACH")
root.geometry("900x600")
root.configure(bg="#10091C")

# Read Posture History
history_path = os.path.join(
    os.path.expanduser("~"),
    "Desktop",
    "posture_history.csv"
)

if os.path.exists(history_path):
    data = pd.read_csv(history_path)

    total_sessions = len(data)

    average_score = round(
        data["Posture Score (%)"].mean(), 1
    ) if not data.empty else 0

    good_total = int(
        data["Good Posture (seconds)"].sum()
    )

    poor_total = int(
        data["Poor Posture (seconds)"].sum()
    )

else:
    total_sessions = 0
    average_score = 0
    good_total = 0
    poor_total = 0

# Title
title = tk.Label(
    root,
    text="AI POSTURE COACH",
    font=("Arial", 24, "bold"),
    fg="#C084FC",
    bg="#10091C"
)
title.pack(pady=25)

subtitle = tk.Label(
    root,
    text="SMART POSTURE MONITORING DASHBOARD",
    font=("Arial", 11),
    fg="white",
    bg="#10091C"
)
subtitle.pack()

# Summary Cards
cards_frame = tk.Frame(root, bg="#10091C")
cards_frame.pack(pady=40)

def create_card(title, value, column):

    card = tk.Frame(
        cards_frame,
        bg="#241438",
        width=190,
        height=130
    )

    card.grid(row=0, column=column, padx=10)
    card.pack_propagate(False)

    tk.Label(
        card,
        text=title,
        font=("Arial", 11),
        fg="#D8B4FE",
        bg="#241438"
    ).pack(pady=15)

    tk.Label(
        card,
        text=value,
        font=("Arial", 22, "bold"),
        fg="white",
        bg="#241438"
    ).pack()

create_card("TOTAL SESSIONS", total_sessions, 0)
create_card("AVERAGE SCORE", f"{average_score}%", 1)
create_card("GOOD POSTURE", f"{good_total}s", 2)
create_card("POOR POSTURE", f"{poor_total}s", 3)

# Posture Status
status = "GOOD" if average_score >= 80 else "NEEDS IMPROVEMENT"

status_label = tk.Label(
    root,
    text=f"POSTURE STATUS: {status}",
    font=("Arial", 16, "bold"),
    fg="#C084FC",
    bg="#10091C"
)
status_label.pack(pady=10)
# Posture Score Progress Chart

def show_progress_chart():

    if not os.path.exists(history_path):
        return

    chart_data = pd.read_csv(history_path)

    if chart_data.empty:
        return

    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, len(chart_data) + 1),
        chart_data["Posture Score (%)"],
        marker="o"
    )

    plt.title("Posture Score Progress")
    plt.xlabel("Session Number")
    plt.ylabel("Posture Score (%)")
    plt.ylim(0, 100)
    plt.grid(True)

    plt.show()
# Monitoring Functions
monitoring_process = None

def start_monitoring():
    global monitoring_process

    if monitoring_process is None or monitoring_process.poll() is not None:

        tracking_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "posture_tracking_ai.py"
        )

        monitoring_process = subprocess.Popen([
            sys.executable,
            tracking_file
        ])

def stop_monitoring():
    global monitoring_process

    if monitoring_process is not None:

        if monitoring_process.poll() is None:
            monitoring_process.terminate()

        monitoring_process = None

# Start Button
start_button = tk.Button(
    root,
    text="START LIVE MONITORING",
    font=("Arial", 13, "bold"),
    bg="#9333EA",
    fg="white",
    activebackground="#7E22CE",
    command=start_monitoring,
    padx=20,
    pady=12
)
start_button.pack(pady=15)

# Stop Button
stop_button = tk.Button(
    root,
    text="STOP MONITORING",
    font=("Arial", 13, "bold"),
    bg="#DC2626",
    fg="white",
    activebackground="#B91C1C",
    command=stop_monitoring,
    padx=20,
    pady=12
)
stop_button.pack(pady=10)
# Progress Chart Button

progress_button = tk.Button(
    root,
    text="VIEW POSTURE PROGRESS",
    font=("Arial", 12, "bold"),
    bg="#9333EA",
    fg="white",
    command=show_progress_chart,
    padx=20,
    pady=10
)

progress_button.pack(pady=10)
# Footer
footer = tk.Label(
    root,
    text="AI Powered Smart Posture Monitoring",
    font=("Arial", 10),
    fg="#A78BFA",
    bg="#10091C"
)
footer.pack(side="bottom", pady=20)

# Keep Window Open
def refresh_dashboard():
    root.destroy()

    subprocess.Popen([
        sys.executable,
        os.path.abspath(__file__)
    ])


refresh_button = tk.Button(
    root,
    text="REFRESH DASHBOARD",
    font=("Arial", 12, "bold"),
    bg="#6B21A8",
    fg="white",
    command=refresh_dashboard,
    padx=20,
    pady=10
)
def show_history():
    history_window = tk.Toplevel(root)
    history_window.title("SESSION HISTORY")
    history_window.geometry("750x400")
    history_window.configure(bg="#10091C")

    heading = tk.Label(
        history_window,
        text="POSTURE SESSION HISTORY",
        font=("Arial", 18, "bold"),
        fg="#C084FC",
        bg="#10091C"
    )
    heading.pack(pady=15)

    if os.path.exists(history_path):
        history_data = pd.read_csv(history_path)

        history_text = tk.Text(
            history_window,
            bg="#241438",
            fg="white",
            font=("Consolas", 11),
            width=85,
            height=15
        )

        history_text.pack(padx=15, pady=10)

        history_text.insert(
            tk.END,
            history_data.to_string(index=False)
        )

        history_text.config(state="disabled")

    else:
        tk.Label(
            history_window,
            text="No session history available.",
            fg="white",
            bg="#10091C"
        ).pack(pady=20)


history_button = tk.Button(
    root,
    text="VIEW SESSION HISTORY",
    font=("Arial", 12, "bold"),
    bg="#6B21A8",
    fg="white",
    command=show_history,
    padx=20,
    pady=10
)

history_button.pack(pady=10)
refresh_button.pack(pady=10)
root.mainloop()