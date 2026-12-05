"""Небольшая локальная панель; не управляет ADB напрямую."""
from .session import read_status,request_stop
from datetime import datetime,timezone


def show(path):
    try:
        import tkinter as tk
        from tkinter import ttk
        root=tk.Tk()
    except Exception as exc:
        raise ValueError("Графическая панель недоступна; используйте agent status/stop.") from exc
    root.title("BlockBlastAI Lab — Агент")
    root.attributes("-topmost",True);root.resizable(False,False)
    box=ttk.Frame(root,padding=14);box.pack(fill="both",expand=True)
    ttk.Label(box,text="BLOCKBLASTAI  /  ИГРОВАЯ СЕССИЯ",font=("Segoe UI",10,"bold")).pack(anchor="w")
    label=ttk.Label(box,text="",justify="left",wraplength=310,width=42);label.pack(anchor="w",pady=12)
    def stop():
        request_stop(path);button.configure(state="disabled",text="Остановка запрошена")
    button=ttk.Button(box,text="Остановить агента",command=stop);button.pack(fill="x")
    def poll():
        try:
            s=read_status(path);p=s.get("plan") or {}
            age=max(0,int((datetime.now(timezone.utc)-datetime.fromisoformat(s["updated_at"])).total_seconds()))
            phase={"starting":"запуск","observing":"наблюдение","planned":"план","sending":"отправка","awaiting_result":"ожидание","confirmed":"подтверждено","stopped":"остановлен"}.get(s["phase"],s["phase"])
            label.configure(text=f"G{s.get('model',{}).get('generation','?')}  •  {phase}\n"
                                 f"Счёт: {s.get('score')}    Ходов: {s['confirmed']}\n"
                                 f"Цель: {p.get('x','—')}, {p.get('y','—')}\nПоследняя запись: {age} с назад\n"
                                 f"{s.get('reason') or ('Результат не подтверждён' if s.get('input_uncertain') else '')}")
            if s['phase']=="stopped" or (path/"STOP").exists():button.configure(state="disabled")
        except (ValueError,OSError,KeyError,TypeError):label.configure(text="Статус временно недоступен.")
        root.after(300,poll)
    poll();root.mainloop()
