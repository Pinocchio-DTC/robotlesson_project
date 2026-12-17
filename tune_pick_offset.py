"""Standalone Tk editor for the next pick batch. No camera or robot connection."""
import tkinter as tk

from pick_offset import LIMIT_MM, PickOffsets, read_offsets, save_offsets, validate_offset


BG = '#f0f4f8'
INK = '#14293c'
MUTED = '#516579'
TEAL = '#006d65'
FONT = 'Microsoft YaHei UI'
PIXELS_PER_MM = 100 / LIMIT_MM  # The plot spans 100 pixels on either side of zero.


def button(parent, text, command, primary=False):
    return tk.Button(parent, text=text, command=command, relief='flat', bd=0, cursor='hand2',
                     padx=18 if primary else 9, pady=6, font=(FONT, 10, 'bold'),
                     bg=TEAL if primary else '#e4ebf2', fg='white' if primary else INK,
                     activebackground='#00574f' if primary else '#cedce7',
                     activeforeground='white' if primary else INK)


class OffsetPlot:
    """One independent pair of base-axis offsets. +Y points right, +X down."""
    def __init__(self, parent, name, color, changed):
        self.color = color
        self.saved = None
        self.values = [tk.StringVar(parent), tk.StringVar(parent)]
        card = tk.Frame(parent, bg='white', padx=14, pady=10)
        card.pack(side='left', padx=6)
        heading = tk.Frame(card, bg='white')
        heading.pack(fill='x', pady=(0, 8))
        tk.Label(heading, text=name, bg='white', fg=INK, font=(FONT, 13, 'bold')).pack(side='left')
        self.reading = tk.Label(heading, bg='white', fg=INK, font=('Consolas', 12, 'bold'))
        self.reading.pack(side='right')
        self.canvas = tk.Canvas(card, width=398, height=250, bg=INK, highlightthickness=0,
                                cursor='crosshair')
        self.canvas.pack(fill='x', pady=(0, 6))
        self.canvas.bind('<Configure>', lambda _: self.draw())
        self.canvas.bind('<Button-1>', self.drag)
        self.canvas.bind('<B1-Motion>', self.drag)
        for axis, var in enumerate(self.values):
            row = tk.Frame(card, bg='white')
            row.pack(fill='x', pady=4)
            tk.Label(row, text='XY'[axis], fg=INK, bg='white',
                     font=('Consolas', 14, 'bold')).pack(side='left', padx=(0, 6))
            for step in (-1., -.5, -.1, .1, .5, 1.):
                if step == .1:
                    tk.Entry(row, textvariable=var, width=6, justify='center', font=('Consolas', 14, 'bold'),
                             fg=INK, bd=1, relief='solid').pack(side='left', padx=4, ipady=5)
                button(row, f'{step:+g}', lambda i=axis, n=step: self.nudge(i, n)).pack(
                    side='left', fill='x', expand=True, padx=2)
            var.trace_add('write', changed)
        self.delta = tk.Label(card, bg='white', fg=MUTED, font=(FONT, 10))
        self.delta.pack(anchor='w', pady=(4, 0))

    def set_pair(self, pair):
        for var, value in zip(self.values, pair):
            var.set('' if value is None else f'{value:.1f}')

    def number(self, axis):
        try:
            value = float(self.values[axis].get().replace('−', '-'))
        except ValueError:
            value = None
        return validate_offset(value)

    def pair(self):
        return self.number(0), self.number(1)

    def nudge(self, axis, step):
        try:
            value = self.number(axis) + step
        except ValueError:
            return
        if -LIMIT_MM <= value <= LIMIT_MM:
            self.values[axis].set(f'{value:.1f}')

    def drag(self, event):
        x = (event.y - 125) / PIXELS_PER_MM
        y = (event.x - self.canvas.winfo_width() // 2) / PIXELS_PER_MM
        if abs(x) <= LIMIT_MM and abs(y) <= LIMIT_MM:
            self.set_pair((x, y))

    def draw(self):
        c = self.canvas
        c.delete('all')
        cx, cy = c.winfo_width() // 2, 125
        for i in range(-100, 101, 10):
            color = '#405b70' if i % 50 == 0 else '#233c51'
            c.create_line(cx+i, cy-100, cx+i, cy+100, fill=color)
            c.create_line(cx-100, cy+i, cx+100, cy+i, fill=color)
        c.create_line(cx-100, cy, cx+104, cy, fill='#b1c9da', arrow='last')
        c.create_line(cx, cy-100, cx, cy+104, fill='#b1c9da', arrow='last')
        for dx, dy, text in ((-138, 0, '−Y'), (138, 0, '+Y'), (0, -113, '−X'), (0, 113, '+X')):
            c.create_text(cx+dx, cy+dy, text=text, font=('Consolas', 11, 'bold'), fill='#d9e9f4')
        c.create_text(cx-148, cy+90, text=f'1 格 = {10 / PIXELS_PER_MM:g} mm',
                      font=(FONT, 9), fill='#b1c9da')
        if self.saved is not None:
            sx, sy = self.saved
            px, py = cx + sy * PIXELS_PER_MM, cy + sx * PIXELS_PER_MM
            c.create_oval(px-9, py-9, px+9, py+9, outline='#ffffff', width=2, dash=(3, 3))
        try:
            x, y = self.pair()
        except ValueError:
            self.reading.config(text='—')
            self.delta.config(text='请检查 X 和 Y 的数值', fg='#b03030')
            return
        self.reading.config(text=f'X {x:+.1f}   Y {y:+.1f} mm')
        px, py = cx + y * PIXELS_PER_MM, cy + x * PIXELS_PER_MM
        c.create_line(cx, cy, px, py, fill=self.color, width=3)
        c.create_oval(px-6, py-6, px+6, py+6, fill=self.color, outline='white', width=1)
        if self.saved is None:
            text = '尚无有效配置'
        elif self.saved == (x, y):
            text = '与当前配置一致'
        else:
            text = f'相对当前配置    X {x-sx:+.1f} mm    Y {y-sy:+.1f} mm'
        self.delta.config(text=text, fg=MUTED)


class OffsetEditor:
    def __init__(self, window):
        window.title('抓取 XY 补偿')
        window.configure(bg=BG)
        window.resizable(False, False)
        body = tk.Frame(window, bg=BG, padx=14, pady=14)
        body.pack()
        tk.Label(body, text='抓取 XY 补偿', bg=BG, fg=INK,
                 font=(FONT, 16, 'bold')).pack(anchor='w', padx=6)
        tk.Label(body, text=f'每轴可调 ±{LIMIT_MM} mm。拖动圆点或输入数值，向右为 +Y，向下为 +X，虚线圈表示当前配置。',
                 bg=BG, fg=MUTED, font=(FONT, 10)).pack(anchor='w', padx=6, pady=(2, 12))
        plots = tk.Frame(body, bg=BG)
        plots.pack()
        self.straight = OffsetPlot(plots, '直抓', '#62baff', self.refresh)
        self.rotated = OffsetPlot(plots, '旋转抓取', '#51dfc6', self.refresh)
        tools = tk.Frame(body, bg=BG)
        tools.pack(fill='x', padx=6, pady=(12, 0))
        button(tools, '重新读取', self.reload).pack(side='left')
        button(tools, '恢复默认值', lambda: self.fill(PickOffsets())).pack(side='left', padx=8)
        self.save_button = button(tools, '保存两组补偿', self.save, primary=True)
        self.save_button.pack(side='right')
        self.message = tk.Label(tools, bg=BG, font=(FONT, 10), justify='left', wraplength=460)
        self.message.pack(side='left', padx=4)
        tk.Label(body, text='下次点击「开始依次夹取」时生效。保存不会移动机械臂，也不会修改放置位。',
                 bg=BG, fg=MUTED, font=(FONT, 10)).pack(anchor='w', padx=6, pady=(10, 0))
        self.reload()

    def fill(self, offsets):
        self.straight.set_pair(offsets.xy(rotated=False))
        self.rotated.set_pair(offsets.xy(rotated=True))

    def reload(self):
        try:
            self.saved = read_offsets()
        except (ValueError, OSError) as exc:
            self.saved = self.straight.saved = self.rotated.saved = None
            self.straight.set_pair((None, None))
            self.rotated.set_pair((None, None))
            self.message.config(text=str(exc), fg='#b03030')
        else:
            self.straight.saved = self.saved.xy(rotated=False)
            self.rotated.saved = self.saved.xy(rotated=True)
            self.fill(self.saved)

    def offsets(self):
        return PickOffsets(*self.straight.pair(), *self.rotated.pair())

    def refresh(self, *_):
        self.straight.draw()
        self.rotated.draw()
        try:
            offsets = self.offsets()
        except ValueError as exc:
            self.save_button.config(state='disabled')
            self.message.config(text=str(exc), fg='#b03030')
            return
        self.save_button.config(state='normal')
        self.message.config(text='已修改，尚未保存' if offsets != self.saved else '', fg=TEAL)

    def save(self):
        try:
            offsets = self.offsets()
            if self.saved is not None and read_offsets() != self.saved:
                raise ValueError('其他窗口已修改补偿，请先点「重新读取」再调整。')
            save_offsets(offsets)
        except (ValueError, OSError) as exc:
            self.message.config(text=str(exc), fg='#b03030')
            return
        self.reload()
        if self.saved == offsets:
            self.message.config(text='两组补偿已保存，下一批生效。', fg=TEAL)


if __name__ == '__main__':
    root = tk.Tk()
    OffsetEditor(root)
    root.mainloop()
