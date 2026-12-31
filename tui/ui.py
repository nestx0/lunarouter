import curses
import textwrap


# ASCII art para "LunaRouter" (5 líneas exactas, 66 caracteres cada una)
TITLE_ART = [
    r" _                          ____               _                  ",
    r"| |    _   _  _ __    __ _ |  _ \   ___   _   _ | |_   ___   _ __ ",
    r"| |   | | | || '_ \  / _` || |_) | / _ \ | | | || __| / _ \ | '__|",
    r"| |__ | |_| || | | || (_| ||  _ < | (_) || |_| || |_ |  __/ | |   ",
    r"|____| \__,_||_| |_| \__,_||_| \_\ \___/  \__,_| \__| \___| |_|   ",
]


def draw_title(stdscr, start_y=0):
    """Dibuja el título 'LunaRouter' centrado horizontalmente."""
    h, w = stdscr.getmaxyx()
    for i, line in enumerate(TITLE_ART):
        y = start_y + i
        if y >= h - 1:
            break
        x = max(0, (w - len(line)) // 2)
        try:
            stdscr.addstr(y, x, line, curses.A_BOLD)
        except curses.error:
            pass
    return len(TITLE_ART)


def draw_input_box(stdscr, y, x, w, h, lines):
    """Dibuja la caja de entrada fija de la pantalla chat (h=3)."""
    try:
        stdscr.addstr(y, x, "╭" + "─" * (w - 2) + "╮")
        stdscr.addstr(y + h - 1, x, "╰" + "─" * (w - 2) + "╯")
        for i in range(1, h - 1):
            stdscr.addstr(y + i, x, "│" + " " * (w - 2) + "│")
    except curses.error:
        pass

    if not lines:
        lines = [""]

    inner_w = w - 2
    text_w = inner_w - 4
    visible = lines[-1] if lines else ""
    if len(visible) > text_w:
        visible = visible[-text_w:]

    line_str = " > " + visible
    if len(line_str) > inner_w:
        line_str = line_str[:inner_w]
    else:
        line_str = line_str.ljust(inner_w)

    try:
        stdscr.addstr(y + 1, x, "│" + line_str + "│")
    except curses.error:
        pass

    return text_w


def safe_addstr(stdscr, y, x, text, attr=0):
    """Escribe texto evitando la última celda (h-1, w-1) de la pantalla."""
    h, w = stdscr.getmaxyx()
    if y < 0 or y >= h - 1 or x < 0 or x >= w - 1:
        return
    max_len = w - 1 - x
    if max_len <= 0:
        return
    try:
        stdscr.addstr(y, x, text[:max_len], attr)
    except curses.error:
        pass


def wrap_text(text, width):
    if width <= 0:
        return [""]
    result = []
    for paragraph in text.split("\n"):
        wrapped = textwrap.wrap(paragraph, width=width)
        if wrapped:
            result.extend(wrapped)
        else:
            result.append("")
    return result
