import curses
import locale
import queue
import threading
import time

from .ui import (
    TITLE_ART,
    draw_input_box,
    draw_title,
    safe_addstr,
    wrap_text,
)

# Colores (siempre fondo -1 para transparencia)
COL_TITLE = 1
COL_USER = 2
COL_ASSISTANT = 3
COL_TOOL = 4
COL_ERROR = 5
COL_DIM = 6


def init_colors():
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(COL_TITLE, -1, -1)
    curses.init_pair(COL_USER, -1, -1)
    curses.init_pair(COL_ASSISTANT, -1, -1)
    curses.init_pair(COL_TOOL, -1, -1)
    curses.init_pair(COL_ERROR, -1, -1)
    if curses.COLORS >= 256:
        curses.init_pair(COL_DIM, 242, -1)
    else:
        curses.init_pair(COL_DIM, curses.COLOR_WHITE, -1)


class ChatEvent:
    __slots__ = ("kind", "text", "expanded", "agent_id")

    def __init__(self, kind, text, expanded=False, agent_id="main"):
        self.kind = kind
        self.text = text
        self.expanded = expanded
        self.agent_id = agent_id


class LunaTUI:
    def __init__(
        self,
        on_message,
        *,
        on_close=None,
        app_name="LunaRouter",
        title_art=TITLE_ART,
        show_debug=False,
        configure_locale=True,
    ):
        self.on_message = on_message
        self.on_close = on_close
        self.app_name = app_name
        self.title_art = title_art
        self.show_debug = show_debug
        self.configure_locale = configure_locale

        # Estado de renderizado
        self.screen = "home"  # home | chat
        self.message = ""
        self.lines = [""]
        self.busy = False
        self.events = []  # lista de ChatEvent
        self.event_queue = queue.Queue()
        self.scroll_offset = 0
        self.user_scrolled = False

        # Dimensiones
        self.chat_top = 2
        self.input_h = 3
        self.input_x = 2

        # Spinner
        self.spinner_chars = [
            "⠋",
            "⠙",
            "⠹",
            "⠸",
            "⠼",
            "⠴",
            "⠶",
            "⠦",
            "⠧",
            "⠇",
            "⠏",
        ]

    # ------------------------------------------------------------------
    # API pública thread-safe
    # ------------------------------------------------------------------
    def emit(self, event):
        """Inserta un evento en la cola de forma thread-safe."""
        agent_id = event.get("agent_id", "main")
        self.event_queue.put(
            {
                "kind": event.get("kind", ""),
                "text": event.get("text", ""),
                "agent_id": agent_id,
            }
        )

    def run(self):
        """Configura locale (si procede), ejecuta curses.wrapper y llama a on_close."""
        if self.configure_locale:
            locale.setlocale(locale.LC_ALL, "")
        try:
            curses.wrapper(self._run)
        finally:
            if self.on_close is not None:
                self.on_close()

    # ------------------------------------------------------------------
    # Lógica interna de curses
    # ------------------------------------------------------------------
    def _run(self, stdscr):
        curses.curs_set(1)
        curses.noecho()
        stdscr.timeout(80)
        init_colors()

        h, w = stdscr.getmaxyx()

        # Dimensiones caja home
        box_w = min(76, w - 4)
        box_h_min = 5
        box_h_max = min(h - 6, 12)
        box_h = box_h_min
        box_y = max(0, (h - box_h) // 2)
        box_x = max(2, (w - box_w) // 2)
        title_y = max(0, box_y - len(self.title_art) - 1)

        # Dimensiones chat
        input_y = h - self.input_h - 1
        input_w = w - 4

        def chat_text_w():
            return max(10, input_w - 4)

        def add_event(kind, text, agent_id="main", expanded=None):
            if expanded is None:
                expanded = self.show_debug
            self.events.append(
                ChatEvent(kind, text, expanded=expanded, agent_id=agent_id)
            )

        def rebuild_chat_lines():
            """Devuelve lista de tuplas (kind, text_line) para renderizar."""
            out = []
            cw = chat_text_w()
            for ev in self.events:
                if ev.kind == "assistant":
                    out.append(("assistant_header", "Asistente:"))
                    for line in wrap_text(ev.text, cw):
                        out.append(("assistant", line))
                    out.append(("blank", ""))
                elif ev.kind == "user":
                    for i, line in enumerate(wrap_text(ev.text, cw - 2)):
                        if i == 0:
                            out.append(("user", "> " + line))
                        else:
                            out.append(("user", "  " + line))
                elif ev.kind in ("status", "tool_call"):
                    if self.show_debug or ev.expanded:
                        for line in wrap_text(ev.text, cw):
                            out.append((ev.kind, line))
                    else:
                        out.append((ev.kind, ev.text[:cw]))
                elif ev.kind in ("tool_result", "error"):
                    if self.show_debug or ev.expanded:
                        for line in wrap_text(ev.text, cw):
                            out.append((ev.kind, line))
                    else:
                        out.append((ev.kind, f"[{ev.kind} oculto - Tab para ver]"))
                elif ev.kind == "done":
                    out.append(("done", "— turno finalizado —"))
            return out

        def render_home():
            nonlocal box_w, box_h, box_y, box_x, title_y
            h, w = stdscr.getmaxyx()
            stdscr.erase()

            box_w = min(76, w - 4)
            box_h_max = min(h - 6, 12)
            box_h = max(1, min(box_h_min, box_h_max))
            box_y = max(0, (h - box_h) // 2)
            box_x = max(2, (w - box_w) // 2)
            title_y = max(0, box_y - len(self.title_art) - 1)

            draw_title(stdscr, title_y)

            inner_w = box_w - 2
            text_w = inner_w - 4
            max_content_lines = box_h - 2
            visible_lines = (
                self.lines[-max_content_lines:]
                if len(self.lines) > max_content_lines
                else self.lines
            )

            # Dibuja caja
            label = " Mensaje "
            top_inner = box_w - 2 - len(label)
            left_pad = top_inner // 2
            right_pad = top_inner - left_pad
            top_border = "╭" + "─" * left_pad + label + "─" * right_pad + "╮"
            try:
                stdscr.addstr(box_y, box_x, top_border)
            except curses.error:
                pass

            for i in range(max_content_lines):
                y = box_y + 1 + i
                if y >= box_y + box_h - 1:
                    break
                if i < len(visible_lines):
                    text = visible_lines[i]
                    if len(text) > text_w:
                        text = text[-text_w:]
                    if i == 0:
                        prefix = " > "
                    else:
                        prefix = "   "
                    line_str = prefix + text
                    if len(line_str) > inner_w:
                        line_str = line_str[:inner_w]
                    else:
                        line_str = line_str.ljust(inner_w)
                else:
                    line_str = " " * inner_w
                try:
                    stdscr.addstr(y, box_x, "│" + line_str + "│")
                except curses.error:
                    pass

            bottom_border = "╰" + "─" * (box_w - 2) + "╯"
            try:
                stdscr.addstr(box_y + box_h - 1, box_x, bottom_border)
            except curses.error:
                pass

            # Cursor
            if visible_lines:
                last_text = visible_lines[-1]
                if len(last_text) > text_w:
                    last_text = last_text[-text_w:]
                line_idx = len(visible_lines) - 1
                prefix = " > " if line_idx == 0 else "   "
                cursor_x = box_x + 1 + len(prefix) + len(last_text)
                cursor_y = box_y + 1 + line_idx
                try:
                    stdscr.move(cursor_y, min(cursor_x, w - 1))
                except curses.error:
                    pass

            stdscr.refresh()

        def render_chat():
            h, w = stdscr.getmaxyx()
            stdscr.erase()

            # Cabecera
            status_txt = "pensando..." if self.busy else "listo"
            spinner = (
                self.spinner_chars[int(time.monotonic() * 10) % len(self.spinner_chars)]
                if self.busy
                else "✓"
            )
            header = f"{self.app_name}  {spinner} {status_txt}"
            try:
                stdscr.addstr(
                    0, 2, header[: w - 4], curses.A_BOLD | curses.color_pair(COL_TITLE)
                )
            except curses.error:
                pass

            # Línea divisoria
            try:
                stdscr.addstr(1, 2, "─" * (w - 4))
            except curses.error:
                pass

            # Zona de chat
            chat_lines = rebuild_chat_lines()
            chat_h = max(1, input_y - self.chat_top - 1)

            # Calcular scroll
            total_lines = len(chat_lines)
            max_scroll = max(0, total_lines - chat_h)
            if not self.user_scrolled:
                self.scroll_offset = 0
            else:
                self.scroll_offset = min(self.scroll_offset, max_scroll)

            start = max(0, total_lines - chat_h - self.scroll_offset)
            visible = chat_lines[start : start + chat_h]

            for i, (kind, text) in enumerate(visible):
                y = self.chat_top + i
                if y >= input_y - 1:
                    break
                try:
                    if kind == "user":
                        stdscr.addstr(
                            y,
                            2,
                            text[: w - 4],
                            curses.A_BOLD | curses.color_pair(COL_USER),
                        )
                    elif kind == "assistant_header":
                        stdscr.addstr(
                            y,
                            2,
                            text[: w - 4],
                            curses.A_BOLD | curses.color_pair(COL_ASSISTANT),
                        )
                    elif kind == "assistant":
                        stdscr.addstr(
                            y, 2, text[: w - 4], curses.color_pair(COL_ASSISTANT)
                        )
                    elif kind == "blank":
                        pass
                    elif kind == "done":
                        stdscr.addstr(
                            y,
                            2,
                            text[: w - 4],
                            curses.A_DIM | curses.color_pair(COL_DIM),
                        )
                    elif kind in ("status", "tool_call"):
                        attr = curses.A_DIM | curses.color_pair(COL_DIM)
                        if kind == "tool_call":
                            attr = curses.color_pair(COL_TOOL) | curses.A_DIM
                        stdscr.addstr(y, 2, text[: w - 4], attr)
                    elif kind in ("tool_result", "error"):
                        attr = curses.A_DIM | curses.color_pair(COL_DIM)
                        if kind == "error":
                            attr = curses.color_pair(COL_ERROR) | curses.A_DIM
                        stdscr.addstr(y, 2, text[: w - 4], attr)
                except curses.error:
                    pass

            # Indicador de scroll
            if total_lines > chat_h:
                ind = f"[{start + 1}-{min(start + chat_h, total_lines)}/{total_lines}]"
                pos_x = w - 2 - len(ind)
                if pos_x > 2 + len(header) + 2:
                    try:
                        stdscr.addstr(0, pos_x, ind, curses.A_DIM)
                    except curses.error:
                        pass

            # Caja de entrada fija
            text_w = draw_input_box(
                stdscr, input_y, self.input_x, input_w, self.input_h, self.lines
            )

            # Cursor al final del texto de entrada
            visible_text = self.lines[-1] if self.lines else ""
            if len(visible_text) > text_w:
                visible_text = visible_text[-text_w:]
            cursor_x = self.input_x + 1 + len(" > ") + len(visible_text)
            cursor_y = input_y + 1
            try:
                stdscr.move(cursor_y, min(cursor_x, w - 1))
            except curses.error:
                pass

            stdscr.refresh()

        def start_router_thread(msg):
            self.busy = True

            def worker():
                def emit(event):
                    agent_id = event.get("agent_id", "main")
                    self.event_queue.put(
                        {
                            "kind": event.get("kind", ""),
                            "text": event.get("text", ""),
                            "agent_id": agent_id,
                        }
                    )

                try:
                    self.on_message(msg, emit)
                except Exception as exc:  # noqa: BLE001
                    self.event_queue.put(
                        {
                            "kind": "error",
                            "text": f"Excepción en router: {exc}",
                            "agent_id": "main",
                        }
                    )
                finally:
                    self.event_queue.put(
                        {"kind": "__internal__", "text": "done", "agent_id": "main"}
                    )

            t = threading.Thread(target=worker, daemon=True)
            t.start()

        def process_queue():
            drained = False
            while not self.event_queue.empty():
                try:
                    ev = self.event_queue.get_nowait()
                except queue.Empty:
                    break
                drained = True
                kind = ev.get("kind")
                text = ev.get("text", "")
                agent_id = ev.get("agent_id", "main")

                if kind == "__internal__":
                    self.busy = False
                    self.user_scrolled = False
                    continue

                add_event(kind, text, agent_id=agent_id)

                if kind == "done":
                    self.user_scrolled = False

            return drained

        def send_message():
            msg = self.message.strip()
            if not msg or self.busy:
                return
            add_event("user", msg)
            self.message = ""
            self.lines = [""]
            self.user_scrolled = False
            start_router_thread(msg)

        # ---------- Bucle principal ----------
        while True:
            h, w = stdscr.getmaxyx()

            # Recalcular si cambió el tamaño
            if self.screen == "home":
                box_w = min(76, w - 4)
                box_h_max = min(h - 6, 12)
                box_h = max(1, min(box_h_min, box_h_max))
                box_y = max(0, (h - box_h) // 2)
                box_x = max(2, (w - box_w) // 2)
                title_y = max(0, box_y - len(self.title_art) - 1)
            else:
                input_y = h - self.input_h - 1
                input_w = w - 4

            # Comprueba tamaño mínimo ANTES de dibujar
            _enter_keys = {10, 13, "\n", "\r", getattr(curses, "KEY_ENTER", -1)}

            min_w, min_h = (70, 14) if self.screen == "home" else (60, 14)
            if w < min_w or h < min_h:
                aviso = f"Terminal demasiado pequeña (minimo {min_w}x{min_h})"
                stdscr.erase()
                safe_addstr(
                    stdscr, h // 2, max(0, (w - len(aviso)) // 2), aviso, curses.A_BOLD
                )
                stdscr.refresh()
                try:
                    ch = stdscr.get_wch()
                except curses.error:
                    continue
                except KeyboardInterrupt:
                    break
                if isinstance(ch, str) and len(ch) == 1 and ord(ch) == 27:
                    break
                if isinstance(ch, str) and ch == "\x03":
                    break
                continue

            process_queue()

            if self.screen == "home":
                render_home()
            else:
                render_chat()

            try:
                ch = stdscr.get_wch()
            except KeyboardInterrupt:
                break
            except curses.error:
                continue

            # --- Manejo de teclas dentro del bucle ---
            if ch == curses.KEY_RESIZE:
                continue

            if isinstance(ch, str) and len(ch) == 1 and ord(ch) == 27:
                break
            if isinstance(ch, str) and ch == "\x03":
                break

            if self.screen == "home":
                if ch in _enter_keys:
                    if self.message.strip():
                        msg = self.message
                        add_event("user", msg)
                        self.message = ""
                        self.lines = [""]
                        self.user_scrolled = False
                        self.screen = "chat"
                        start_router_thread(msg)
                elif ch in (curses.KEY_BACKSPACE, "\x7f", "\b", "\x08"):
                    self.message = self.message[:-1]
                    self.lines = [self.message]
                elif isinstance(ch, str) and ch.isprintable():
                    self.message += ch
                    self.lines = [self.message]
            else:
                chat_h = max(1, input_y - self.chat_top - 1)
                max_scroll = max(0, len(rebuild_chat_lines()) - chat_h)
                if ch in _enter_keys:
                    send_message()
                elif ch in (curses.KEY_BACKSPACE, "\x7f", "\b", "\x08"):
                    self.message = self.message[:-1]
                    self.lines = [self.message]
                elif isinstance(ch, str) and ch.isprintable():
                    self.message += ch
                    self.lines = [self.message]
                elif ch in (curses.KEY_UP, curses.KEY_PPAGE):
                    self.scroll_offset = min(self.scroll_offset + 1, max_scroll)
                    self.user_scrolled = self.scroll_offset > 0
                elif ch in (curses.KEY_DOWN, curses.KEY_NPAGE):
                    self.scroll_offset = max(self.scroll_offset - 1, 0)
                    self.user_scrolled = self.scroll_offset > 0
                elif isinstance(ch, str) and ch in ("\t", "\x0f"):
                    self.show_debug = not self.show_debug
                    for ev in self.events:
                        ev.expanded = self.show_debug


def run_tui(on_message, **kwargs):
    """Crea una LunaTUI y la ejecuta."""
    tui = LunaTUI(on_message, **kwargs)
    tui.run()
