"""Drawing the road on a Tk canvas. Knows nothing about settings or windows."""
from config import CLOSING_LANE

BG, ROAD, LINE = "#181a1e", "#484c54", "#d2d2d2"
TEXT, MUTED, BARRIER = "#ececec", "#a0a6b0", "#d6483e"
SIGNAL, LEARNED = "#fff078", "#0aac23"
FROM_OPEN, FROM_CLOSING = "#338ced", "#e76624"
# Temperament is a scale with two opposite ends: blue, grey in the middle, red.
RULE_FOLLOWER, MIDDLE, OPPORTUNIST = "#338ced", "#9c9c9c", "#eb6263"
STOPPED, FREE = "#ec4647", "#d2d2d2"
FONT = ("Segoe UI", 10)
LANE_PX = 34

COLOUR_MODES = ("temperament", "arrival lane", "speed")


def _rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def blend(a, b, t):
    t = min(max(t, 0.0), 1.0)
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(_rgb(a), _rgb(b)))


def temperament_colour(opportunism):
    if opportunism <= 0.5:
        return blend(RULE_FOLLOWER, MIDDLE, opportunism * 2)
    return blend(MIDDLE, OPPORTUNIST, opportunism * 2 - 1)


def is_learner(car):
    return getattr(car.driver, "name", "") == "learned"


def car_colour(car, mode):
    if is_learner(car):
        return LEARNED
    if mode == "speed":
        return blend(STOPPED, FREE, car.speed / car.desired_speed)
    if mode == "temperament" and hasattr(car.driver, "opportunism"):
        return temperament_colour(car.driver.opportunism)
    return FROM_CLOSING if car.origin_lane == CLOSING_LANE else FROM_OPEN


def legend(mode, learner):
    """(colour, label) pairs for the key under the road."""
    if mode == "speed":
        items = [(STOPPED, "stopped"), (blend(STOPPED, FREE, 0.5), "half speed"),
                 (FREE, "free flow")]
    elif mode == "temperament":
        items = [(RULE_FOLLOWER, "rule-follower"), (MIDDLE, "middle"),
                 (OPPORTUNIST, "opportunist")]
    else:
        items = [(FROM_OPEN, "arrived in open lane"), (FROM_CLOSING, "arrived in closing lane")]
    if learner:
        items.append((LEARNED, "trained driver"))
    return items


class RoadView:
    def __init__(self, canvas):
        self.c = canvas

    def draw(self, sim, header, stats, mode, learner):
        c = self.c
        c.delete("all")
        w = max(c.winfo_width(), 200)
        c.create_text(12, 14, anchor="w", text=header, fill=TEXT, font=FONT)
        cfg = sim.cfg
        self._strip(sim, mode, 58, 0, cfg.road_end, w, "Whole road")
        self._strip(sim, mode, 160, cfg.closure_x - 220, cfg.closure_x + 40, w,
                    "Last 220 m before the closure")
        y = 250
        for line in stats:
            c.create_text(12, y, anchor="w", text=line, fill=TEXT, font=FONT)
            y += 21
        x = 12
        for colour, label in legend(mode, learner) + [(None, "signalling")]:
            if colour:
                c.create_rectangle(x, y + 2, x + 16, y + 12, fill=colour, width=0)
            else:
                c.create_rectangle(x, y + 2, x + 16, y + 12, outline=SIGNAL, width=2)
            item = c.create_text(x + 22, y + 7, anchor="w", text=label, fill=MUTED, font=FONT)
            x = c.bbox(item)[2] + 18

    def _strip(self, sim, mode, top, x0, x1, width, title):
        """The road between x0 and x1 metres. The closing lane is at the bottom."""
        c, cfg = self.c, sim.cfg
        scale = width / (x1 - x0)

        def px(x):
            return (x - x0) * scale

        c.create_text(12, top - 11, anchor="w", text=title, fill=MUTED, font=FONT)
        c.create_rectangle(0, top, width, top + 2 * LANE_PX, fill=ROAD, width=0)
        closure = px(cfg.closure_x)
        c.create_line(0, top + LANE_PX, min(closure, width), top + LANE_PX, fill=LINE, dash=(8, 6))
        if closure < width:
            c.create_rectangle(closure, top + LANE_PX, width, top + 2 * LANE_PX,
                               fill=BARRIER, width=0)
        length = max(3.0, cfg.car_length * scale)
        for car in sim.cars:
            if not x0 <= car.x <= x1 + cfg.car_length:
                continue
            lane = car.lane
            if car.changing:
                lane += (car.target_lane - car.lane) * car.progress
            y = top + lane * LANE_PX + 8
            right = px(car.x)
            signalling = car.action.signal and not car.changing
            c.create_rectangle(right - length, y, right, y + LANE_PX - 16,
                               fill=car_colour(car, mode),
                               outline=SIGNAL if signalling else "",
                               width=2 if signalling else 0)
