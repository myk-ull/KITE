"""Run the fixed single-aircraft out-and-back using the handover player."""

import math
from contextlib import ExitStack

from .flight_log import FlightLog
from .scripted import Link, prepare, run


def solo_plan(settings):
    limits = settings["limits"]
    for key in ("x_bounds", "y_bounds", "speed_bounds"):
        low, high = limits[key]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (low, high)) or low >= high:
            raise ValueError(f"Enter measured {key} in settings.")
    for key in ("ceiling", "clearance"):
        value = limits[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Enter measured {key} in settings.")
    rows = [dict(t=t, x=x, y=0., z=1.5, vx=0., vy=0., vz=0.)
            for t, x in ((0., 0.), (2., .5), (4., 0.))]
    if not (limits["x_bounds"][0] <= 0 and limits["x_bounds"][1] >= .5
            and limits["y_bounds"][0] <= 0 <= limits["y_bounds"][1]
            and 1.5 < limits["ceiling"] - limits["clearance"]):
        raise ValueError("The out-and-back is outside the supplied room limits.")
    return prepare(rows, settings["flight"], limits, "segments")


def fly_solo(settings, path, logfile, controls):
    with ExitStack() as stack:
        log = stack.enter_context(FlightLog(logfile))
        link = Link(stack, log)
        run(link, path, settings["flight"], settings["limits"], "segments", controls=controls)
