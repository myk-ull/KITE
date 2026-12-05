"""Move a Crazyflie to another radio channel (written to its EEPROM, kept across reboots), then reboot and check it.

    .venv/bin/python -m tools.set_channel radio://0/80/2M/E7E7E7E701 50

Stop mission control first (the Crazyradio can only be used by one program). Afterwards use the new URI, e.g.
radio://0/50/2M/E7E7E7E701, everywhere (--uris). Channel c is 2400 + c MHz; the Crazyflie default is 80, which every
other Crazyflie in the room is probably on too. Undo: run it again with 80.
"""
from __future__ import annotations

import sys
import threading
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.mem import MemoryElement
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.utils.power_switch import PowerSwitch


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit(__doc__)
    uri, ch = argv[0], int(argv[1])
    if not 0 <= ch <= 125:
        raise SystemExit("channel must be 0..125")
    parts = uri.split("/")                      # radio://0/80/2M/E7E7E7E701
    new_uri = "/".join(parts[:3] + [str(ch)] + parts[4:])
    cflib.crtp.init_drivers()
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache")) as scf:
        mems = scf.cf.mem.get_mems(MemoryElement.TYPE_I2C)
        if not mems:
            raise SystemExit("no I2C config memory found on the drone")
        mem = mems[0]
        done = threading.Event()
        mem.update(lambda m: done.set())
        if not done.wait(5):
            raise SystemExit("could not read the drone's config memory")
        old = mem.elements.get("radio_channel")
        print(f"current config: channel {old}, speed {mem.elements.get('radio_speed')}, "
              f"address {mem.elements.get('radio_address', 0):X}")
        mem.elements["radio_channel"] = ch
        wrote = threading.Event()
        mem.write_data(lambda m, addr: wrote.set())
        if not wrote.wait(5):
            raise SystemExit("write did not confirm; nothing changed (check by reconnecting on the old URI)")
        print(f"wrote channel {ch} (was {old})")
    PowerSwitch(uri).stm_power_cycle()           # the radio settings take effect after a reboot
    print("rebooting the drone...")
    time.sleep(4)
    for attempt in range(5):
        try:
            with SyncCrazyflie(new_uri, cf=Crazyflie(rw_cache="./cache")) as scf:
                print(f"OK: connected on {new_uri}")
                return 0
        except Exception as e:
            print(f"  not yet ({e}); retrying")
            time.sleep(2)
    print(f"could not connect on {new_uri}: power-cycle the drone by hand and try connecting on it again")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
