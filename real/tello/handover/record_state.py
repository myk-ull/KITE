"""Record ground-check Tello state packets and report the observed packet rate."""

import argparse
import json
import math
import socket
import time
from pathlib import Path


def record_state(sock, output, duration, drone_host):
    start = time.monotonic()
    count = 0
    fields = {}
    while True:
        remaining = start + duration - time.monotonic()
        if remaining <= 0:
            break
        sock.settimeout(remaining)
        try:
            packet, sender = sock.recvfrom(65535)
        except socket.timeout:
            break
        received = time.monotonic()
        if sender[0] != drone_host or received > start + duration:
            continue
        raw = packet.decode("ascii", errors="backslashreplace").strip()
        state = dict(item.split(":", 1) for item in raw.split(";") if ":" in item)
        output.write(json.dumps({"t": received, "raw": raw, "fields": state}) + "\n")
        if state:
            count += 1
            fields.update(state)
    return {"duration_s": duration, "state_packets": count, "rate_hz": count / duration, "example_values": fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--drone-host", default="192.168.10.1")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("", 8890))
            with args.output.open("x") as output:
                report = record_state(sock, output, args.duration, args.drone_host)
    except OSError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report))
    if not report["state_packets"]:
        parser.exit(1, "No state packets received. Check SDK mode and the Wi-Fi connection.\n")


if __name__ == "__main__":
    main()
