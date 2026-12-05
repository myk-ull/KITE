"""Join a Tello access point, then connect to 192.168.10.1.

Tello's own Wi-Fi is an open network whose name starts with TELLO.
The aircraft is always 192.168.10.1 on that network.
"""

from __future__ import annotations

import ctypes
import re
import subprocess
import time
from ctypes import wintypes

DRONE_HOST = "192.168.10.1"
_JOIN_WAIT_S = 20.0
_ADDRESS_WAIT_S = 12.0
_SSID_LINE = re.compile(r"^\s*SSID\s+\d+\s*:\s*(.*?)\s*$", re.IGNORECASE)


class WifiError(Exception):
    """The Wi-Fi adapter could not list or join a Tello network."""


def tello_networks() -> list[str]:
    """Visible open networks whose name starts with tello, in name order."""
    try:
        found = _wlan_open_ssids()
    except OSError:
        found = _netsh_open_ssids()
    return sorted({name for name in found if name.lower().startswith("tello")})


def current_ssid() -> str | None:
    """The SSID this computer is on, or None when Wi-Fi is not connected."""
    text = _netsh(["wlan", "show", "interfaces"])
    state = ""
    ssid = ""
    for line in text.splitlines():
        key, value = _field(line)
        if key == "state":
            state = value
        elif key == "ssid":
            ssid = value
    if state != "connected" or not ssid:
        return None
    return ssid


def join_tello(ssid: str) -> None:
    """Associate with one open Tello network and wait until 192.168.10.x is up."""
    name = ssid.strip()
    if not name.lower().startswith("tello"):
        raise WifiError("Choose a Tello Wi-Fi network.")
    if len(name) > 32 or any(char in name for char in '<>&"\r\n'):
        raise WifiError("That network name cannot be used.")
    if current_ssid() != name:
        _wlan_connect(name)
        deadline = time.perf_counter() + _JOIN_WAIT_S
        while time.perf_counter() < deadline:
            if current_ssid() == name:
                break
            time.sleep(0.4)
        else:
            raise WifiError(f"Could not join {name}.")
    deadline = time.perf_counter() + _ADDRESS_WAIT_S
    while time.perf_counter() < deadline:
        if _has_tello_address():
            return
        time.sleep(0.4)
    raise WifiError(f"Joined {name}, but {DRONE_HOST} is not on this computer yet.")


def _has_tello_address() -> bool:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            ["ipconfig"],
            capture_output=True,
            text=True,
            errors="replace",
            creationflags=flags,
        )
    except OSError:
        return False
    return "192.168.10." in (result.stdout or "")


def _netsh_open_ssids() -> list[str]:
    text = _netsh(["wlan", "show", "networks"])
    found = []
    ssid = ""
    open_auth = False
    open_cipher = False
    for line in text.splitlines():
        match = _SSID_LINE.match(line)
        if match:
            if ssid and open_auth and open_cipher:
                found.append(ssid)
            ssid = match.group(1).strip()
            open_auth = False
            open_cipher = False
            continue
        key, value = _field(line)
        if ssid and key == "authentication":
            open_auth = value == "open"
        elif ssid and key == "encryption":
            open_cipher = value == "none"
    if ssid and open_auth and open_cipher:
        found.append(ssid)
    return found


class _Guid(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _InterfaceInfo(ctypes.Structure):
    _fields_ = [
        ("InterfaceGuid", _Guid),
        ("strInterfaceDescription", ctypes.c_wchar * 256),
        ("isState", wintypes.DWORD),
    ]


class _Dot11Ssid(ctypes.Structure):
    _fields_ = [
        ("uSSIDLength", wintypes.ULONG),
        ("ucSSID", ctypes.c_ubyte * 32),
    ]


class _ConnectionParameters(ctypes.Structure):
    _fields_ = [
        ("wlanConnectionMode", wintypes.DWORD),
        ("strProfile", wintypes.LPCWSTR),
        ("pDot11Ssid", ctypes.c_void_p),
        ("pDesiredBssidList", ctypes.c_void_p),
        ("dot11BssType", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
    ]


class _AvailableNetwork(ctypes.Structure):
    _fields_ = [
        ("strProfileName", ctypes.c_wchar * 256),
        ("dot11Ssid", _Dot11Ssid),
        ("dot11BssType", wintypes.DWORD),
        ("uNumberOfBssids", wintypes.ULONG),
        ("bNetworkConnectable", wintypes.BOOL),
        ("wlanNotConnectableReason", wintypes.DWORD),
        ("uNumberOfPhyTypes", wintypes.ULONG),
        ("dot11PhyTypes", wintypes.DWORD * 8),
        ("bMorePhyTypes", wintypes.BOOL),
        ("wlanSignalQuality", wintypes.ULONG),
        ("bSecurityEnabled", wintypes.BOOL),
        ("dot11DefaultAuthAlgorithm", wintypes.DWORD),
        ("dot11DefaultCipherAlgorithm", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("dwReserved", wintypes.DWORD),
    ]


def _wlan_open_ssids() -> list[str]:
    library = _wlan_library()
    negotiated = wintypes.DWORD()
    handle = ctypes.c_void_p()
    error = library.WlanOpenHandle(2, None, ctypes.byref(negotiated), ctypes.byref(handle))
    if error:
        raise OSError(error)
    listed_if = ctypes.c_void_p()
    listed_net = ctypes.c_void_p()
    names: list[str] = []
    try:
        error = library.WlanEnumInterfaces(handle, None, ctypes.byref(listed_if))
        if error or not listed_if.value:
            raise OSError(error or 1)
        count = wintypes.DWORD.from_address(listed_if.value).value
        first = listed_if.value + ctypes.sizeof(wintypes.DWORD) * 2
        stride = ctypes.sizeof(_InterfaceInfo)
        for index in range(count):
            item = _InterfaceInfo.from_address(first + index * stride)
            error = library.WlanGetAvailableNetworkList(
                handle, ctypes.byref(item.InterfaceGuid), 0, None, ctypes.byref(listed_net)
            )
            if error or not listed_net.value:
                continue
            net_count = wintypes.DWORD.from_address(listed_net.value).value
            net_first = listed_net.value + ctypes.sizeof(wintypes.DWORD) * 2
            net_stride = ctypes.sizeof(_AvailableNetwork)
            for net_index in range(net_count):
                network = _AvailableNetwork.from_address(net_first + net_index * net_stride)
                if network.bSecurityEnabled:
                    continue
                length = int(network.dot11Ssid.uSSIDLength)
                if length <= 0 or length > 32:
                    continue
                raw = bytes(network.dot11Ssid.ucSSID[:length])
                try:
                    names.append(raw.decode("utf-8"))
                except UnicodeDecodeError:
                    continue
            library.WlanFreeMemory(listed_net)
            listed_net = ctypes.c_void_p()
            library.WlanScan(handle, ctypes.byref(item.InterfaceGuid), None, None, None)
    finally:
        if listed_net.value:
            library.WlanFreeMemory(listed_net)
        if listed_if.value:
            library.WlanFreeMemory(listed_if)
        library.WlanCloseHandle(handle, None)
    return names


def _wlan_library():
    library = ctypes.WinDLL("wlanapi.dll")
    library.WlanOpenHandle.argtypes = [
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.WlanOpenHandle.restype = wintypes.DWORD
    library.WlanEnumInterfaces.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.WlanEnumInterfaces.restype = wintypes.DWORD
    library.WlanGetAvailableNetworkList.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Guid),
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.WlanGetAvailableNetworkList.restype = wintypes.DWORD
    library.WlanSetProfile.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Guid),
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.BOOL,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.DWORD),
    ]
    library.WlanSetProfile.restype = wintypes.DWORD
    library.WlanConnect.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Guid),
        ctypes.POINTER(_ConnectionParameters),
        ctypes.c_void_p,
    ]
    library.WlanConnect.restype = wintypes.DWORD
    library.WlanScan.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Guid),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    library.WlanScan.restype = wintypes.DWORD
    library.WlanDeleteProfile.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Guid),
        wintypes.LPCWSTR,
        ctypes.c_void_p,
    ]
    library.WlanDeleteProfile.restype = wintypes.DWORD
    library.WlanFreeMemory.argtypes = [ctypes.c_void_p]
    library.WlanCloseHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    library.WlanCloseHandle.restype = wintypes.DWORD
    library.WlanReasonCodeToString.argtypes = [
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.c_void_p,
    ]
    library.WlanReasonCodeToString.restype = wintypes.DWORD
    return library


def rejoin_known(ssid: str) -> None:
    """Reconnect to a Wi-Fi Windows already saved. The stored password is left as it is."""
    name = ssid.strip()
    if not name:
        raise WifiError("No previous Wi-Fi was remembered.")
    if len(name) > 32 or any(char in name for char in '<>&"\r\n'):
        raise WifiError("That network name cannot be used.")
    if current_ssid() == name:
        return
    _wlan_connect_saved(name)
    deadline = time.perf_counter() + _JOIN_WAIT_S
    while time.perf_counter() < deadline:
        if current_ssid() == name:
            return
        time.sleep(0.4)
    raise WifiError(f"Could not rejoin {name}.")


def _wlan_connect(ssid: str) -> None:
    library = _wlan_library()
    negotiated = wintypes.DWORD()
    handle = ctypes.c_void_p()
    error = library.WlanOpenHandle(2, None, ctypes.byref(negotiated), ctypes.byref(handle))
    if error:
        raise WifiError(f"Windows Wi-Fi is not available ({error}).")
    listed = ctypes.c_void_p()
    try:
        error = library.WlanEnumInterfaces(handle, None, ctypes.byref(listed))
        if error or not listed.value:
            raise WifiError(f"No Wi-Fi adapter was found ({error}).")
        count = wintypes.DWORD.from_address(listed.value).value
        if count < 1:
            raise WifiError("No Wi-Fi adapter was found.")
        first = listed.value + ctypes.sizeof(wintypes.DWORD) * 2
        stride = ctypes.sizeof(_InterfaceInfo)
        chosen = _InterfaceInfo.from_address(first)
        for index in range(count):
            item = _InterfaceInfo.from_address(first + index * stride)
            if item.isState == 1:
                chosen = item
                break
        library.WlanScan(handle, ctypes.byref(chosen.InterfaceGuid), None, None, None)
        time.sleep(0.8)
        _save_profile(library, handle, chosen.InterfaceGuid, ssid)
        dot11 = _Dot11Ssid()
        encoded = ssid.encode("utf-8")
        dot11.uSSIDLength = len(encoded)
        for index, byte in enumerate(encoded):
            dot11.ucSSID[index] = byte
        parameters = _ConnectionParameters()
        parameters.wlanConnectionMode = 0
        parameters.strProfile = ssid
        parameters.pDot11Ssid = ctypes.addressof(dot11)
        parameters.pDesiredBssidList = None
        parameters.dot11BssType = 1
        parameters.dwFlags = 0
        error = library.WlanConnect(
            handle, ctypes.byref(chosen.InterfaceGuid), ctypes.byref(parameters), None
        )
        if error:
            raise WifiError(
                f"This program cannot change the PC Wi-Fi to {ssid}. "
                "Join that network from the Windows Wi-Fi menu, then connect."
            )
    finally:
        if listed.value:
            library.WlanFreeMemory(listed)
        library.WlanCloseHandle(handle, None)


def _wlan_connect_saved(ssid: str) -> None:
    """Join an existing Windows profile. Does not replace it with an open Tello profile."""
    library = _wlan_library()
    negotiated = wintypes.DWORD()
    handle = ctypes.c_void_p()
    error = library.WlanOpenHandle(2, None, ctypes.byref(negotiated), ctypes.byref(handle))
    if error:
        raise WifiError(f"Windows Wi-Fi is not available ({error}).")
    listed = ctypes.c_void_p()
    try:
        error = library.WlanEnumInterfaces(handle, None, ctypes.byref(listed))
        if error or not listed.value:
            raise WifiError(f"No Wi-Fi adapter was found ({error}).")
        count = wintypes.DWORD.from_address(listed.value).value
        if count < 1:
            raise WifiError("No Wi-Fi adapter was found.")
        first = listed.value + ctypes.sizeof(wintypes.DWORD) * 2
        stride = ctypes.sizeof(_InterfaceInfo)
        chosen = _InterfaceInfo.from_address(first)
        for index in range(count):
            item = _InterfaceInfo.from_address(first + index * stride)
            if item.isState == 1:
                chosen = item
                break
        library.WlanScan(handle, ctypes.byref(chosen.InterfaceGuid), None, None, None)
        time.sleep(0.8)
        parameters = _ConnectionParameters()
        parameters.wlanConnectionMode = 0
        parameters.strProfile = ssid
        parameters.pDot11Ssid = None
        parameters.pDesiredBssidList = None
        parameters.dot11BssType = 1
        parameters.dwFlags = 0
        error = library.WlanConnect(
            handle, ctypes.byref(chosen.InterfaceGuid), ctypes.byref(parameters), None
        )
        if error:
            raise WifiError(
                f"Windows could not rejoin {ssid} ({error}). "
                "Join it once from the Wi-Fi menu so the password stays saved."
            )
    finally:
        if listed.value:
            library.WlanFreeMemory(listed)
        library.WlanCloseHandle(handle, None)


def _save_profile(library, handle, guid, ssid: str) -> None:
    xml = _profile_xml(ssid)
    for flags in (2, 0):
        reason = wintypes.DWORD()
        error = library.WlanSetProfile(
            handle, ctypes.byref(guid), flags, xml, None, True, None, ctypes.byref(reason)
        )
        if error == 0:
            return
        if error != 183:
            detail = _wlan_reason(library, reason.value)
            raise WifiError(detail or f"Windows did not save the Tello Wi-Fi ({error}).")
    library.WlanDeleteProfile(handle, ctypes.byref(guid), ssid, None)
    reason = wintypes.DWORD()
    error = library.WlanSetProfile(
        handle, ctypes.byref(guid), 0, xml, None, True, None, ctypes.byref(reason)
    )
    if error not in (0, 183):
        detail = _wlan_reason(library, reason.value)
        raise WifiError(detail or f"Windows did not save the Tello Wi-Fi ({error}).")


def _wlan_reason(library, code: int) -> str:
    if not code:
        return ""
    text = ctypes.create_unicode_buffer(256)
    if library.WlanReasonCodeToString(code, 256, text, None) == 0:
        return text.value.strip()
    return ""


def _profile_xml(ssid: str) -> str:
    escaped = ssid.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    encoded = ssid.encode("utf-8").hex()
    return f"""<?xml version="1.0"?>
<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">
    <name>{escaped}</name>
    <SSIDConfig>
        <SSID>
            <hex>{encoded}</hex>
            <name>{escaped}</name>
        </SSID>
    </SSIDConfig>
    <connectionType>ESS</connectionType>
    <connectionMode>manual</connectionMode>
    <MSM>
        <security>
            <authEncryption>
                <authentication>open</authentication>
                <encryption>none</encryption>
                <useOneX>false</useOneX>
            </authEncryption>
        </security>
    </MSM>
</WLANProfile>
"""


def _field(line: str) -> tuple[str, str]:
    if ":" not in line:
        return "", ""
    key, value = line.split(":", 1)
    lowered = key.strip().lower()
    if lowered in {"state", "authentication", "encryption"}:
        return lowered, value.strip().lower()
    return lowered, value.strip()


def _netsh(args: list[str]) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            ["netsh", *args],
            capture_output=True,
            text=True,
            errors="replace",
            creationflags=flags,
        )
    except OSError as ex:
        raise WifiError("Wi-Fi commands are not available.") from ex
    output = f"{result.stdout or ''}{result.stderr or ''}"
    if result.returncode != 0:
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        raise WifiError(lines[-1] if lines else "Wi-Fi command failed.")
    return result.stdout or ""
