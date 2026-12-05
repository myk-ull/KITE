# library_drone

`classes/drone` 의 Tello 비행 코드를 바탕으로 만든 **간단한 Python 비행 라이브러리**입니다.  
VS Code에서 바로 돌리고, 나중에 policy 실행 프로젝트에 붙여 쓰도록 API만 얇게 유지했습니다.

## 포함 내용

| 모듈 | 역할 |
|------|------|
| `tello_lib.TelloFlyer` | 연결 / 이륙 / RC·속도 / 착륙 / 카메라 프레임 |
| `tello_lib.wifi` | TELLO Wi-Fi 검색·접속 (`wifi_tello.py` 기반) |
| `tello_lib.velocity` | policy m/s → stick (`rc_from_velocity`) |
| `tello_lib.hooks` | Windows용 djitellopy 패치 (영상·UDP) |

정책(PPO zip / YOLO / student) **로딩은 넣지 않았습니다.**  
policy 쪽에서는 `predict(...)` 결과를 `set_velocity` 또는 `run_control_loop`에만 넘기면 됩니다.

## VS Code 설정

```powershell
cd D:\codebymin\classes\library_drone
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

- Python 확장 + 인터프리터: `.venv`
- Run and Debug → **Fly basic** / **Fly policy stub**

## 빠른 사용

```python
from tello_lib import TelloFlyer, join_tello

# 선택: PC를 Tello AP에 붙이기
# join_tello("TELLO-XXXXXX")

with TelloFlyer() as flyer:
    flyer.connect()
    flyer.takeoff()
    flyer.set_velocity(0.0, 0.2, 0.0)  # right, forward, up (m/s)
    # ...
    flyer.hover()
    flyer.land()
```

Policy 루프 예시:

```python
def step(state, frame):
    # return (right_m_s, forward_m_s, up_m_s)
    return policy.predict(observation_from(state, frame))

flyer.run_control_loop(step, hz=10.0, duration_s=5.0)
```

## 예제

```powershell
python examples/fly_basic.py
python examples/fly_basic.py --ssid TELLO-F13A9E
python examples/fly_policy_stub.py --seconds 3
```

## 원본과의 관계

- 참조: `D:\codebymin\classes\drone\tello_flight.py`, `wifi_tello.py`, `hoop_state.rc_from_velocity`
- 제외: ORB-SLAM3, hoop search, GUI, policy zip 로더  
  → 나중에 policy 프로젝트에서 이 라이브러리만 import 해서 붙이면 됩니다.
