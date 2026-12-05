"""Policy runtime shared by cfsim, the cross-sim harnesses and the real-drone script. NumPy only: never import
numba, torch or cfsim here. API of every policy: ``reset(mask=None)``, ``act(log (N, 13), target (N, 3)) -> (N, 4)``
cflib send_setpoint values (see obs.py for the log layout)."""
