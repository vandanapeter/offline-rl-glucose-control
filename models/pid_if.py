from dataclasses import dataclass

@dataclass
class PIDIFParams:
    kp: float = 0.01
    ki: float = 0.0001
    kd: float = 0.0
    ki_ins: float = 0.0  # crude insulin feedback term
    target_bg: float = 112.5
    min_action: float = 0.0
    max_action: float = 1.0

class PIDIFController:
    """Simple PID + insulin feedback controller in normalized action space [0,1]."""

    def __init__(self, params: PIDIFParams | None = None):
        self.params = params or PIDIFParams()
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_action = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_action = 0.0

    def act(self, bg_mg_dl: float) -> float:
        e = self.params.target_bg - float(bg_mg_dl)
        self.integral += e
        deriv = e - self.prev_error
        self.prev_error = e

        u = (
            self.params.kp * e
            + self.params.ki * self.integral
            + self.params.kd * deriv
            - self.params.ki_ins * self.prev_action
        )
        u_norm = (u - (-10.0)) / (10.0 - (-10.0))
        u_norm = max(self.params.min_action, min(self.params.max_action, u_norm))
        self.prev_action = u_norm
        return u_norm
