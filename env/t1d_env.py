from typing import Dict, Any, Optional, List
import numpy as np

# Try gymnasium first (newer), fall back to gym
try:
    import gymnasium as gym
    from gymnasium import spaces
    USING_GYMNASIUM = True
except ImportError:
    import gym
    from gym import spaces
    USING_GYMNASIUM = False

from utils.reward_functions import bg_reward, asymmetric_risk_reward


class DummyT1DEnv(gym.Env):
    """Fallback environment if SimGlucose is not available.

    State: scalar BG value (mg/dL).
    Action: scalar insulin proxy in [0, 1].
    Dynamics: very crude; just for code plumbing.
    """
    metadata = {"render_modes": []}

    def __init__(self, seed: int = 0):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(
            low=np.array([10.0], dtype=np.float32),
            high=np.array([600.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self._bg = 150.0
        self._t = 0

    def reset(self, *, seed: int = None, options: Dict[str, Any] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._bg = 150.0 + self.rng.normal(0, 10)
        self._t = 0
        return np.array([self._bg], dtype=np.float32), {}

    def step(self, action: np.ndarray):
        a = float(action[0])
        meal = self.rng.normal(0, 15)
        self._bg += meal - 40.0 * a
        self._bg = float(np.clip(self._bg, 10.0, 600.0))
        reward = bg_reward(self._bg)
        self._t += 1
        terminated = self._bg < 10.0 or self._bg > 1000.0
        truncated = self._t >= 24 * 10
        obs = np.array([self._bg], dtype=np.float32)
        info = {"bg": self._bg}
        return obs, reward, terminated, truncated, info

    def render(self, **kwargs):
        pass
    
    def close(self):
        pass


class SimGlucoseEnv(gym.Env):
    """Wrapper for SimGlucose simulator with proper Gym interface.
    
    Uses the FDA-approved UVA/Padova T1D simulator.
    
    State: [CGM glucose (mg/dL)]
    Action: [insulin dose (U/min)] normalized to [0, 1]
    
    Supports multiple virtual patients with different characteristics.
    """
    metadata = {"render_modes": []}
    
    # Available patients in simglucose
    ADULT_PATIENTS = [f"adult#00{i}" for i in range(1, 10)] + ["adult#010"]
    ADOLESCENT_PATIENTS = [f"adolescent#00{i}" for i in range(1, 10)] + ["adolescent#010"]
    CHILD_PATIENTS = [f"child#00{i}" for i in range(1, 10)] + ["child#010"]
    
    def __init__(
        self, 
        patient_name: str = "adult#001",
        seed: int = 0,
        sample_time: int = 5,  # minutes
        max_insulin: float = 0.1,  # U/min (max basal rate)
        use_meal_schedule: bool = True,
        custom_scenario: Optional[Any] = None,
    ):
        super().__init__()
        
        try:
            from simglucose.simulation.env import T1DSimEnv
            from simglucose.patient.t1dpatient import T1DPatient
            from simglucose.sensor.cgm import CGMSensor
            from simglucose.actuator.pump import InsulinPump
            from simglucose.simulation.scenario import CustomScenario
            from simglucose.controller.basal_bolus_ctrller import BBController
            from datetime import datetime, timedelta
        except ImportError:
            raise ImportError(
                "SimGlucose not installed. Install with: pip install simglucose"
            )
        
        self.patient_name = patient_name
        self.seed = seed
        self.sample_time = sample_time
        self.max_insulin = max_insulin
        self.use_meal_schedule = use_meal_schedule
        
        # Create patient
        self.patient = T1DPatient.withName(patient_name)
        
        # Create sensor (CGM)
        self.sensor = CGMSensor.withName("Dexcom", seed=seed)
        
        # Create pump
        self.pump = InsulinPump.withName("Insulet")
        
        # Create scenario with meals
        if custom_scenario is not None:
            self.scenario = custom_scenario
        elif use_meal_schedule:
            # Typical meal schedule
            start_time = datetime(2020, 1, 1, 0, 0, 0)
            self.scenario = CustomScenario(
                start_time=start_time,
                scenario=[
                    (7, 45),    # Breakfast: 45g CHO at 7am
                    (12, 70),   # Lunch: 70g CHO at 12pm
                    (18, 80),   # Dinner: 80g CHO at 6pm
                    (22, 15),   # Snack: 15g CHO at 10pm
                ]
            )
        else:
            # No meals (for testing)
            start_time = datetime(2020, 1, 1, 0, 0, 0)
            self.scenario = CustomScenario(start_time=start_time, scenario=[])
        
        # Create environment
        self.env = T1DSimEnv(
            patient=self.patient,
            sensor=self.sensor,
            pump=self.pump,
            scenario=self.scenario,
        )
        
        # Observation and action spaces
        self.observation_space = spaces.Box(
            low=np.array([10.0], dtype=np.float32),
            high=np.array([600.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        
        self._t = 0
        self._max_steps = 24 * 60 // sample_time  # One day
    
    def reset(self, *, seed: int = None, options: Dict[str, Any] = None):
        if seed is not None:
            self.seed = seed
        
        obs, _, _, _ = self.env.reset()
        self._t = 0
        
        # Extract CGM reading
        cgm = obs.CGM
        return np.array([cgm], dtype=np.float32), {"raw_obs": obs}
    
    def step(self, action: np.ndarray):
        # Convert normalized action [0, 1] to insulin rate
        a = float(action[0])
        insulin_rate = a * self.max_insulin  # U/min
        
        # Step simulation
        obs, reward, done, info = self.env.step(insulin_rate)
        
        # Extract CGM reading
        cgm = obs.CGM
        bg = info.get("bg", cgm)  # True BG if available
        
        # Compute reward using our function
        reward = asymmetric_risk_reward(cgm)
        
        self._t += 1
        terminated = done or cgm < 10.0 or cgm > 600.0
        truncated = self._t >= self._max_steps
        
        return (
            np.array([cgm], dtype=np.float32),
            reward,
            terminated,
            truncated,
            {"bg": bg, "cgm": cgm, "insulin": insulin_rate, "raw_obs": obs}
        )
    
    def render(self, **kwargs):
        pass
    
    def close(self):
        pass


def make_env(
    seed: int = 0,
    patient_name: str = "adult#001",
    use_simglucose: bool = False,  # Default to False for stability
) -> gym.Env:
    """Create a T1D environment.
    
    Args:
        seed: Random seed
        patient_name: SimGlucose patient name (e.g., "adult#001", "adolescent#005")
        use_simglucose: If True, try to use SimGlucose; if False or unavailable, use DummyT1DEnv
    
    Returns:
        Gym environment for T1D simulation
    """
    if use_simglucose:
        try:
            import simglucose
            return SimGlucoseEnv(patient_name=patient_name, seed=seed)
        except ImportError:
            print("SimGlucose not available, falling back to DummyT1DEnv")
            print("Install with: pip install simglucose")
    
    return DummyT1DEnv(seed=seed)


def get_all_patients() -> Dict[str, List[str]]:
    """Return all available patient names by category."""
    return {
        "adult": SimGlucoseEnv.ADULT_PATIENTS,
        "adolescent": SimGlucoseEnv.ADOLESCENT_PATIENTS,
        "child": SimGlucoseEnv.CHILD_PATIENTS,
    }
