"""Transformer thermal estimate: IEC 60076-7 difference-equation method (ONAN distribution transformer).

Estimated quantities only (no sensor). Unbalance handling (our assumption, not from the standard):
top oil is driven by total losses, so it uses K_eq = sqrt(mean(I_ph^2)) / I_rated; the winding gradient
uses the most loaded phase, K_max = max(I_ph) / I_rated (conservative hot-spot).
The same class is used by the plant (simulated reality) and by the Tier 1 estimator (fed with measured
currents), as a real Raspberry Pi would run it."""


class Thermal:
    def __init__(self, p, ambient_c, k_eq0, k_max0):
        self.p = p
        self.amb = ambient_c
        self.d_oil = self.oil_ss(k_eq0)
        g = p["hgr"] * k_max0 ** p["y"]
        self.dh1 = p["k21"] * g
        self.dh2 = (p["k21"] - 1) * g
        self.ageing_h = 0.0
        self.theta_o = ambient_c + self.d_oil
        self.theta_h = self.theta_o + self.dh1 - self.dh2

    def oil_ss(self, k):
        p = self.p
        return ((1 + k * k * p["R"]) / (1 + p["R"])) ** p["x"] * p["delta_theta_or"]

    def step(self, dt_s, k_eq, k_max, ambient_c=None):
        p = self.p
        if ambient_c is not None:
            self.amb = ambient_c
        dt = dt_s / 60.0
        self.d_oil += dt / (p["k11"] * p["tau_o_min"]) * (self.oil_ss(k_eq) - self.d_oil)
        g = p["hgr"] * k_max ** p["y"]
        self.dh1 += dt / (p["k22"] * p["tau_w_min"]) * (p["k21"] * g - self.dh1)
        self.dh2 += dt / (p["tau_o_min"] / p["k22"]) * ((p["k21"] - 1) * g - self.dh2)
        self.theta_o = self.amb + self.d_oil
        self.theta_h = self.theta_o + self.dh1 - self.dh2
        v = 2 ** ((self.theta_h - p["theta_h_ref"]) / 6.0)
        self.ageing_h += v * dt_s / 3600
        return self.theta_o, self.theta_h, v

    def predict_hotspot(self, k_eq, k_max, horizon_s, dt_s=60):
        """Hot-spot after holding (k_eq, k_max) for horizon_s, without changing the state."""
        s = (self.d_oil, self.dh1, self.dh2, self.ageing_h, self.theta_o, self.theta_h)
        th = self.theta_h
        for _ in range(max(1, int(horizon_s / dt_s))):
            _, th, _ = self.step(dt_s, k_eq, k_max)
        self.d_oil, self.dh1, self.dh2, self.ageing_h, self.theta_o, self.theta_h = s
        return th
