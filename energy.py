"""Absolute wearable energy and battery life (datasheet-based estimate, not a measurement).
Radio: SX1276 [Semtech datasheet Rev. 7]: TX at +14 dBm on the RFO path taken as 44 mA (the datasheet gives 29 mA at
+13 dBm on RFO and 87 mA at +17 dBm on PA_BOOST; 44 mA is a conservative interpolation), RX 11.5 mA, sleep 0.2 uA.
LoRaWAN class A: after each uplink the device opens RX1 and RX2; with no downlink each window lasts about the
preamble-detection time (~6 symbols at the uplink SF for RX1, at SF12 for RX2 in EU868).
Per report the MCU wakes for 5 ms at 3 mA. Sensing baseline (PPG heart rate, skin temperature, accelerometer, MCU
idle) is a range, 0.3 / 0.6 / 1.0 mA, because it depends on the optical front end and HR algorithm.
BLE alternative: one connection event of ~2 ms at 6 mA (0 dBm, nRF52-class) per report.
Battery: 300 mAh at 3.7 V nominal, 80% usable; 9 working hours per day (reporting), 15 h asleep with sensing off
(20 uA)."""
import json, os, numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
N = json.load(open(os.path.join(OUT, "results_netsim.json")))
R2 = json.load(open(os.path.join(OUT, "results2.json")))
V = 3.3
I_TX, I_RX, I_MCU, T_MCU = 44e-3, 11.5e-3, 3e-3, 5e-3
SYM = lambda sf: (2 ** sf) / 125e3
def e_lora(sf):
    toa = N["toa_ms"][str(sf)] / 1e3
    rx = 6 * SYM(sf) + 6 * SYM(12)
    return V * (I_TX * toa + I_RX * rx + I_MCU * T_MCU)
E_BLE = V * (6e-3 * 2e-3 + I_MCU * T_MCU)
share = {int(k): v for k, v in N["sf_share"].items()}
e_mix = sum(share[s] * e_lora(s) for s in share)
BAT_J = 0.300 * 3600 * 3.7 * 0.8
WORK_H, SLEEP_H, I_SLEEP = 9, 15, 20e-6
out = dict(per_report_mJ={**{f"SF{s}": e_lora(s) * 1e3 for s in range(7, 13)}, "LoRa_mix": e_mix * 1e3, "BLE": E_BLE * 1e3},
           battery_J=BAT_J, assumptions=__doc__.strip())
pols = {"1-min": 60.0, "5-min": 12.0, "dc_fixed": R2["E3"]["dc_fixed"]["reports_per_hour"],
        "adaptive": R2["E3"]["adaptive"]["reports_per_hour"], "sod_only": R2["E3"]["sod_only"]["reports_per_hour"]}
rows = {}
for name, rph in pols.items():
    for base_mA in [0.3, 0.6, 1.0]:
        for link, e in [("LoRa", e_mix), ("BLE", E_BLE)]:
            p_work = rph * e / 3600 + V * base_mA * 1e-3                  # W during work
            day_J = p_work * WORK_H * 3600 + V * I_SLEEP * SLEEP_H * 3600
            rows[f"{name}|{base_mA}|{link}"] = dict(reports_per_hour=rph, radio_mW=rph * e / 3600 * 1e3, total_mW=p_work * 1e3,
                                                    radio_share=rph * e / 3600 / p_work, battery_days=BAT_J / day_J)
out["policies"] = rows
# implied ratio e_tx*60/E_base used in the relative model (Section 4.5)
out["implied_ratio"] = {f"{link}|{b}": 60 * e / (V * b * 1e-3 * 3600) for link, e in [("LoRa", e_mix), ("BLE", E_BLE)] for b in [0.3, 0.6, 1.0]}
json.dump(out, open(os.path.join(OUT, "results_energy.json"), "w"), indent=1)
for k, v in rows.items():
    if "|0.6|" in k: print(k, {a: round(b, 3) for a, b in v.items()})
print(out["per_report_mJ"], out["implied_ratio"])
