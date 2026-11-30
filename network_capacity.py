import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Network-layer analysis: LoRaWAN time-on-air, per-device duty cycle and gateway capacity for HeatGuard
street nodes and wearables under fixed vs risk-adaptive reporting (Semtech SX127x time-on-air formula,
pure-ALOHA collision model, 8 uplink channels, 125 kHz, CR 4/5, 8-symbol preamble, explicit header, CRC on)."""
import json, math
R = json.load(open(os.path.join(ROOT, "out/results2.json")))["E3"]
MAC = 13  # LoRaWAN MHDR+FHDR+FPort+MIC bytes
PAY = {"wearable report": 7, "street-node report": 12}  # application bytes (see Table)


def toa(pl, sf, bw=125e3, cr=1, npre=8, ih=0, crc=1):
    de = 1 if (sf >= 11 and bw == 125e3) else 0
    ts = (2 ** sf) / bw
    n = 8 + max(math.ceil((8 * pl - 4 * sf + 28 + 16 * crc - 20 * ih) / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (npre + 4.25) * ts + n * ts


rates = {"Fixed 1 min": R["1"]["reports_per_hour"], "Fixed 5 min": R["5"]["reports_per_hour"], "Risk-adaptive": R["adaptive"]["reports_per_hour"]}
G_MAX = -math.log(0.9) / 2  # pure ALOHA: P(success)=exp(-2G) >= 0.9
CH = 8
out = {"G_max": G_MAX, "rows": []}
for sf in [7, 9, 10, 12]:
    t_w = toa(PAY["wearable report"] + MAC, sf); t_s = toa(PAY["street-node report"] + MAC, sf)
    row = dict(SF=sf, toa_wearable_ms=t_w * 1e3, toa_street_ms=t_s * 1e3)
    for name, rph in rates.items():
        duty = rph * t_w / 3600
        n_max = G_MAX * CH * 3600 / (rph * t_w)
        row[name] = dict(duty_cycle_pct=100 * duty, workers_per_gateway=n_max, within_1pct=duty <= 0.01)
    row["street_nodes_per_gateway_1min"] = G_MAX * CH * 3600 / (60 * t_s)
    out["rows"].append(row)
    print(sf, round(t_w * 1e3, 1), {k: (round(v["duty_cycle_pct"], 2), int(v["workers_per_gateway"])) for k, v in row.items() if isinstance(v, dict)})
out["gain_adaptive_vs_1min"] = rates["Fixed 1 min"] / rates["Risk-adaptive"]
json.dump(out, open(os.path.join(ROOT, "out/results_network.json"), "w"), indent=1)
