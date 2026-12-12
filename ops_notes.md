# MRG-SIM-1 — Flight operations log (excerpt)

Spacecraft: MRG-SIM-1 (simulated 6U-class LEO satellite, ~95.6 min orbit)
Subsystem of interest: EPS — Li-ion battery pack, nominal capacity 30 Ah, 7S configuration
Telemetry cadence: 1 sample/min, stored onboard and downlinked during ground-station passes

---

**2026-09-01 00:00Z** — Start of the logging period. EPS nominal.

**2026-09-03 11:40Z** — Payload imaging campaign begins. About 4 short imaging windows a day (`mode = PAYLOAD`). Bus load rises by ~2.5 A during each.

**2026-09-05 07:20Z** — Ground station GS-2 offline for maintenance. Expect longer intervals between downlinks. Onboard storage is a ring buffer, so data may be lost if a pass is missed.

**2026-09-11 09:00Z** — Known bug: the `eclipse_flag` field is not populated in the stored telemetry. Fix to be uplinked with the next patch.

**2026-09-14 13:10Z** — Patch uplinked. `eclipse_flag` populated again.

**2026-09-20 02:30Z** — Planned SAFE-mode rehearsal, about 5 h. Payload is off and battery heaters are commanded ON per the procedure. Battery temperature is expected to rise by about 5–7 °C.

**2026-09-20 07:35Z** — Back to NOMINAL. Rehearsal successful.

**2026-09-22 16:00Z** — Flight software v2.3.1 approved for upload. Main changes: scheduler fixes, and the EPS housekeeping packet is restructured to match ICD rev C. Activation at 2026-09-23 00:00Z.

**2026-09-23 00:05Z** — FSW v2.3.1 active. No issues observed.

**2026-09-27 19:00Z** — Long loss of signal (LOS) expected because of a GS-1 scheduling conflict.

**2026-10-04 05:45Z** — Planned SAFE-mode entry, about 6 h, for an attitude-control software checkout. Payload is off and heaters are ON per the procedure.

**2026-10-04 12:00Z** — Back to NOMINAL.

**2026-10-09 10:02Z** — Unplanned OBC reboot (watchdog). Recovered automatically. GPS time sync re-acquired at about 13:00Z.

**2026-10-15 23:59Z** — End of the excerpt.

---

### Note: ICD rev C, EPS housekeeping fields (summary)

| Field | Unit | Notes |
|---|---|---|
| batt_voltage_V | V | pack terminal voltage |
| batt_current_A | A | pack current, positive = discharge |
| batt_temp_C | °C | pack thermistor. A value of -999 means the sensor read was invalid |
| soc_pct | % | coulomb-counter state of charge, reported by the battery management system |
| solar_array_current_A | A | total array output current |
| panel_temp_C | °C | +Z panel temperature |
| eclipse_flag | 0/1 | 1 = spacecraft is in Earth's shadow |
| mode | enum | NOMINAL / PAYLOAD / SAFE |
