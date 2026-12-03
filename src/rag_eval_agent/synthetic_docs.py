"""Synthetic engineering documents for the fictional AX-200 aircraft, with known ground truth.

All parts, suppliers and values are invented. The texts come from fixed templates plus a
seeded random generator, so every run produces the same documents.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta

DOC_TYPES = ("specification", "test_report", "ncr", "maintenance_report")
ID_PREFIX = {"specification": "SPEC", "test_report": "TR", "ncr": "NCR", "maintenance_report": "MR"}
PDF_EVERY_NTH = 3  # every third document is written as PDF, the rest as Markdown


@dataclass(frozen=True)
class Failure:
    """A failed qualification test and how it was fixed."""

    finding: str
    root_cause: str
    corrective_action: str


@dataclass(frozen=True)
class Part:
    """A fictional part, its name variants (aliases) and its key facts."""

    part_id: str
    name: str
    aliases: tuple[str, ...]
    system: str
    supplier: str
    rating: str
    material: str
    service_life_fh: int
    test_name: str
    acceptance: str
    failure: Failure | None = None


@dataclass(frozen=True)
class Document:
    """One generated document plus its ground-truth labels."""

    doc_id: str
    doc_type: str
    part_id: str
    title: str
    text: str
    fmt: str                     # "md" or "pdf"
    mentions: tuple[str, ...]    # part names as written in the text


PARTS: tuple[Part, ...] = (
    Part("P01", "Hydraulic Pump Valve 7",
         ("HPV-7", "HPV 07", "Hydraulic Pump Valve 7", "hyd. pump valve #7"),
         "hydraulic system", "Brenmoor Fluid Systems", "Operating pressure: 3000 psi",
         "aluminium body, nitrile seals", 20000,
         "proof pressure test", "4500 psi for 5 minutes, no leakage",
         Failure("Leakage at the main seal at 4200 psi.",
                 "The nitrile seal material hardened at high fluid temperature (above 110 deg C).",
                 "Seal material changed to fluorocarbon (FKM). Drawing updated to revision C.")),
    Part("P02", "Hydraulic Pump Valve 17",
         ("HPV-17", "HPV 17", "Hydraulic Pump Valve 17", "hyd. pump valve #17"),
         "hydraulic system", "Brenmoor Fluid Systems", "Operating pressure: 3000 psi",
         "stainless steel body, fluorocarbon seals", 25000,
         "proof pressure test", "4500 psi for 5 minutes, no leakage"),
    Part("P03", "Flap Control Actuator 3",
         ("FCA-3", "FCA 03", "Flap Control Actuator 3", "flap ctrl. actuator #3"),
         "flight control system", "Altavex Components", "Maximum load: 18 kN",
         "titanium rod, bronze rod-end bearing", 30000,
         "endurance cycle test", "10000 full cycles without loss of function",
         Failure("Excessive play at the rod-end bearing after 8200 cycles.",
                 "Bearing wear caused by a lubrication interval that was too long.",
                 "Grease fitting added; lubrication interval set to every 500 flight hours.")),
    Part("P04", "Landing Gear Strut 12",
         ("LGS-12", "LGS 12", "Landing Gear Strut 12", "ldg. gear strut #12"),
         "landing gear", "Altavex Components", "Maximum static load: 95 kN",
         "high-strength steel, chrome-plated piston", 40000,
         "drop test", "drop from 0.6 m at maximum weight without permanent deformation"),
    Part("P05", "Fuel Pressure Sensor 2",
         ("FPS-2", "FPS 02", "Fuel Pressure Sensor 2", "fuel press. sensor #2"),
         "fuel system", "Quillon Sensorik", "Measuring range: 0 to 100 psi",
         "stainless steel housing, tin-plated connector pins", 15000,
         "vibration test", "2 hours random vibration at 10 g without signal loss",
         Failure("Signal dropouts of up to 40 ms during vibration.",
                 "Fretting corrosion at the tin-plated connector pins.",
                 "Connector pins changed to gold plating; locking clip added to the connector.")),
    Part("P06", "Cabin Temperature Valve 5",
         ("CTV-5", "CTV 05", "Cabin Temperature Valve 5", "cabin temp. valve #5"),
         "air conditioning system", "Quillon Sensorik", "Control range: 15 to 30 deg C",
         "aluminium body, PTFE seat", 20000,
         "thermal cycling test", "500 cycles between -55 and +85 deg C without leakage"),
    Part("P07", "Brake Control Unit 1",
         ("BCU-1", "BCU 01", "Brake Control Unit 1", "brake ctrl. unit #1"),
         "landing gear", "Altavex Components", "Supply voltage: 28 V DC",
         "aluminium housing, shielded cable harness", 30000,
         "electromagnetic interference (EMI) test", "no unwanted brake pressure change above 2 percent",
         Failure("Brake pressure command fluctuated by 6 percent during the EMI test.",
                 "The cable shield was not grounded at the connector end.",
                 "360-degree shield termination added at the connector; wiring drawing updated.")),
    Part("P08", "Oil Cooler Pump 4",
         ("OCP-4", "OCP 04", "Oil Cooler Pump 4", "oil cooler pmp #4"),
         "engine oil system", "Brenmoor Fluid Systems", "Flow rate: 40 litres per minute",
         "aluminium housing, steel impeller", 20000,
         "flow test", "at least 40 litres per minute at 60 psi"),
)

ROUTINE_FINDINGS = (
    ("No findings.", "None required."),
    ("Minor surface corrosion on the mounting bracket.", "Cleaned and corrosion protection applied."),
    ("Slight wear marks, within limits.", "Monitor at the next scheduled check."),
)


def make_doc_id(doc_type: str, number: int) -> str:
    """Return a document ID such as 'TR-003'."""
    return f"{ID_PREFIX[doc_type]}-{number:03d}"


class _AliasCycler:
    """Hands out two aliases per document, shifting by one each time, so every variant is used everywhere."""

    def __init__(self) -> None:
        self._next: dict[str, int] = {}

    def pair(self, part: Part) -> tuple[str, str]:
        """Return (title alias, body alias) for the next document about this part."""
        i = self._next.get(part.part_id, 0)
        self._next[part.part_id] = i + 1
        n = len(part.aliases)
        return part.aliases[i % n], part.aliases[(i + 1) % n]


def _spec_text(doc_id: str, part: Part, a: str, b: str, day: date) -> str:
    """Write a specification."""
    return f"""# Specification {doc_id}: {a}

Document ID: {doc_id}
Date: {day.isoformat()}
Revision: B
Aircraft: AX-200
System: {part.system}
Supplier: {part.supplier}

## Scope
This specification defines the requirements for the {b} used in the {part.system} of the AX-200 aircraft.

## Requirements
- {part.rating}
- Material: {part.material}
- Service life: {part.service_life_fh} flight hours
- Qualification test: {part.test_name}; acceptance criterion: {part.acceptance}

## Notes
Any deviation from this specification must be reported in a non-conformance report (NCR).
"""


def _test_text(doc_id: str, part: Part, a: str, b: str, day: date, serial: int,
               passed: bool, ncr_id: str | None = None) -> str:
    """Write a test report; a failed test refers to its NCR, a retest refers back to it."""
    if passed and ncr_id:
        context = f"Retest after the corrective action from {ncr_id}."
    else:
        context = "First qualification test."
    if passed:
        result = "PASS\nAll acceptance criteria were met."
        conclusion = f"The {b} meets the requirement."
    else:
        result = f"FAIL\n{part.failure.finding}"
        conclusion = f"The {b} does not meet the requirement. Non-conformance report {ncr_id} was raised."
    return f"""# Test Report {doc_id}: {part.test_name} of {a}

Document ID: {doc_id}
Date: {day.isoformat()}
Aircraft: AX-200
Test object: {a}, serial number SN-{serial}

## Procedure
{context} Test: {part.test_name}. Acceptance criterion: {part.acceptance}.

## Result
{result}

## Conclusion
{conclusion}
"""


def _ncr_text(doc_id: str, part: Part, a: str, b: str, day: date, test_id: str, retest_id: str) -> str:
    """Write a non-conformance report with root cause and corrective action."""
    f = part.failure
    return f"""# Non-Conformance Report {doc_id}: {a}

Document ID: {doc_id}
Date: {day.isoformat()}
Aircraft: AX-200
Raised from: test report {test_id}

## Description of non-conformance
During the {part.test_name} of the {b}: {f.finding}

## Root cause
{f.root_cause}

## Corrective action
{f.corrective_action}

## Status
Closed. The corrective action was verified by test report {retest_id}.
"""


def _maintenance_text(doc_id: str, part: Part, a: str, b: str, day: date,
                      msn: int, hours: int, finding: str, action: str) -> str:
    """Write a maintenance report from a scheduled inspection."""
    return f"""# Maintenance Report {doc_id}: {a}

Document ID: {doc_id}
Date: {day.isoformat()}
Aircraft: AX-200, serial MSN {msn:04d}
Flight hours: {hours}

## Work performed
Scheduled inspection of the {b}.

## Findings
{finding}

## Action
{action}
"""


def build_documents(seed: int = 42) -> list[Document]:
    """Create all documents for all parts; the same seed always gives the same result."""
    rng = random.Random(seed)
    aliases = _AliasCycler()
    counters = {t: 0 for t in DOC_TYPES}
    docs: list[Document] = []

    def new_id(doc_type: str) -> str:
        counters[doc_type] += 1
        return make_doc_id(doc_type, counters[doc_type])

    def add(doc_id: str, doc_type: str, part: Part, a: str, b: str, text: str) -> None:
        fmt = "pdf" if (len(docs) + 1) % PDF_EVERY_NTH == 0 else "md"
        title = text.splitlines()[0].lstrip("# ")
        docs.append(Document(doc_id, doc_type, part.part_id, title, text, fmt, tuple(dict.fromkeys((a, b)))))

    for part in PARTS:
        start = date(2025, 1, 6) + timedelta(days=rng.randint(0, 60))

        doc_id = new_id("specification")
        a, b = aliases.pair(part)
        add(doc_id, "specification", part, a, b, _spec_text(doc_id, part, a, b, start))

        test_day = start + timedelta(days=rng.randint(30, 60))
        if part.failure:
            test_id, ncr_id, retest_id = new_id("test_report"), new_id("ncr"), new_id("test_report")
            a, b = aliases.pair(part)
            add(test_id, "test_report", part, a, b,
                _test_text(test_id, part, a, b, test_day, rng.randint(10000, 99999), False, ncr_id))
            a, b = aliases.pair(part)
            add(ncr_id, "ncr", part, a, b,
                _ncr_text(ncr_id, part, a, b, test_day + timedelta(days=3), test_id, retest_id))
            a, b = aliases.pair(part)
            add(retest_id, "test_report", part, a, b,
                _test_text(retest_id, part, a, b, test_day + timedelta(days=45),
                           rng.randint(10000, 99999), True, ncr_id))
        else:
            test_id = new_id("test_report")
            a, b = aliases.pair(part)
            add(test_id, "test_report", part, a, b,
                _test_text(test_id, part, a, b, test_day, rng.randint(10000, 99999), True))

        for k in range(2):
            mr_id = new_id("maintenance_report")
            if part.failure:
                finding = f"No recurrence of the earlier problem ({part.failure.finding.rstrip('.').lower()})."
                action = "None required."
            else:
                finding, action = rng.choice(ROUTINE_FINDINGS)
            a, b = aliases.pair(part)
            day = test_day + timedelta(days=120 + 150 * k + rng.randint(0, 30))
            add(mr_id, "maintenance_report", part, a, b,
                _maintenance_text(mr_id, part, a, b, day, rng.randint(1, 30),
                                  rng.randint(800, 4000) + 1500 * k, finding, action))

    return docs
