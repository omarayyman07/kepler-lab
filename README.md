<div align="center">

# Kepler: an autonomous desk lab

**A phone camera is the instrument, Muse Wonder is the scientist, and a human is the hands.**

An AI agent that runs the scientific method on a real physical experiment: it weighs competing hypotheses, designs the experiment that best separates them, quality-checks every recording, measures it with SAM 3.1, fits the competing laws, and decides what to run next.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![SAM 3.1](https://img.shields.io/badge/Meta-SAM%203.1-0467DF?logo=meta&logoColor=white)
![Muse Wonder](https://img.shields.io/badge/Meta-Muse%20Wonder%201.0-0467DF?logo=meta&logoColor=white)
![Tests](https://img.shields.io/badge/tests-20%20offline-success)
![License](https://img.shields.io/badge/license-MIT-blue)

**Meta Global AI Developer Hackathon** (Meta × Cerebral Valley, Nov 2026) · Indie Developer track · *Push the Frontier*

### [**▶ Watch the Kepler Lab Replay**](https://omarayyman07.github.io/kepler-lab/showcase/)

[Results](#results) •
[How it works](#how-it-works) •
[Measurement](#the-measurement-pipeline) •
[Meta models](#meta-models) •
[Quick start](#quick-start) •
[Engineering](#engineering-notes) •
[Limitations](#limitations)

</div>

https://github.com/user-attachments/assets/db5fd873-7df0-4a81-a3cd-86609f7a6ca4

> [!TIP]
> Every diagram in this README is a live Mermaid diagram. On GitHub, hover over a diagram and use the controls in its corner to **zoom, pan, or open it full screen**. Sections marked with ▸ expand when you click them.

---

## Overview

Kepler closes the loop between an AI scientist and the physical world using nothing more than household objects and a phone.

- **Hypothesis-driven:** it keeps several competing physical laws alive at once and chooses each experiment to tell them apart, rather than collecting data blindly.
- **A general-purpose model as the instrument:** SAM 3.1 segments and tracks the object in every frame from a text prompt, and the pipeline turns those masks into sub-pixel measurements.
- **Two models cross-check each other:** a technician model reviews every raw clip, and its verdict is checked against SAM and physics evidence, so neither model can veto a run alone.
- **Fully auditable:** every decision and every number goes into a lab notebook, and every published result ships with the raw SAM output it came from.

The **[Kepler Lab Replay](https://omarayyman07.github.io/kepler-lab/showcase/)** plays the real shoelace trial in your browser, with the SAM 3.1 track drawn over the footage and the competing laws, ΔBIC, and g updating cycle by cycle, using only what was known at each moment.

### At a glance

| | |
| :---: | --- |
| **0.0065%** | error in g from the live SAM 3.1 measurement chain on a synthetic clip |
| **10 / 10** | correct technician verdicts for Muse Wonder (Muse Spark 1.3: 7 / 10) |
| **ΔBIC = 49** | margin that ruled out the small-angle law on real footage |
| **$0.36** | cost of a full autonomous session that stopped by itself once its goals were met |
| **20** | offline tests, runnable with no API key |

---

## Results

All numbers below come from real runs. Simulated and real data are labelled separately.

### Real footage

| Setup | Result | What the evidence showed |
|---|---|---|
| Tomato on a heavy shoelace, L = 0.985 m ([results/tomato1](results/tomato1)) | g = 10.04 ± 0.05 m/s² (does not cover Cairo's ≈ 9.79) | The period implies an effective length of 0.962 m, 2.3 cm short of the measured L. Automatic flag: the swing is not a circle about the measured pivot (centre 5.3% of the radius to the side; the phone was ~14° off square). Most likely cause of the short effective length: the lace's own mass (not yet tested by weighing). |
| Keys on a ring, thick doubled cord, L = 0.58 m ([results/real1](results/real1)) | g = 10.30 ± 0.06 m/s² (best-ranked law; the exact law gives 10.21) | Period short, and rising with amplitude faster than the exact law allows (free coefficient 0.095 ± 0.006 against 1/16). Automatic flags: path 6.9% of the radius off the measured pivot, 26 frames with mask jumps. Diagnosis: not a simple pendulum (cord mass, keys swinging on the ring). |

On the shoelace run, the analysis still separated the physics cleanly:

| Competing law | Outcome |
| --- | --- |
| Small-angle (isochronous) period | Ruled out by ΔBIC = 49 |
| **Viscous + air-drag damping** | **Best-ranked damping law** |
| Pure air-drag damping | Lost by ΔBIC = 14 |
| Pure viscous damping | Lost by ΔBIC = 111 |

> [!IMPORTANT]
> **The two flagged runs are the point.** Kepler did not hand over a bare number. Its evidence checks flagged both runs, the error bars honestly fail to cover the local g, and the flagged data pointed to apparatus that is not a simple pendulum. Neither setup has been re-run with a thin, light string yet.

Both results reproduce from the cached SAM output with no video and no API key:

```bash
python -m kepler replay results/tomato1
```

### Simulated pendulum (ground truth known)

| Test | Result |
|---|---|
| Measurement chain, live SAM 3.1 on a synthetic clip | g = 9.80601 against a true 9.80665 (0.0065% off) |
| Autonomous session, Muse Wonder as scientist (offline colour tracker standing in for SAM) | Found the exact period law and viscous + air-drag damping; g = 9.80642 ± 0.025 against a true 9.80665. It stopped by itself after 3 of 4 trials, having met its goals ($0.36) |
| Technician A/B test (one clean and one faulty synthetic clip, 5 runs each per model) | Muse Wonder 10/10 correct verdicts, Muse Spark 1.3 7/10 |

### Status

> [!NOTE]
> The full autonomous loop has run end to end on a simulated pendulum. On real footage, the measurement pipeline is validated and the live console works, but **a complete live autonomous session on real hardware was not finished before the deadline.**

---

## How it works

Kepler runs a closed scientific loop. Each pass narrows down which physical laws survive.

```mermaid
flowchart LR
    plan["<b>1. Plan</b><br/>Muse Wonder picks the release<br/>angle that best separates<br/>the surviving laws"]
    run["<b>2. Run</b><br/>console guides the human:<br/>angle, pull distance, release"]
    check["<b>3. Check</b><br/>technician reviews<br/>the raw clip"]
    measure["<b>4. Measure</b><br/>SAM 3.1 tracks the bob<br/>in every frame"]
    decide["<b>5. Decide</b><br/>fit competing laws,<br/>rank by BIC"]
    nb[("Lab notebook")]
    stop(["Goals met:<br/>session ends"])

    plan --> run --> check
    check -- "bad run" --> run
    check -- "accepted" --> measure --> decide
    decide -- "next trial" --> plan
    decide -- "goals met" --> stop
    decide -. "every decision and number" .-> nb
```

| Step | What happens |
| --- | --- |
| **1. Plan** | Muse Wonder lists the laws still alive and chooses the release angle where their predictions differ most relative to the measurement noise. |
| **2. Run** | The console tells the human exactly what to do: the angle, how many centimetres to pull for this string length, and when to release. |
| **3. Check** | Muse Wonder watches the raw clip and rejects bad runs (hand in frame, contact, camera motion). Its verdict is cross-checked against SAM and physics evidence. |
| **4. Measure** | SAM 3.1 tracks the bob in every frame, and the masks become sub-pixel measurements (see [the measurement pipeline](#the-measurement-pipeline)). |
| **5. Decide** | Competing period and damping laws are fitted and ranked by BIC, then the loop repeats. |

### One trial, step by step

```mermaid
sequenceDiagram
    autonumber
    participant Sci as Muse Wonder (scientist)
    participant C as Lab console
    actor H as Human
    participant P as Phone camera
    participant T as Muse Wonder (technician)
    participant S as SAM 3.1
    participant F as Physics fit

    Sci->>C: Next trial: release at 60°
    C->>H: Pull the bob the shown distance, then release
    H->>P: Release the bob while recording
    P->>T: Raw clip
    T-->>Sci: Verdict on the clip
    P->>S: Frames to track
    S->>F: Sub-pixel track of the bob
    F-->>Sci: Per-cycle periods, amplitudes, laws ranked by BIC
    Sci->>Sci: Log findings, choose the next trial
```

### No single model can veto a run

```mermaid
flowchart LR
    clip["Recorded clip"] --> tech["Technician verdict<br/>hand in frame, contact,<br/>camera motion"]
    clip --> sam["SAM evidence<br/>mask jumps, track gaps,<br/>edge-cut masks"]
    clip --> phys["Physics evidence<br/>pivot circle fit,<br/>timing consistency"]
    tech --> x{{"Cross-check"}}
    sam --> x
    phys --> x
    x --> ok["Accepted for analysis"]
    x --> flag["Rejected or flagged"]
```

---

## The measurement pipeline

```mermaid
flowchart LR
    vid["Phone video<br/>real per-frame timestamps"] --> seg["SAM 3.1<br/>segment and track the bob<br/>from a text phrase"]
    seg --> cen["Sub-pixel<br/>centroids"]
    cen --> piv["Pivot from a<br/>geometric circle fit"]
    str["String top found<br/>in the image"] -. "checks" .-> piv
    piv --> zc["Zero crossings timed<br/>to a fraction of a frame"]
    zc --> cyc["Per-cycle periods<br/>and amplitudes"]
    cyc --> fit["Fit competing laws"]
    fit --> bic{{"Rank by BIC"}}
```

### Competing laws

| Family | Candidate laws |
| --- | --- |
| **Period** | Small-angle (isochronous), series expansion, exact elliptic, free amplitude term |
| **Damping** | Viscous, air drag, Coulomb, combined |

Laws are compared with the **Bayesian Information Criterion (BIC)**, which rewards fit quality while penalising extra parameters, so a more complex law only wins when the data genuinely demands it.

---

## Meta models

| Model | Job | Why this model |
|---|---|---|
| **SAM 3.1** | The instrument: detects, segments, and tracks the bob in every frame from a text phrase | Pixel-precise masks with stable object identity; video costs $0.20 per 1,000 frames |
| **Muse Wonder 1.0** | The scientist: plans trials, writes analysis code, logs findings | Long-horizon planning and reliable tool calling |
| **Muse Wonder 1.0** | The technician: watches each raw clip before any number is trusted | Won the technician A/B test 10/10 against Muse Spark 1.3's 7/10 |

---

## Quick start

```bash
git clone https://github.com/omarayyman07/kepler-lab.git
cd kepler-lab
pip install -r requirements.txt
python -m pytest -q tests          # offline ground-truth tests, no API key needed
```

<details open>
<summary><b>▸ Reproduce the real results (no API key, no video)</b></summary>

<br/>

```bash
python -m kepler replay results/tomato1
python -m kepler replay results/real1
python -m kepler showcase --reuse   # rebuild the Lab Replay page in docs/showcase
```

</details>

<details>
<summary><b>▸ Measure your own clip</b></summary>

<br/>

Needs `MODEL_API_KEY` from dev.meta.ai:

```bash
python -m kepler measure clip.mp4 --length 0.80                  # one clip -> g, laws, plot, overlay video
python -m kepler measure clip.mp4 --length 0.80 --mock orange    # offline colour tracker instead of SAM
```

</details>

<details>
<summary><b>▸ Run an autonomous session with the live console</b></summary>

<br/>

```bash
python -m kepler console sessions/my_session           # terminal 1: the lab console in your browser
python -m kepler lab --length 0.80 --max-angle 60 --budget 6 --max-usd 5 \
    --drop clips/session --session sessions/my_session # terminal 2: the session
python -m kepler lab --length 0.80 --budget 4 --sim    # rehearsal on a simulated pendulum
```

Afterwards:

```bash
python -m kepler report sessions/my_session            # self-contained report.html
python scripts/make_demo.py sessions/my_session        # stitched demo video
```

</details>

> [!TIP]
> **Filming tips that matter:** use a heavy, compact bob on a thin, light string (not keys on a ring, not a shoelace); measure L from the pivot to the bob's centre; put the phone on a stand, square to the wall, in landscape; and keep the whole swing in frame.

---

## Engineering notes

| Principle | What it meant in practice |
| --- | --- |
| **Never trust timing assumptions** | Phones record at a variable frame rate, so every frame's real timestamp is read from the original file. Re-encoding moved some frames by up to 8 ms on a 60 fps phone clip, so the re-encoded copy's timestamps are not used. |
| **Pay once** | SAM and technician results are cached by clip contents, so re-analysis is free, and a published result ships with the raw SAM output it came from. A spend cap refuses to measure a clip that would take the session over budget. |
| **Fix bugs at the cause** | A 0.04 bias in the fitted drag exponent was traced to 4:2:0 chroma subsampling snapping the offline tracker's mask edges to a 2-pixel grid. The tracker was fixed and a regression test pins the cause. |
| **Corrections must earn their place** | Camera-motion correction is kept only if it makes the cycle timing more consistent. On the tomato clip it raised the period scatter from 5.3 to 9.7 ms (the swinging lace crossed the tracked feature), so it was not used. |
| **Test against ground truth** | 20 offline tests cover the parser path (SAM 3.1's documented wire format), ground-truth physics, camera shake, edge-cut masks, track gaps, the agent loop, and reproduction of the published real results. |

---

## Repository layout

| Path | Contents |
| --- | --- |
| `kepler/` | Pipeline, agent, console, experiment plugins |
| `kepler/experiments/` | Pendulum and falling-filter plugins |
| `tests/` | Offline ground-truth tests |
| `scripts/` | Smoke test, technician A/B test, demo-video builder, result publisher |
| `firmware/` | Optional servo + electromagnet releaser (ESP32/Arduino) |
| `results/` | Curated real results: cached SAM output, replay data, plots, overlay clips |

---

## Limitations

Documented openly rather than hidden:

- **Partly recall:** Muse Wonder already knows pendulum physics, so "rediscovering" the pendulum is partly recall. Kepler's contribution there is the measurement and the data-driven verdict; unfamiliar systems are the stronger test.
- **No real run covers local g yet:** both real setups were non-ideal pendulums. A re-run with a thin, light string is the next step.
- **Human release:** a human releases the bob. The servo releaser firmware exists but is untested.
- **Falling-filter experiment** is validated on synthetic data only.
- **No full live session on real footage** was completed before the deadline.

---

## Related work

- M. Schmidt and H. Lipson, "Distilling Free-Form Natural Laws from Experimental Data," *Science* 324 (2009). Discovered conservation laws from motion-tracked pendulums.
- B. Chen et al., "Automated discovery of fundamental variables hidden in experimental data," *Nature Computational Science* (2022). Found state variables directly from video.
- Recent LLM agents choose experiments to discover physics laws, mostly in simulation.

**Kepler's angle:** bring that closed loop to a real setup built from household objects, with a general-purpose segmentation model as the measuring instrument and two models cross-checking each other.

---

## License

MIT
