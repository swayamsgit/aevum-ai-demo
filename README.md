# Aevum AI layer (demo)

Working prototype of the planned Aevum intelligence layer for an aluminium-air power system (Build 2036 entry).
All sensor data is SIMULATED (no cell hardware yet) and both models are trained on simulated data. This demonstrates the software, not hardware performance.

Live demo: https://aevum-energy.pages.dev/ai-demo.html

Files
- index.html: the demo (models and simulator inlined; open in any browser, no server).
- sim.py: physics-style stack simulator (voltage, heat, corrosion, hydrogen, faults).
- gen.py, train.py: generate data and train two small neural networks in NumPy.
- sim.js, jstest.js, jdeb.js: JavaScript port of the simulator, a parity test of the exported models, and a false-alarm / detection-delay test.
- models.json: trained weights and held-out metrics.

Models
1. Fuel-used estimator, MLP 4-24-24-1. Corrects coulomb counting for corrosion losses. Held-out error 0.8% of the anode vs 4.0% for coulomb counting alone.
2. Fault classifier, MLP 6-32-32-5 (normal, hydroxide build-up, low electrolyte, cooling failure, hydrogen leak). 93.4% held-out accuracy; cooling failure recall is only 56% and is flagged about 30 simulated minutes after onset.

Evaluation split: simulated runs are generated one after another and the last 20% of samples is held out, so test samples come from different runs (at most one run straddles the boundary).
Limits: simplified simulator, illustrative 1.5 kg anode and 30-cell stack, scores are not calibrated, actions shown are demonstrations, not safety advice.

Run: python3 gen.py && python3 train.py && node jstest.js && node jdeb.js
(files expect to sit in one folder; index.html is regenerated from a template not included here)
