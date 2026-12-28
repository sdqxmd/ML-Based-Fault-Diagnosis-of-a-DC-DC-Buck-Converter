<!-- HEADER -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0D1117,50:1D4ED8,100:F97316&height=120&section=header" alt="Blue and orange wave header" />

<h1 align="center">⚡ ML-Based Fault Diagnosis of a DC-DC Buck Converter</h1>

<h3 align="center">Using Simulation, Signal Features &amp; Machine Learning</h3>

<p align="center">
  <b>MATLAB/Simulink · Python · Feature Engineering · ML Training</b>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=21&duration=2800&pause=1200&color=38BDF8&center=true&vCenter=true&width=850&height=60&lines=Simulate+a+closed-loop+buck+converter.;Find+faults+that+the+controller+hides.;Train+on+Python+data.+Test+on+Simulink+data." alt="Animated introduction to simulation, hidden faults, and model testing" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PROJECT-Micro_Project-6366F1?style=for-the-badge&labelColor=161B22" alt="Micro project" />
  <img src="https://img.shields.io/badge/SIMULATION_%26_ML-Complete-10B981?style=for-the-badge&labelColor=161B22" alt="Simulation and machine learning complete" />
  <img src="https://img.shields.io/badge/NEXT-Hardware_Testing-38BDF8?style=for-the-badge&labelColor=161B22" alt="Hardware testing is future work" />
</p>

<p align="center">
  <a href="./Simulations%20and%20ML%20models"><img src="https://img.shields.io/badge/Simulation_%26_ML_Folder-1D4ED8?style=for-the-badge&logo=github&logoColor=white" alt="Browse the simulation and ML folder" /></a>
  <a href="./Project%20Images"><img src="https://img.shields.io/badge/Project_Images-161B22?style=for-the-badge&logo=github&logoColor=F97316" alt="Browse project images" /></a>
</p>

<p align="center">
  <a href="#overview">Overview</a>
  &nbsp;•&nbsp;
  <a href="#simulation">Simulation</a>
  &nbsp;•&nbsp;
  <a href="#project-files">Project Files</a>
  &nbsp;•&nbsp;
  <a href="#dataset">Dataset</a>
  &nbsp;•&nbsp;
  <a href="#machine-learning">Results</a>
  &nbsp;•&nbsp;
  <a href="#limitations">Limitations</a>
  &nbsp;•&nbsp;
  <a href="#roadmap">Roadmap</a>
  &nbsp;•&nbsp;
  <a href="#team">About</a>
</p>

---

<!-- OVERVIEW -->
<a name="overview"></a>
<h2 align="center">🔍 Finding Faults the Controller Hides</h2>

<p align="center">
  This micro project detects and identifies <b>three faults in a closed-loop DC-DC buck converter</b><br />
  using voltage, current, and duty-cycle signals.
</p>

<p align="center">
  The controller holds the measured output near 12 V even when the capacitor ages or the voltage sensor drifts.<br />
  A simple voltage limit therefore misses these faults, while a tight ripple limit gives false alarms.
</p>

<p align="center">
  On simulated runs the models had never seen, Random Forest and the MLP both reached <b>94.9% accuracy</b>,<br />
  compared with 73.2% for fixed thresholds.
</p>

---

<!-- FAULTS -->
<h2 align="center">🩺 What Is Detected?</h2>

<table align="center">
  <thead>
    <tr>
      <th align="center">Class</th>
      <th align="center">What Happens</th>
      <th align="center">How It Shows</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">🟢 <b>Normal</b></td>
      <td align="center">Steady operation, load steps, and input-voltage steps</td>
      <td align="center">Brief dips that recover</td>
    </tr>
    <tr>
      <td align="center">🔴 <b>Open Switch</b></td>
      <td align="center">The MOSFET stops conducting</td>
      <td align="center">Current and output fall to zero, and duty reaches 0.95</td>
    </tr>
    <tr>
      <td align="center">🟡 <b>Capacitor Degradation</b></td>
      <td align="center">Capacitance falls 20–50% and ESR rises 2.5–6 times</td>
      <td align="center">More 20 kHz ripple while the average stays at 12 V</td>
    </tr>
    <tr>
      <td align="center">🟠 <b>Sensor Fault</b></td>
      <td align="center">Gain error of 10–22% or offset of 0.6–2.0 V</td>
      <td align="center">Duty moves away from V<sub>ref</sub> / V<sub>in</sub></td>
    </tr>
  </tbody>
</table>

<p align="center">
  <a href="./Simulations%20and%20ML%20models/results/figures/fig1_fault_waveforms.png">
    <img src="./Simulations%20and%20ML%20models/results/figures/fig1_fault_waveforms.png" width="85%" alt="Output voltage and inductor current for the four classes" />
  </a>
</p>

---

<!-- SIMULATION -->
<a name="simulation"></a>
<h2 align="center">⚡ Inside the MATLAB/Simulink Model</h2>

<p align="center">
  <a href="./Project%20Images/Simulink%20Model.png">
    <img src="./Project%20Images/Simulink%20Model.png" width="100%" alt="Simulink model of the buck converter with PWM, PI control, sensors and fault inputs" />
  </a>
</p>

<p align="center">
  <sub>Click the image to inspect the full diagram.</sub>
</p>

<table align="center">
  <thead>
    <tr>
      <th align="center">Part</th>
      <th align="center">Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>Input Voltage</b></td>
      <td align="center">24 V nominal, varied from 18 to 30 V</td>
    </tr>
    <tr>
      <td align="center"><b>Output Voltage</b></td>
      <td align="center">12 V, regulated</td>
    </tr>
    <tr>
      <td align="center"><b>Load</b></td>
      <td align="center">3–12 Ω, about 1–4 A</td>
    </tr>
    <tr>
      <td align="center"><b>Switching Frequency</b></td>
      <td align="center">20 kHz</td>
    </tr>
    <tr>
      <td align="center"><b>Inductor</b></td>
      <td align="center">470 µH, 0.08 Ω</td>
    </tr>
    <tr>
      <td align="center"><b>Output Capacitor</b></td>
      <td align="center">220 µF, 0.05 Ω ESR when healthy</td>
    </tr>
    <tr>
      <td align="center"><b>PI Controller</b></td>
      <td align="center">K<sub>p</sub> = 0.02, K<sub>i</sub> = 45, duty limited to 0.05–0.95</td>
    </tr>
  </tbody>
</table>

<h3 align="center">✅ Two Simulators, Same Behaviour</h3>

<p align="center">
  The converter was built in both Simulink and Python. With the same settings, their averages agree closely.
</p>

<table align="center">
  <thead>
    <tr>
      <th align="center">Case</th>
      <th align="center">Output Voltage<br />Simulink / Python</th>
      <th align="center">Inductor Current<br />Simulink / Python</th>
      <th align="center">Duty Cycle<br />Simulink / Python</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">Normal (run 1)</td>
      <td align="center">12.00 / 12.00 V</td>
      <td align="center">1.73 / 1.73 A</td>
      <td align="center">0.456 / 0.461</td>
    </tr>
    <tr>
      <td align="center">Open switch (run 45)</td>
      <td align="center">0.02 / 0.02 V</td>
      <td align="center">0.00 / 0.00 A</td>
      <td align="center">0.950 / 0.950</td>
    </tr>
    <tr>
      <td align="center">Capacitor degradation (run 90)</td>
      <td align="center">12.00 / 12.00 V</td>
      <td align="center">3.04 / 3.03 A</td>
      <td align="center">0.492 / 0.501</td>
    </tr>
    <tr>
      <td align="center">Sensor fault (run 125)</td>
      <td align="center">12.00 / 12.00 V</td>
      <td align="center">1.56 / 1.56 A</td>
      <td align="center">0.532 / 0.538</td>
    </tr>
  </tbody>
</table>

<p align="center">
  <sub>Measured output, averaged over the last 10 ms of each run.</sub>
</p>

---

<!-- PROJECT FILES -->
<a name="project-files"></a>
<h2 align="center">📂 Project Files</h2>

<table align="center">
  <thead>
    <tr>
      <th align="center">Folder</th>
      <th align="center">Contents</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="./Simulations%20and%20ML%20models/matlab"><b>matlab</b></a></td>
      <td align="center">Simulink model and a script that runs any case</td>
    </tr>
    <tr>
      <td align="center"><a href="./Simulations%20and%20ML%20models/python"><b>python</b></a></td>
      <td align="center">Simulator, feature extraction, training, and cross-check scripts</td>
    </tr>
    <tr>
      <td align="center"><a href="./Simulations%20and%20ML%20models/data"><b>data</b></a></td>
      <td align="center">Run settings, extracted features, and Simulink recordings</td>
    </tr>
    <tr>
      <td align="center"><a href="./Simulations%20and%20ML%20models/results"><b>results</b></a></td>
      <td align="center">Metrics and figures</td>
    </tr>
    <tr>
      <td align="center"><a href="./Project%20Images"><b>Project Images</b></a></td>
      <td align="center">Simulink model image</td>
    </tr>
  </tbody>
</table>

<h3 align="center">▶️ How to Run</h3>

**Python**, from the `Simulations and ML models/python` folder:

```bash
pip install -r requirements.txt
python 01_simulate_buck_dataset.py    # creates the 160 raw recordings
python 02_extract_features.py         # creates features.csv
python 03_train_and_evaluate.py       # trains, tests, and draws the figures
python 04_cross_check_simulink.py     # tests the models on Simulink data
```

Run the steps in order the first time, because step 3 uses the recordings from step 1 to draw its figures. Step 4 also works on its own with the included files.
`03_train_sklearn_reference.py` is an optional scikit-learn version with a different data split.

**MATLAB** (with Simulink and Simscape), from the `Simulations and ML models/matlab` folder:

```matlab
run_buck_model        % normal operation with a load step
run_buck_model(45)    % open-switch fault
run_buck_model(90)    % capacitor degradation
run_buck_model(125)   % sensor fault
```

---

<!-- DATASET -->
<a name="dataset"></a>
<h2 align="center">🗂️ Building the Dataset</h2>

<table align="center">
  <thead>
    <tr>
      <th align="center">Item</th>
      <th align="center">Details</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>Simulated Runs</b></td>
      <td align="center">160 in Python, 40 for each class</td>
    </tr>
    <tr>
      <td align="center"><b>Signals</b></td>
      <td align="center">Output voltage, inductor current, input voltage, and duty cycle at 200 kHz</td>
    </tr>
    <tr>
      <td align="center"><b>Noise</b></td>
      <td align="center">30 mV, 20 mA, and 50 mV RMS on the measured signals</td>
    </tr>
    <tr>
      <td align="center"><b>Windows</b></td>
      <td align="center">1,440 windows of 2 ms, 9 from each run</td>
    </tr>
    <tr>
      <td align="center"><b>Features</b></td>
      <td align="center">22: voltage, current, duty, 20/40/60 kHz content, and physics-based values</td>
    </tr>
    <tr>
      <td align="center"><b>Split</b></td>
      <td align="center">121 runs for training and 39 for testing</td>
    </tr>
    <tr>
      <td align="center"><b>Independent Check</b></td>
      <td align="center">160 more runs from Simulink, at different operating points</td>
    </tr>
  </tbody>
</table>

<p align="center">
  <b>All windows from one run stay on the same side of the split,</b><br />
  so the models are always tested on runs they have not seen.
</p>

<p align="center">
  <a href="./Simulations%20and%20ML%20models/results/figures/fig2_physics_signatures.png">
    <img src="./Simulations%20and%20ML%20models/results/figures/fig2_physics_signatures.png" width="85%" alt="20 kHz ripple separates capacitor degradation, and the duty residual separates sensor faults" />
  </a>
</p>

<p align="center">
  20 kHz ripple reveals capacitor degradation. The difference between the duty cycle and V<sub>ref</sub> / V<sub>in</sub> reveals sensor faults.
</p>

---

<!-- MACHINE LEARNING -->
<a name="machine-learning"></a>
<h2 align="center">🧠 Machine Learning Results</h2>

<h3 align="center">🎯 Test on Unseen Runs</h3>

<table align="center">
  <thead>
    <tr>
      <th align="center">Method</th>
      <th align="center">Accuracy</th>
      <th align="center">F1 (macro)</th>
      <th align="center">False Alarms on Normal Windows</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>Random Forest</b></td>
      <td align="center">94.9%</td>
      <td align="center">0.947</td>
      <td align="center">9.9%</td>
    </tr>
    <tr>
      <td align="center"><b>MLP Neural Network</b></td>
      <td align="center">94.9%</td>
      <td align="center">0.947</td>
      <td align="center">0.0%</td>
    </tr>
    <tr>
      <td align="center">RBF-SVM</td>
      <td align="center">88.0%</td>
      <td align="center">0.877</td>
      <td align="center">14.8%</td>
    </tr>
    <tr>
      <td align="center">Fixed thresholds (no ML)</td>
      <td align="center">73.2%</td>
      <td align="center">0.682</td>
      <td align="center">87.6%</td>
    </tr>
  </tbody>
</table>

<p align="center">
  <sub>351 windows from 39 test runs, including 81 normal windows.</sub>
</p>

<h3 align="center">🔁 Independent Check on Simulink Data</h3>

<p align="center">
  The models were trained only on Python data, then tested on all 160 Simulink runs without any retuning.
</p>

<table align="center">
  <thead>
    <tr>
      <th align="center">Method</th>
      <th align="center">Accuracy</th>
      <th align="center">F1 (macro)</th>
      <th align="center">False Alarms on Normal Windows</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>Random Forest</b></td>
      <td align="center"><b>98.6%</b></td>
      <td align="center">0.986</td>
      <td align="center">0.0%</td>
    </tr>
    <tr>
      <td align="center"><b>MLP Neural Network</b></td>
      <td align="center"><b>96.4%</b></td>
      <td align="center">0.964</td>
      <td align="center">5.0%</td>
    </tr>
    <tr>
      <td align="center">RBF-SVM</td>
      <td align="center">84.6%</td>
      <td align="center">0.846</td>
      <td align="center">26.1%</td>
    </tr>
    <tr>
      <td align="center">Fixed thresholds (no ML)</td>
      <td align="center">77.7%</td>
      <td align="center">0.759</td>
      <td align="center">71.4%</td>
    </tr>
  </tbody>
</table>

<h3 align="center">🩺 F1 Score for Each Class</h3>

<table align="center">
  <thead>
    <tr>
      <th align="center">Class</th>
      <th align="center">Random Forest</th>
      <th align="center">MLP</th>
      <th align="center">RBF-SVM</th>
      <th align="center">Fixed Thresholds</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">Normal</td>
      <td align="center">0.89</td>
      <td align="center">0.90</td>
      <td align="center">0.77</td>
      <td align="center">0.19</td>
    </tr>
    <tr>
      <td align="center">Open Switch</td>
      <td align="center">1.00</td>
      <td align="center">1.00</td>
      <td align="center">1.00</td>
      <td align="center">1.00</td>
    </tr>
    <tr>
      <td align="center">Capacitor Degradation</td>
      <td align="center">0.99</td>
      <td align="center">1.00</td>
      <td align="center">0.99</td>
      <td align="center">0.64</td>
    </tr>
    <tr>
      <td align="center">Sensor Fault</td>
      <td align="center">0.91</td>
      <td align="center">0.89</td>
      <td align="center">0.75</td>
      <td align="center">0.90</td>
    </tr>
  </tbody>
</table>

<p align="center">
  <a href="./Simulations%20and%20ML%20models/results/figures/fig3_confusion_matrices.png">
    <img src="./Simulations%20and%20ML%20models/results/figures/fig3_confusion_matrices.png" width="85%" alt="Confusion matrices for the four methods" />
  </a>
</p>

<p align="center">
  Open-switch faults and capacitor degradation are almost always identified.<br />
  <b>Mild sensor drift is the hardest fault:</b> the MLP missed two of the ten sensor-fault test runs completely.
</p>

<p align="center">
  <a href="./Simulations%20and%20ML%20models/results/figures/fig4_comparison_and_importance.png">
    <img src="./Simulations%20and%20ML%20models/results/figures/fig4_comparison_and_importance.png" width="85%" alt="Model comparison and the ten most important Random Forest features" />
  </a>
</p>

---

<!-- LIMITATIONS -->
<a name="limitations"></a>
<h2 align="center">📏 Limitations</h2>

- All data is simulated. The models have not been tested on a real converter.
- The two simulators share the same circuit design and fault types, so the Simulink check does not replace hardware testing.
- The fixed-threshold method is a simple comparison. Its ripple limit is affected by sensor noise, so it gives many false alarms even in steady operation.
- The main test set has only 12 windows, from 4 runs, recorded just after a load or input step. False-alarm rates during such changes are therefore uncertain.
- Some recordings still contain start-up oscillation, because the first 35 ms is not always enough for the converter to settle.
- Each run contains only one fault. Combined faults were not studied.

---

<!-- WORKFLOW -->
<h2 align="center">🔄 How It Works</h2>

```mermaid
flowchart TD
    A["Buck converter model"] --> B["Python simulator: 160 runs"]
    A --> C["Simulink model: 160 runs"]
    B --> D["2 ms windows and 22 features"]
    D --> E["Train and tune on 121 runs"]
    E --> F["Test on 39 unseen runs"]
    E --> G["Independent check"]
    C --> G
    F -.-> H["Hardware testing (future work)"]
    G -.-> H
```

---

<!-- ROADMAP -->
<a name="roadmap"></a>
<h2 align="center">🚧 Project Roadmap</h2>

- [x] Model the closed-loop buck converter in Python and Simulink.
- [x] Simulate normal operation and three faults.
- [x] Extract features without mixing training and test runs.
- [x] Compare Random Forest, SVM, and MLP with fixed thresholds.
- [x] Check the trained models on Simulink data.
- [ ] Improve detection of mild sensor drift by including conduction losses.
- [ ] Study combined faults.
- [ ] Test on a hardware converter.

---

<!-- TEAM -->
<a name="team"></a>
<h2 align="center">👨‍💻 About the Project</h2>

<p align="center">
  Group micro project for the course <b>Artificial Intelligence for Power Electronics</b><br />
  Jamia Millia Islamia, New Delhi
</p>

<table align="center">
  <tr>
    <td align="center" valign="top">
      <h3>Mohammad Sadique</h3>
      <p>Electrical Engineering</p>
      <p>
        <a href="https://github.com/sdqxmd"><img src="https://img.shields.io/badge/GitHub-161B22?style=for-the-badge&logo=github&logoColor=38BDF8" alt="Mohammad Sadique on GitHub" /></a>
        <a href="https://www.linkedin.com/in/mdsdq/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge" alt="Mohammad Sadique on LinkedIn" /></a>
      </p>
    </td>
  </tr>
</table>

---

<!-- COPYRIGHT -->
<a name="copyright"></a>
<h2 align="center">📜 Copyright &amp; Use</h2>

<p align="center">
  <b>Copyright © 2026 Mohammad Sadique and project team. All rights reserved.</b>
</p>

<p align="center">
  Please ask for permission before reusing the original models, code, or data, and credit the project when referring to this work.
</p>

<p align="center">
  <sub>MATLAB, Simulink, and the Python libraries belong to their respective owners.</sub>
</p>

<p align="center">
  <b>Simulate the converter. Find the hidden fault. Verify the result.</b>
</p>

<!-- FOOTER -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0D1117,50:1D4ED8,100:F97316&height=90&section=footer" alt="Blue and orange wave footer" />
