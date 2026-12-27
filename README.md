# EC627 Microeconometrics

Course materials for **EC627 Microeconometrics (เศรษฐมิติจุลภาค)**, Graduate Program, Faculty of Economics, Thammasat University.

## Course Overview

The course covers microeconometric methods with applications to real data across 8 chapters. Every chapter has a Python notebook that runs on Google Colab, an interactive slide deck, the lecture slides with Stata output, and the Stata do-file.

| Chapter | Topic | Python notebook | Key Stata commands |
|---------|-------|-----------------|--------------------|
| 1 | Overview Concepts and Linear Models | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap1_OLS.ipynb) | `regress`, `predict`, `estat ovtest`, `estat hettest` |
| 2 | Data Simulation (Monte Carlo) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap2_MonteCarlo.ipynb) | `set seed`, `runiform`, `simulate` |
| 3 | GLS Estimation, SUR, Survey Data | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap3_HetSUR.ipynb) | `nl`, `sureg`, `svyset`, `svy: regress` |
| 4 | IV Estimation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap4_IV.ipynb) | `ivregress 2sls/gmm/liml`, `estat endogenous`, `estat overid`, `estat firststage` |
| 5 | Quantile Regression | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap5_Quantile.ipynb) | `qreg`, `bsqreg`, `sqreg`, `nbreg`, `qcount` |
| 6 | Linear and Nonlinear Panel Models | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap6_Panel.ipynb) | `xtreg fe/re/be`, `hausman`, `xtlogit`, `xtpoisson`, `xtnbreg` |
| 7 | Regression Discontinuity Designs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap7_RD.ipynb) | `rdrobust`, `rdplot`, `rdbwselect`, `rddensity` |
| 8 | Difference in Differences | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap8_DID.ipynb) | `regress` with state and year effects, `cluster()`, `outreg2` |

## Repository Structure

```
EC627-Microeconometrics/
├── scripts/         # Python notebooks (.ipynb) and their source scripts (.py)
├── slides/          # Interactive reveal.js presentations (all 8 chapters)
├── lectures/        # Lecture slides (PDF) and Stata do-files, organized by chapter
│   └── chap1/ ~ chap8/
├── data/            # Datasets (.xlsx for Python, .dta for Stata)
└── assets/          # Images and logos
```

## Python Notebooks on Google Colab

### วิธีใช้ notebook (สำหรับนักศึกษา)

1. คลิกปุ่ม **Open in Colab** ของบทที่ต้องการในตารางด้านบน แล้วลงชื่อเข้าใช้ด้วยบัญชี Google
2. เลือกเมนู **Runtime > Run all** หรือรันทีละเซลล์จากบนลงล่างตามลำดับ
3. notebook ติดตั้งแพ็กเกจที่ Colab ยังไม่มี และดาวน์โหลดไฟล์ข้อมูลจาก repository นี้ให้เอง จึงไม่ต้องเตรียมไฟล์ล่วงหน้า
4. หากดาวน์โหลดข้อมูลไม่ได้ ให้ดาวน์โหลดไฟล์จากโฟลเดอร์ [`data/`](data/) แล้วอัปโหลดผ่านแถบ **Files** ทางซ้ายของ Colab จากนั้นรันเซลล์เดิมอีกครั้ง
5. หากต้องการเก็บงานของตนเอง ให้เลือก **File > Save a copy in Drive** ก่อนแก้ไข

คำอธิบายในแต่ละ notebook เป็นภาษาไทย ส่วนผลลัพธ์ที่พิมพ์ออกมาและข้อความในกราฟเป็นภาษาอังกฤษ ท้ายบทมีสรุป แบบฝึกหัด และเอกสารอ้างอิง

### Running locally

The notebooks were tested with Python 3.12. Install the packages with:

```
pip install pandas numpy scipy statsmodels matplotlib seaborn openpyxl linearmodels rdrobust
```

Run a chapter from the `scripts/` folder, for example `python Chap1_OLS.py`, or open the `.ipynb` file in Jupyter. The scripts look for their data in `data/` and download it from this repository when it is not found.

Each notebook is built from the `.py` file of the same name. To change a notebook, edit the `.py` file and rebuild:

```
python scripts/build_notebooks.py
```

## Interactive Slides

All 8 chapters include interactive **reveal.js** presentations with:

- Step-by-step explanations in Thai
- Interactive visualizations (sliders, canvas animations)
- Stata code with syntax highlighting
- Quizzes for self-assessment
- Decision trees for method selection

### วิธีเปิด Slides (สำหรับนักศึกษา)

**ขั้นตอนที่ 1: ดาวน์โหลดไฟล์**
- เข้าไปที่โฟลเดอร์ [`slides/`](slides/) ใน GitHub
- คลิกไฟล์บทที่ต้องการ เช่น `chap1_slides.html`
- กดปุ่ม **Download raw file** (ไอคอนลูกศรลง ↓ มุมขวาบน)
- ดาวน์โหลดแค่ไฟล์เดียว ใช้งานได้เลย (โลโก้ฝังอยู่ในไฟล์แล้ว)

> หรือจะโคลนทั้ง repo: `git clone https://github.com/tiraphap/EC627-Microeconometrics.git`

**ขั้นตอนที่ 2: เปิดในเว็บเบราว์เซอร์**
- ดับเบิลคลิกไฟล์ `.html` ที่ดาวน์โหลดมา จะเปิดในเบราว์เซอร์โดยอัตโนมัติ
- แนะนำ **Google Chrome** หรือ **Microsoft Edge**
- ต้องเชื่อมต่ออินเทอร์เน็ตขณะเปิดไฟล์

**ขั้นตอนที่ 3: การใช้งานสไลด์**
- กด **ลูกศรขวา →** เปลี่ยนหัวข้อ (section)
- กด **ลูกศรลง ↓** ดูสไลด์ย่อยในหัวข้อเดียวกัน
- กด **Esc** ดูภาพรวมทุกสไลด์ (overview mode)
- กด **F** เข้าโหมดเต็มจอ (fullscreen)
- สไลด์ที่มี **ปุ่ม/slider** สามารถกดโต้ตอบได้เลย
- สไลด์ **Quiz** กดเลือกคำตอบแล้วจะแสดงผลทันที

| File | Chapter | Highlights |
|------|---------|------------|
| `chap1_slides.html` | OLS & Linear Models | Kernel density toggle, residual diagnostics, retransformation demo |
| `chap2_slides.html` | Monte Carlo Simulation | Distribution explorer, CLT simulator, OLS simulation, endogeneity demo |
| `chap3_slides.html` | GLS, SUR, Survey | Heteroskedasticity visualizer, FGLS steps, SUR correlation, design effects |
| `chap4_slides.html` | Instrumental Variables | Endogeneity bias, 2SLS step-by-step, weak instruments, overidentification |
| `chap5_slides.html` | Quantile Regression | Check function, objective function, coefficient plot, QCR jittering |
| `chap6_slides.html` | Panel Data | Within/between variation, FE vs RE, Hausman test, incidental parameters |
| `chap7_slides.html` | Regression Discontinuity | RD plot simulator, sharp vs fuzzy, bandwidth selector, density test |
| `chap8_slides.html` | Difference-in-Differences | DID visualizer, common trends violation, event study plot, Autor (2003) |

## Stata

The do-file of each chapter is in `lectures/chapN/`, and the Stata datasets (`.dta`) are in `data/`. Each do-file loads its data by file name, so set Stata's working directory to the `data/` folder first:

```
cd "<path to the repository>/data"
do "../lectures/chap1/Chap 1.do"
```

User-written packages used by the do-files (the install command for each one is at the top of the do-file that needs it):

- `estout` (`esttab`), `outreg2`
- `ivreg2`, `ranktest`, `jive`
- `qcount`, `grqreg`, `qplot`
- `rdrobust` (with `rdplot`, `rdbwselect`), `rddensity`, `lpdensity`, `rdlocrand`

## Key Datasets

| Dataset | Chapter | Description |
|---------|---------|-------------|
| MEPS (Medical Expenditure) | 1, 4, 5 | Healthcare spending among elderly |
| NHANES II | 3 | National Health and Nutrition survey |
| SUR example | 3 | Drug expenditures and other medical costs |
| PSID Panel | 6 | Panel on log hourly wages (595 individuals, 1976–82) |
| Rand HIE | 6 | Health Insurance Experiment (coinsurance rates) |
| Head Start | 7 | Ludwig & Miller (2007) county-level mortality |
| Autor (2003) | 8 | Employment-at-will doctrine and temp employment |

## Instructor

**Assoc. Prof. Dr. Tiraphap Fakthong**
Faculty of Economics, Thammasat University

## License

Materials are provided for educational purposes. Please cite appropriately if using in your own teaching or research.
