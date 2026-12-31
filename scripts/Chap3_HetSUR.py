# MIT License
# Copyright (c) 2026 Tiraphap Fakthong
# See LICENSE file for full license text.

# %% [markdown]
# # บทที่ 3 การประมาณค่าด้วยวิธี GLS (Chapter 3: GLS Estimation)
#
# **EC627 เศรษฐมิติจุลภาค (Microeconometrics)** · รศ.ดร.ถิรภาพ ฟักทอง · คณะเศรษฐศาสตร์ มหาวิทยาลัยธรรมศาสตร์
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap3_HetSUR.ipynb)

# %% [markdown]
# ## วัตถุประสงค์ของบท
#
# บทนี้ศึกษาการประมาณค่าแบบจำลองถดถอยเชิงเส้น เมื่อค่าคลาดเคลื่อน (error term) มีความแปรปรวนไม่คงที่ หรือมีสหสัมพันธ์ (correlation) ระหว่างกัน กรณีดังกล่าวพบได้บ่อยในข้อมูลระดับบุคคลและครัวเรือน และมีผลโดยตรงต่อความน่าเชื่อถือของการอนุมานเชิงสถิติ (statistical inference)
#
# เมื่อศึกษาบทนี้แล้ว นักศึกษาสามารถอธิบายผลของความแปรปรวนไม่คงที่ (heteroskedasticity) ต่อ OLS ได้ สามารถทดสอบและสร้างแบบจำลองของความแปรปรวน แล้วประมาณค่าด้วยวิธี feasible generalized least squares (FGLS) และ weighted least squares (WLS) ได้ นอกจากนี้ นักศึกษายังสามารถประมาณค่าระบบสมการด้วยวิธี seemingly unrelated regression (SUR) ทดสอบข้อจำกัดข้ามสมการ และคำนวณความคลาดเคลื่อนมาตรฐาน (standard error) ที่สอดคล้องกับการออกแบบการสำรวจ ซึ่งประกอบด้วยน้ำหนัก การเกาะกลุ่ม และการแบ่งชั้นภูมิ

# %% [markdown]
# ## ข้อมูลและแหล่งอ้างอิงหลัก
#
# บทนี้ใช้ข้อมูล 3 ชุด ชุดที่ 1 เป็นข้อมูลที่สร้างขึ้นจากแบบจำลองที่ทราบค่าพารามิเตอร์จริง จำนวน 500 หน่วยสังเกต ชุดที่ 2 คือ `Chap3_surdata.xlsx` ซึ่งเป็นข้อมูลค่าใช้จ่ายด้านสุขภาพของผู้มีอายุ 65 ปีขึ้นไปในสหรัฐอเมริกา จาก Medical Expenditure Panel Survey (MEPS) หน่วยสังเกตคือบุคคล จำนวน 3,384 คน ชุดที่ 3 คือ `Chap3_nhanes2.xlsx` ซึ่งเป็นข้อมูลจาก Second National Health and Nutrition Examination Survey (NHANES II) ระหว่างปี 1976 ถึง 1980 หน่วยสังเกตคือบุคคล จำนวน 10,351 คน โดยการวิเคราะห์ในบทนี้ใช้เฉพาะผู้มีอายุ 21 ถึง 65 ปี จำนวน 8,136 คน
#
# | ชุดข้อมูล | ตัวแปร | ความหมาย | ชนิด |
# |---|---|---|---|
# | surdata | `ldrugexp` | log ของค่าใช้จ่ายด้านยาตามใบสั่งแพทย์ | ต่อเนื่อง |
# | surdata | `ltotothr` | log ของค่าใช้จ่ายทางการแพทย์อื่นที่ไม่ใช่ค่ายา | ต่อเนื่อง |
# | surdata | `age`, `age2` | อายุ (ปี) และอายุยกกำลังสอง | จำนวนนับ |
# | surdata | `educyr` | จำนวนปีการศึกษา | จำนวนนับ |
# | surdata | `actlim` | มีข้อจำกัดในการทำกิจกรรม (1 คือมี) | ตัวแปรหุ่น (dummy variable) |
# | surdata | `totchr` | จำนวนโรคเรื้อรัง | จำนวนนับ |
# | surdata | `medicaid` | ได้รับสิทธิ Medicaid (1 คือได้รับ) | ตัวแปรหุ่น |
# | surdata | `private` | มีประกันสุขภาพเอกชนเพิ่มเติม (1 คือมี) | ตัวแปรหุ่น |
# | surdata | `female` | เพศหญิง (1 คือหญิง) ใช้ในแบบฝึกหัด | ตัวแปรหุ่น |
# | surdata | `income` | รายได้ ใช้ในแบบฝึกหัด (มีค่าติดลบ 1 คน) | ต่อเนื่อง |
# | nhanes2 | `hgb` | ระดับ hemoglobin (g/dL) | ต่อเนื่อง |
# | nhanes2 | `age` | อายุ (ปี) | จำนวนนับ |
# | nhanes2 | `female` | เพศหญิง (1 คือหญิง) | ตัวแปรหุ่น |
# | nhanes2 | `finalwgt` | น้ำหนักการสุ่มตัวอย่าง (sampling weight) | จำนวนนับ |
# | nhanes2 | `strata` | รหัสชั้นภูมิ (stratum) | รหัส |
# | nhanes2 | `psu` | รหัสหน่วยสุ่มขั้นแรก (primary sampling unit: PSU) ภายในชั้นภูมิ | รหัส |
# | nhanes2 | `sampl` | รหัสประจำตัวของบุคคลในตัวอย่าง | รหัส |
# | nhanes2 | `bpsystol` | ความดันโลหิตขณะหัวใจบีบตัว ใช้ในแบบฝึกหัด | ต่อเนื่อง |
# | nhanes2 | `black`, `orace` | คนผิวดำ และเชื้อชาติอื่น (1 คือใช่) โดยมีคนผิวขาวเป็นกลุ่มอ้างอิง ใช้ในแบบฝึกหัด | ตัวแปรหุ่น |
#
# เนื้อหาของบทอ้างอิงบทที่ 5 ของ Cameron and Trivedi (2009) และสไลด์บรรยายบทที่ 3 ของวิชา

# %% [markdown]
# ## ขอบเขตของ notebook
#
# notebook ฉบับนี้ครอบคลุมการวิเคราะห์ในสไลด์บรรยายบทที่ 3 ทั้ง 3 ส่วน ส่วนที่ 1 (หัวข้อที่ 1 ถึง 5) คือความแปรปรวนไม่คงที่ FGLS และ WLS ส่วนที่ 2 (หัวข้อที่ 6 และ 7) คือระบบสมการ SUR พร้อม bootstrap การทดสอบข้ามสมการ และการประมาณค่าภายใต้ข้อจำกัด ส่วนที่ 3 (หัวข้อที่ 8) คือข้อมูลสำรวจที่มีน้ำหนัก การเกาะกลุ่ม และการแบ่งชั้นภูมิ ทั้งนี้ แพ็กเกจที่ใช้ในบทนี้ไม่มีคำสั่งเทียบเท่า `svy:` ของ Stata จึงคำนวณความแปรปรวนแบบ Taylor linearization จากสูตรโดยตรง
#
# ข้อมูลในส่วนที่ 1 สร้างจากตัวเลขสุ่ม ซึ่ง Stata และ numpy ใช้วิธีสร้างต่างกัน ผลในส่วนนี้จึงมาจากตัวอย่างสุ่มคนละชุดกับที่ใช้ในสไลด์ และต้องพิจารณาเทียบกับค่าพารามิเตอร์จริง ส่วน standard error จาก bootstrap ในส่วนที่ 2 ขึ้นกับตัวเลขสุ่มเช่นกัน และสไลด์บรรยาย (ไฟล์ PDF) หน้า 18 แสดงเฉพาะคำสั่ง จึงไม่มีตัวเลขของ Stata สำหรับเปรียบเทียบ การขยาย GLS ไปสู่ three-stage least squares ข้อมูล panel และระบบสมการไม่เชิงเส้น ซึ่งสไลด์กล่าวถึงโดยย่อ ไม่อยู่ในขอบเขตของ notebook

# %% [markdown]
# ## วิธีใช้งานบน Google Colab
#
# ให้รันเซลล์ตามลำดับจากบนลงล่าง หรือเลือกเมนู Runtime แล้วเลือก Run all เซลล์โค้ดแรกตรวจแพ็กเกจ `openpyxl` และ `linearmodels` แล้วติดตั้งเฉพาะแพ็กเกจที่ยังไม่มี ส่วนไฟล์ข้อมูลจะดาวน์โหลดจาก repository ของวิชาเมื่อเรียกใช้ครั้งแรก หากดาวน์โหลดไม่สำเร็จ ให้นำไฟล์ `Chap3_surdata.xlsx` หรือ `Chap3_nhanes2.xlsx` ขึ้นไว้ในแถบ Files ของ Colab แล้วรันเซลล์เดิมอีกครั้ง

# %%
import importlib.util
import subprocess
import sys

# ติดตั้งแพ็กเกจที่ Google Colab ยังไม่มีให้ หากมีอยู่แล้วจะข้ามขั้นตอนนี้
for _pkg in ["openpyxl", "linearmodels"]:
    if importlib.util.find_spec(_pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

# %%
import os
import urllib.parse
import urllib.request

DATA_URL = "https://raw.githubusercontent.com/tiraphap/EC627-Microeconometrics/master/data/"


def data_path(filename):
    """คืนที่อยู่ของไฟล์ข้อมูล: ใช้ไฟล์ในเครื่องก่อน หากไม่พบจึงดาวน์โหลดจาก repository ของวิชา"""
    for candidate in (filename, os.path.join("..", "data", filename), os.path.join("data", filename)):
        if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
            return candidate
    partial = filename + ".part"
    try:
        urllib.request.urlretrieve(DATA_URL + urllib.parse.quote(filename), partial)
        os.replace(partial, filename)
    except Exception as err:
        if os.path.exists(partial):
            os.remove(partial)
        raise FileNotFoundError(
            f"Cannot find or download {filename}. Upload the file with the Files panel of Colab, then run this cell again."
        ) from err
    return filename

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.system import SUR
from scipy import optimize, special, stats
from statsmodels.stats.diagnostic import het_breuschpagan

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def summarize(data):
    """สถิติพรรณนาในรูปแบบเดียวกับคำสั่ง summarize ของ Stata"""
    out = data.agg(["count", "mean", "std", "min", "max"]).T
    out["count"] = out["count"].astype(int)
    out.columns = ["Obs", "Mean", "Std. Dev.", "Min", "Max"]
    return out


def coef_table(params, se, df=None, names=None):
    """ตารางสัมประสิทธิ์: ใช้การแจกแจง t เมื่อระบุ df และใช้การแจกแจงปกติเมื่อไม่ระบุ"""
    params, se = np.asarray(params, dtype=float), np.asarray(se, dtype=float)
    dist = stats.norm if df is None else stats.t(df)
    stat = params / se
    crit = dist.ppf(0.975)
    label = "z" if df is None else "t"
    return pd.DataFrame(
        {
            "Coef.": [f"{v:.7g}" for v in params],
            "Std. Err.": [f"{v:.7g}" for v in se],
            label: [f"{v:.2f}" for v in stat],
            f"P>|{label}|": [f"{v:.4f}" for v in 2 * dist.sf(np.abs(stat))],
            "95% CI low": [f"{v:.7g}" for v in params - crit * se],
            "95% CI high": [f"{v:.7g}" for v in params + crit * se],
        },
        index=names,
    )

# %% [markdown]
# ## 1. แนวคิดของ GLS และ FGLS
#
# วิธี generalized least squares (GLS) เป็นการขยาย OLS ให้ใช้กับกรณีที่ค่าคลาดเคลื่อนมีความแปรปรวนไม่คงที่หรือมีสหสัมพันธ์กัน แบบจำลองคือ
#
# $$ y = X\beta + u, \qquad E[u \mid X] = 0, \qquad \mathrm{Var}(u \mid X) = \Omega $$
#
# เมื่อ $\Omega$ ไม่ได้อยู่ในรูป $\sigma^2 I$ ตัวประมาณค่า OLS ยังคงไม่เอนเอียง (unbiased) และมีความคงเส้นคงวา (consistent) ภายใต้เงื่อนไขทั่วไป เช่น กรณีที่หน่วยสังเกตหรือกลุ่มของหน่วยสังเกตเป็นอิสระต่อกัน อย่างไรก็ตาม OLS โดยทั่วไปไม่ใช่ตัวประมาณค่าเชิงเส้นไม่เอนเอียงที่มีความแปรปรวนต่ำที่สุดอีกต่อไป และสูตรความแปรปรวนที่โปรแกรมใช้เป็นค่าเริ่มต้น (default) โดยทั่วไปใช้ไม่ได้ หากทราบ $\Omega$ การแปลงข้อมูลด้วย $\Omega^{-1/2}$ จะทำให้ค่าคลาดเคลื่อนมีความแปรปรวนคงที่และไม่มีสหสัมพันธ์กัน การใช้ OLS กับข้อมูลที่แปลงแล้วจึงให้ตัวประมาณค่า GLS
#
# $$ \hat\beta_{GLS} = (X'\Omega^{-1}X)^{-1}X'\Omega^{-1}y, \qquad \mathrm{Var}(\hat\beta_{GLS} \mid X) = (X'\Omega^{-1}X)^{-1} $$
#
# เหตุผลของการแปลงข้อมูลคือ $\mathrm{Var}(\Omega^{-1/2}u \mid X) = \Omega^{-1/2}\,\Omega\,\Omega^{-1/2} = I$ ค่าคลาดเคลื่อนหลังการแปลงจึงเป็นไปตามข้อสมมติของทฤษฎีบท Gauss-Markov ดังนั้น เมื่อทราบ $\Omega$ ตัวประมาณค่า GLS จึงมีความแปรปรวนต่ำที่สุดในกลุ่มตัวประมาณค่าเชิงเส้นไม่เอนเอียง กล่าวคือ มีประสิทธิภาพ (efficiency) ไม่ต่ำกว่า OLS ผลที่ตามมาโดยทั่วไปคือ standard error ที่ต่ำกว่า และช่วงความเชื่อมั่นที่แคบกว่า
#
# ในทางปฏิบัติไม่ทราบ $\Omega$ ผู้วิจัยจึงกำหนดแบบจำลอง $\Omega(\gamma)$ ที่ขึ้นกับพารามิเตอร์จำนวนจำกัด แล้วแทนค่าด้วยค่าประมาณ $\hat\Omega = \Omega(\hat\gamma)$ วิธีนี้เรียกว่า feasible GLS (FGLS) หากแบบจำลองของความแปรปรวนถูกต้อง และ $\hat\gamma$ เป็นตัวประมาณค่าที่คงเส้นคงวาของ $\gamma$ โดยทั่วไป FGLS จะมีประสิทธิภาพเท่ากับ GLS เมื่อขนาดตัวอย่างใหญ่ หากแบบจำลองของความแปรปรวนไม่ถูกต้อง FGLS ยังคงมีความคงเส้นคงวาภายใต้ $E[u \mid X] = 0$ แต่ต้องใช้ความแปรปรวนแบบ robust แทนสูตรแบบ default
#
# ตัวประมาณค่า 3 แบบที่ใช้ในบทนี้มีสูตรความแปรปรวนเมื่อกำหนด $X$ ดังนี้ โดย $\Sigma$ คือเมทริกซ์ความแปรปรวนที่ผู้วิจัยกำหนดเพื่อใช้ถ่วงน้ำหนัก (working variance matrix) ซึ่งไม่จำเป็นต้องเท่ากับ $\Omega$
#
# $$ \mathrm{Var}(\hat\beta_{OLS}) = (X'X)^{-1}X'\Omega X(X'X)^{-1} $$
#
# $$ \mathrm{Var}(\hat\beta_{FGLS}) \approx (X'\Omega^{-1}X)^{-1} $$
#
# $$ \mathrm{Var}(\hat\beta_{WLS}) \approx (X'\Sigma^{-1}X)^{-1}X'\Sigma^{-1}\Omega\Sigma^{-1}X(X'\Sigma^{-1}X)^{-1} $$
#
# สูตรของ OLS เป็นผลที่แน่นอนเมื่อกำหนด $X$ ส่วนสูตรของ FGLS และ WLS ที่ใช้น้ำหนักจากการประมาณค่า เป็นผลโดยประมาณเมื่อขนาดตัวอย่างใหญ่ สำหรับการคำนวณ robust standard error ในกรณีที่หน่วยสังเกตเป็นอิสระต่อกัน พจน์ $\Omega$ ที่อยู่ตรงกลางของสูตรแทนด้วยเมทริกซ์ทแยงมุมของส่วนตกค้างยกกำลังสอง $\hat u_i^2$

# %% [markdown]
# ## 2. ความแปรปรวนไม่คงที่ และ robust standard error
#
# ความแปรปรวนไม่คงที่เกิดขึ้นได้จากหลายสาเหตุ สไลด์บรรยาย (ไฟล์ PDF) หน้า 6 กล่าวถึงสาเหตุ 3 ประการ ประการที่หนึ่งคือการกำหนดรูปฟังก์ชันของค่าเฉลี่ยแบบมีเงื่อนไขไม่เหมาะสม ประการที่สองคือการกำหนดมาตรา (scale) ของตัวแปรในสมการไม่เหมาะสม และประการที่สามคือการกำหนดการแจกแจงของตัวแปรตามไม่ตรงกับข้อมูล ส่วนสหสัมพันธ์ระหว่างค่าคลาดเคลื่อนพบได้ในระบบสมการของบุคคลเดียวกัน ซึ่งอธิบายในหัวข้อที่ 6 และในข้อมูลที่มีการเกาะกลุ่ม ซึ่งอธิบายในหัวข้อที่ 8
#
# ### 2.1 ข้อมูลที่สร้างขึ้น
#
# การใช้ข้อมูลที่สร้างขึ้นมีข้อดีคือ ทราบค่าพารามิเตอร์จริงและทราบรูปแบบของความแปรปรวน จึงประเมินได้ว่าวิธีใดให้ผลใกล้ค่าจริงเพียงใด กระบวนการสร้างข้อมูลเป็นไปตามสไลด์บรรยาย ดังนี้
#
# $$ y_i = 1 + 1 \cdot x_{2i} + 1 \cdot x_{3i} + u_i, \qquad u_i = \sqrt{\exp(-1 + 0.2x_{2i})}\,\varepsilon_i $$
#
# โดย $x_2$, $x_3$ และ $\varepsilon$ เป็นอิสระต่อกันและมีการแจกแจง $N(0, 25)$ เนื่องจาก $\mathrm{Var}(\varepsilon_i) = 25$ ความแปรปรวนแบบมีเงื่อนไขของ $u$ จึงเท่ากับ
#
# $$ \mathrm{Var}(u_i \mid x_i) = 25\exp(-1 + 0.2x_{2i}) = \exp(-1 + \ln 25 + 0.2x_{2i}) = \exp(2.219 + 0.2x_{2i}) $$
#
# จุดตัดแกนของ log ความแปรปรวนจึงเท่ากับ 2.219 ไม่ใช่ $-1$ ความแปรปรวนเพิ่มขึ้นตาม $x_2$ แต่ไม่ขึ้นกับ $x_3$

# %%
SEED = 2027
N_OBS = 500

rng = np.random.default_rng(SEED)
x2 = 5 * rng.standard_normal(N_OBS)
x3 = 5 * rng.standard_normal(N_OBS)
e = 5 * rng.standard_normal(N_OBS)
u = np.sqrt(np.exp(-1 + 0.2 * x2)) * e
y = 1 + 1 * x2 + 1 * x3 + u

gen = pd.DataFrame({"x2": x2, "x3": x3, "e": e, "u": u, "y": y})
print("Generated data")
print(summarize(gen).round(4).to_string())
print(f"\nTrue skedasticity function: Var(u|x) = exp({-1 + np.log(25):.4f} + 0.2*x2)")
for q in (-5, 0, 5):
    print(f"  x2 = {q:>2}: Var(u|x) = {25 * np.exp(-1 + 0.2 * q):6.2f}, sd = {5 * np.exp((-1 + 0.2 * q) / 2):5.2f}")

# %% [markdown]
# ตารางข้างต้นแสดงว่า $x_2$, $x_3$, $\varepsilon$ และ $u$ มีค่าเฉลี่ยใกล้ 0 ส่วน $y$ มีค่าเฉลี่ย 0.95 ซึ่งใกล้ค่าคาดหมายที่เท่ากับ 1 ส่วนเบี่ยงเบนมาตรฐานของ $x_2$, $x_3$ และ $\varepsilon$ ใกล้ 5 ตามที่กำหนด ขณะที่ส่วนเบี่ยงเบนมาตรฐานของ $u$ เท่ากับ 3.85 ซึ่งใกล้ค่าตามทฤษฎีที่ 3.89 เมื่อ $x_2$ เพิ่มจาก $-5$ เป็น 5 ส่วนเบี่ยงเบนมาตรฐานของ $u$ เพิ่มจาก 1.84 เป็น 5.00 หน่วยสังเกตที่มี $x_2$ สูงจึงให้ข้อมูลเกี่ยวกับ $\beta$ ที่แม่นยำน้อยกว่า
#
# ตัวเลขในหัวข้อที่ 2 ถึง 4 ขึ้นกับค่า `SEED` หากเปลี่ยนค่านี้ ค่าประมาณจะเปลี่ยนไปตามความคลาดเคลื่อนจากการสุ่ม ส่วนหัวข้อที่ 5 ใช้ตัวเลขสุ่มอีกชุดหนึ่ง เพื่อแสดงขนาดของความคลาดเคลื่อนดังกล่าว ทั้งนี้ สไลด์ใช้คำสั่ง `set seed 10101` ของ Stata ส่วน notebook นี้กำหนด `SEED = 2027` สำหรับ numpy เนื่องจากโปรแกรมทั้ง 2 ใช้วิธีสร้างตัวเลขสุ่มต่างกัน การกำหนดค่า seed เป็นตัวเลขเดียวกันจึงไม่ทำให้ได้ตัวอย่างสุ่มชุดเดียวกับสไลด์

# %% [markdown]
# ### 2.2 OLS กับ standard error 2 แบบ
#
# **แนวคิดและแบบจำลอง** OLS ให้ค่าประมาณสัมประสิทธิ์ชุดเดียวกันไม่ว่าจะใช้ standard error แบบใด ส่วนที่ต่างกันคือค่าประมาณของความแปรปรวน แบบที่โปรแกรมใช้เป็นค่าเริ่มต้น (default) กำหนดให้ความแปรปรวนของ $u$ คงที่ ส่วนแบบ heteroskedasticity-robust ใช้ส่วนตกค้าง (residual) ยกกำลังสองของแต่ละหน่วยสังเกตแทนความแปรปรวนที่ไม่ทราบค่า
#
# $$ \widehat{\mathrm{Var}}_{default} = s^2(X'X)^{-1}, \qquad \widehat{\mathrm{Var}}_{robust} = \frac{N}{N-K}(X'X)^{-1}\left(\sum_{i=1}^{N}\hat u_i^2 x_i x_i'\right)(X'X)^{-1} $$
#
# โดย $N$ คือจำนวนหน่วยสังเกต $K$ คือจำนวนสัมประสิทธิ์รวมทั้งค่าคงที่ และ $s^2$ คือผลบวกของส่วนตกค้างยกกำลังสองหารด้วย $N-K$ ตัวคูณ $N/(N-K)$ เป็นการปรับสำหรับตัวอย่างขนาดจำกัดที่ Stata ใช้ ซึ่ง statsmodels เรียกว่า HC1
#
# **ข้อสมมติ** ความคงเส้นคงวาของสัมประสิทธิ์ต้องอาศัย $E[u_i \mid x_i] = 0$ ทั้ง 2 แบบ ส่วนการอนุมานด้วย standard error แบบ default ต้องอาศัยความแปรปรวนคงที่เพิ่มเติม สำหรับ robust standard error นั้น ความแปรปรวนไม่จำเป็นต้องคงที่ แต่หน่วยสังเกตต้องเป็นอิสระต่อกัน และผลใช้ได้โดยประมาณเมื่อขนาดตัวอย่างใหญ่
#
# | Stata | Python |
# |---|---|
# | `regress y x2 x3` | `sm.OLS(y, X).fit()` |
# | `regress y x2 x3, vce(robust)` | `sm.OLS(y, X).fit(cov_type="HC1", use_t=True)` |
#
# **วิธีอ่านผล** คอลัมน์ Coef. คือค่าประมาณสัมประสิทธิ์ Std. Err. คือค่าประมาณของส่วนเบี่ยงเบนมาตรฐานของตัวประมาณค่า คอลัมน์ t คืออัตราส่วนของ 2 ค่าดังกล่าว ซึ่งใช้ทดสอบสมมติฐานว่าสัมประสิทธิ์เท่ากับ 0 โดยเทียบกับการแจกแจง t ที่มีองศาอิสระ $N-K$ ตามแบบแผนของ Stata คอลัมน์ P>|t| คือ p-value หรือความน่าจะเป็นที่จะได้ค่าสถิติห่างจาก 0 อย่างน้อยเท่ากับค่าที่คำนวณได้ เมื่อสมมติฐานหลักเป็นจริง คอลัมน์ 95% CI คือขอบล่างและขอบบนของช่วงความเชื่อมั่นร้อยละ 95 ส่วน R-squared คือสัดส่วนความผันแปรของตัวแปรตามที่แบบจำลองอธิบายได้ และ Root MSE คือค่าประมาณของส่วนเบี่ยงเบนมาตรฐานของค่าคลาดเคลื่อน ภายใต้ข้อสมมติว่าความแปรปรวนคงที่

# %%
X = sm.add_constant(gen[["x2", "x3"]])
names = list(X.columns)

ols_default = sm.OLS(gen["y"], X).fit()
ols_robust = sm.OLS(gen["y"], X).fit(cov_type="HC1", use_t=True)
df_resid = int(ols_default.df_resid)

print("OLS with default standard errors (regress y x2 x3)")
print(coef_table(ols_default.params, ols_default.bse, df_resid, names).to_string())
print(f"N = {int(ols_default.nobs)}, R-squared = {ols_default.rsquared:.4f}, Root MSE = {np.sqrt(ols_default.mse_resid):.4f}")

print("\nOLS with heteroskedasticity-robust standard errors (regress y x2 x3, vce(robust))")
print(coef_table(ols_robust.params, ols_robust.bse, df_resid, names).to_string())

# %% [markdown]
# เนื่องจากทราบฟังก์ชันความแปรปรวนจริง จึงคำนวณส่วนเบี่ยงเบนมาตรฐานจริงของตัวประมาณค่า OLS และ GLS จากสูตรในหัวข้อที่ 1 ได้ ค่าดังกล่าวใช้เป็นเกณฑ์เปรียบเทียบสำหรับ standard error ทั้ง 2 แบบ

# %%
Xm = X.to_numpy()
true_var = 25 * np.exp(-1 + 0.2 * x2)

# ส่วนเบี่ยงเบนมาตรฐานจริงของ OLS และ GLS ภายใต้ X ชุดนี้ คำนวณได้เพราะทราบฟังก์ชันความแปรปรวน
bread = np.linalg.inv(Xm.T @ Xm)
sd_ols_true = np.sqrt(np.diag(bread @ (Xm.T * true_var) @ Xm @ bread))
sd_gls_true = np.sqrt(np.diag(np.linalg.inv((Xm.T / true_var) @ Xm)))

compare_se = pd.DataFrame(
    {
        "Default SE": np.asarray(ols_default.bse),
        "Robust SE": np.asarray(ols_robust.bse),
        "True SD of OLS": sd_ols_true,
        "True SD of GLS": sd_gls_true,
    },
    index=names,
)
print("Standard errors of OLS against the true sampling standard deviation (given X)")
print(compare_se.round(4).to_string())

# %% [markdown]
# **การตีความผล** ค่าประมาณ OLS ของสัมประสิทธิ์ $x_2$ และ $x_3$ เท่ากับ 0.953 และ 0.966 ซึ่งห่างจากค่าจริง 1 ไม่เกิน 1.2 เท่าของส่วนเบี่ยงเบนมาตรฐานจริง ความต่างนี้จึงอยู่ในระดับที่เกิดจากการสุ่มตัวอย่างได้ สำหรับ $x_2$ standard error แบบ default เท่ากับ 0.0322 ขณะที่ส่วนเบี่ยงเบนมาตรฐานจริงเท่ากับ 0.0432 แบบ default จึงประเมินความไม่แน่นอนต่ำเกินไปราวร้อยละ 25 ส่วนแบบ robust เท่ากับ 0.0410 ซึ่งใกล้ค่าจริงมากกว่า
#
# ความแตกต่างเกิดขึ้นกับ $x_2$ เป็นหลัก เนื่องจากหน่วยสังเกตที่มี $x_2$ ห่างจากค่าเฉลี่ยมากทางด้านบวกมีความแปรปรวนสูง และหน่วยสังเกตกลุ่มนี้มีอิทธิพลต่อความชันของ $x_2$ มาก ส่วนกรณีของ $x_3$ standard error ทั้ง 2 แบบใกล้เคียงกัน เพราะความแปรปรวนไม่ขึ้นกับ $x_3$ ในทำนองเดียวกัน standard error ของค่าคงที่ก็ใกล้เคียงกัน เนื่องจากความแม่นยำของค่าคงที่ขึ้นกับความแปรปรวนเฉลี่ยของทั้งตัวอย่างเป็นหลัก
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ประการที่หนึ่งคือความเข้าใจว่า robust standard error ต้องสูงกว่าแบบ default เสมอ ในความเป็นจริง ทิศทางขึ้นกับความสัมพันธ์ระหว่างความแปรปรวนกับตัวแปรอธิบาย ในตัวอย่างนี้ค่าแบบ robust ของค่าคงที่ต่ำกว่าแบบ default เล็กน้อย ประการที่สองคือความเข้าใจว่าแบบ robust แก้ปัญหาความเอนเอียงของสัมประสิทธิ์ได้ ทั้งที่วิธีนี้ปรับเฉพาะการอนุมาน หาก $E[u \mid x] \neq 0$ เช่น กรณีตัวแปรอธิบายมีความสัมพันธ์กับปัจจัยที่สังเกตไม่ได้ ค่าประมาณยังคงเอนเอียงเช่นเดิม

# %% [markdown]
# ## 3. การตรวจสอบความแปรปรวนไม่คงที่
#
# ### 3.1 กราฟส่วนตกค้าง
#
# การตรวจสอบขั้นแรกคือการพิจารณากราฟของค่าสัมบูรณ์ของส่วนตกค้าง OLS เทียบกับตัวแปรอธิบายแต่ละตัว หากความแปรปรวนคงที่ เส้นปรับเรียบควรอยู่ในแนวราบ หากความแปรปรวนขึ้นกับตัวแปรใด ระดับของเส้นปรับเรียบมักเปลี่ยนไปตามค่าของตัวแปรนั้น เส้นปรับเรียบจึงช่วยบ่งชี้การเปลี่ยนแปลงของความแปรปรวน เส้นในกราฟคำนวณด้วยวิธี lowess (locally weighted scatterplot smoothing) ซึ่งประมาณค่าการถดถอยเฉพาะบริเวณใกล้แต่ละจุด ค่า bandwidth 0.4 หมายถึงการใช้หน่วยสังเกตที่ใกล้ที่สุดร้อยละ 40 ของตัวอย่างในแต่ละจุด ซึ่งเป็นค่าที่ใช้ใน do-file

# %%
resid = ols_default.resid.to_numpy()
abs_resid = np.abs(resid)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, var in zip(axes, ["x2", "x3"]):
    smooth = sm.nonparametric.lowess(abs_resid, gen[var].to_numpy(), frac=0.4, it=0)
    ax.scatter(gen[var], abs_resid, s=12, alpha=0.4, color="steelblue", label="Absolute OLS residual")
    ax.plot(smooth[:, 0], smooth[:, 1], color="darkred", linewidth=2.5, label="Lowess (bandwidth 0.4)")
    ax.set_xlabel(var)
    ax.set_title(f"Absolute residual against {var}")
axes[0].set_ylabel("Absolute OLS residual")
axes[0].legend(loc="upper left")
plt.tight_layout()
plt.show()

# %% [markdown]
# กราฟด้านซ้ายแสดงว่า ค่าสัมบูรณ์ของส่วนตกค้างมีแนวโน้มเพิ่มขึ้นตาม $x_2$ โดยเส้น lowess อยู่ที่ราว 1 เมื่อ $x_2$ ใกล้ $-10$ และสูงขึ้นเป็นราว 7 เมื่อ $x_2$ ใกล้ 10 ส่วนกราฟด้านขวาไม่แสดงแนวโน้มที่ชัดเจนตาม $x_3$ โดยเส้น lowess อยู่ในช่วงราว 2.6 ถึง 3.4 ทั้งนี้ บริเวณปลายทั้ง 2 ด้านมีหน่วยสังเกตน้อย และเส้น lowess ใช้ข้อมูลจากด้านเดียวเป็นหลัก ความโค้งในบริเวณดังกล่าวจึงมีความไม่แน่นอนสูง

# %% [markdown]
# ### 3.2 การทดสอบ Breusch-Pagan
#
# **แนวคิดและแบบจำลอง** การทดสอบนี้พิจารณาว่าส่วนตกค้างยกกำลังสองอธิบายได้ด้วยตัวแปร $z$ หรือไม่ แบบจำลองของความแปรปรวนและสมมติฐานหลักคือ
#
# $$ \mathrm{Var}(u_i \mid x_i) = h(\alpha_0 + z_i'\alpha), \qquad H_0: \alpha = 0 $$
#
# ค่าสถิติคำนวณจากการถดถอยของ $\hat u_i^2$ กับ $z_i$ โดยมี 2 รูปแบบ
#
# $$ LM_{normal} = \frac{ESS}{2\hat\sigma^4}, \qquad LM_{iid} = N R^2 $$
#
# เมื่อ $ESS$ คือผลบวกกำลังสองที่อธิบายได้ และ $\hat\sigma^2 = \sum\hat u_i^2/N$ ทั้ง 2 รูปแบบมีการแจกแจง $\chi^2$ โดยประมาณภายใต้ $H_0$ โดยมีองศาอิสระเท่ากับจำนวนตัวแปรใน $z$
#
# **ข้อสมมติ** รูปแบบแรกอาศัยข้อสมมติว่าค่าคลาดเคลื่อนมีการแจกแจงปกติ ซึ่งเป็นค่าเริ่มต้นของ `estat hettest` รูปแบบที่ 2 คือตัวเลือก `iid` ซึ่งต้องการเพียงให้ค่าคลาดเคลื่อนเป็นอิสระและมีการแจกแจงเดียวกันภายใต้ $H_0$ จึงเหมาะกับข้อมูลจริงมากกว่า ทั้ง 2 รูปแบบต้องอาศัยสมการค่าเฉลี่ยที่กำหนดไว้ถูกต้อง
#
# | Stata | Python |
# |---|---|
# | `estat hettest x2 x3, mtest` | `het_breuschpagan(resid, Z, robust=False)` แยกตามตัวแปรและรวมทุกตัวแปร |
# | `estat hettest x2, iid` | `het_breuschpagan(resid, Z, robust=True)` |
#
# **วิธีอ่านผล** ค่าสถิติที่สูงและ p-value ที่ต่ำหมายถึงข้อมูลขัดแย้งกับสมมติฐานความแปรปรวนคงที่ แถวที่มีตัวแปร 1 ตัวเป็นการทดสอบแยก ส่วนแถว `x2 x3` เป็นการทดสอบร่วม

# %%
rows = []
for varlist in (["x2"], ["x3"], ["x2", "x3"]):
    exog_het = sm.add_constant(gen[varlist])
    # robust=False คือรูปแบบเดิมที่อาศัยการแจกแจงปกติ ส่วน robust=True คือรูปแบบ iid
    chi_n, p_n, _, _ = het_breuschpagan(resid, exog_het, robust=False)
    chi_i, p_i, _, _ = het_breuschpagan(resid, exog_het, robust=True)
    rows.append([" ".join(varlist), len(varlist), chi_n, p_n, chi_i, p_i])

bp_table = pd.DataFrame(rows, columns=["Variables", "df", "chi2 (normal)", "p (normal)", "chi2 (iid)", "p (iid)"])
print("Breusch-Pagan / Cook-Weisberg tests, H0: constant variance")
print(bp_table.round(4).to_string(index=False))

# %% [markdown]
# **การตีความผล** การทดสอบกับ $x_2$ ปฏิเสธสมมติฐานหลักอย่างมีนัยสำคัญทางสถิติที่ระดับร้อยละ 1 ในทั้ง 2 รูปแบบ โดยรูปแบบ iid ให้ค่า $\chi^2(1)$ เท่ากับ 107.01 ส่วนการทดสอบกับ $x_3$ มี p-value เท่ากับ 0.58 ในรูปแบบ iid จึงไม่ปฏิเสธสมมติฐานหลัก การทดสอบร่วมของ $x_2$ และ $x_3$ ให้ค่า $\chi^2(2)$ เท่ากับ 107.31 ในรูปแบบ iid จึงปฏิเสธสมมติฐานหลักที่ระดับนัยสำคัญร้อยละ 1 เช่นกัน ค่านี้สูงกว่าการทดสอบกับ $x_2$ เพียงเล็กน้อย ผลดังกล่าวสอดคล้องกับกระบวนการสร้างข้อมูล และสนับสนุนการใช้ $x_2$ ในฟังก์ชันความแปรปรวน ขณะที่ยังไม่มีหลักฐานเพียงพอว่าความแปรปรวนขึ้นกับ $x_3$ ผล Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 10 ซึ่งมาจากตัวอย่างสุ่มอีกชุดหนึ่ง ให้ข้อสรุปเดียวกัน โดยรูปแบบที่อาศัยการแจกแจงปกติให้ค่าของ $x_2$ และ $x_3$ เท่ากับ 180.80 และ 2.16 ส่วนรูปแบบ iid ให้ค่าเท่ากับ 77.06 และ 0.92 ตามลำดับ
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** การไม่ปฏิเสธ $H_0$ มิได้พิสูจน์ว่าความแปรปรวนคงที่ เนื่องจากการทดสอบอาจมีกำลังการทดสอบ (power) ต่ำ หรือความแปรปรวนอาจขึ้นกับตัวแปรอื่นที่ไม่ได้อยู่ใน $z$ ในทางกลับกัน การปฏิเสธ $H_0$ อาจเกิดจากการกำหนดรูปฟังก์ชันของค่าเฉลี่ยผิด งานประยุกต์จึงมักรายงาน robust standard error โดยไม่ขึ้นกับผลการทดสอบ และใช้การทดสอบเพื่อช่วยเลือกแบบจำลองของความแปรปรวนสำหรับ FGLS

# %% [markdown]
# ## 4. FGLS และ WLS
#
# ### 4.1 ขั้นที่ 1 การประมาณค่าฟังก์ชันความแปรปรวน
#
# **แนวคิดและแบบจำลอง** จากผลการทดสอบในหัวข้อที่ 3 กำหนดให้ความแปรปรวนเป็นฟังก์ชันเลขชี้กำลังของ $x_2$ ซึ่งให้ค่าเป็นบวกเสมอ
#
# $$ E[u_i^2 \mid x_i] = \exp(\alpha_0 + \alpha_1 x_{2i}) $$
#
# เมื่อแทน $u_i^2$ ด้วย $\hat u_i^2$ จาก OLS สามารถประมาณค่า $\alpha_0$ และ $\alpha_1$ ด้วย nonlinear least squares (NLS) ซึ่งเป็นวิธีที่ do-file ใช้
#
# $$ (\hat\alpha_0, \hat\alpha_1) = \arg\min_{a_0, a_1}\sum_{i=1}^{N}\left[\hat u_i^2 - \exp(a_0 + a_1x_{2i})\right]^2 $$
#
# อีกทางเลือกหนึ่งที่พบในตำราคือการถดถอยของ $\ln\hat u_i^2$ กับ $x_2$ วิธีนี้ให้จุดตัดแกนคนละค่ากับ NLS เนื่องจากเมื่อ $u_i$ มีการแจกแจงปกติ จะได้ $u_i^2 = \sigma_i^2\eta_i$ โดย $\eta_i \sim \chi^2(1)$ และ
#
# $$ E[\ln u_i^2 \mid x_i] = \alpha_0 + \alpha_1x_{2i} + E[\ln\eta_i], \qquad E[\ln\eta_i] = -1.270 $$
#
# เมื่อขนาดตัวอย่างใหญ่ จุดตัดแกนที่ประมาณได้จึงเข้าใกล้ $2.219 - 1.270 = 0.949$ ขณะที่ความชันเข้าใกล้ 0.2 ทั้งนี้ จุดตัดแกนที่เลื่อนไปคูณความแปรปรวนทุกหน่วยด้วยค่าคงที่เดียวกัน จึงไม่กระทบค่าประมาณและ standard error ของ WLS ซึ่งขึ้นกับน้ำหนักสัมพัทธ์เท่านั้น แต่มีผลเมื่อต้องการระดับของความแปรปรวนเอง
#
# **ข้อสมมติ** วิธีนี้อาศัยรูปฟังก์ชันของความแปรปรวนที่กำหนดถูกต้อง และ $\hat u_i$ ที่ใกล้เคียงกับ $u_i$ ซึ่งเป็นจริงโดยประมาณเมื่อ OLS มีความคงเส้นคงวา
#
# | Stata | Python |
# |---|---|
# | `nl (uhatsq = exp({xb: x2 one}))` | `optimize.curve_fit(skedastic, x2, resid_sq)` |
# | `predict double varu, yhat` | `varu = skedastic(x2, *alpha_nls)` |
#
# **วิธีอ่านผล** ตารางแสดงค่าจริง ค่าประมาณ NLS และ standard error 2 แบบ โดยแบบ default เป็นค่าที่ `nl` รายงาน ส่วนแบบ robust ยอมให้ความแปรปรวนของ $\hat u_i^2$ ไม่คงที่

# %%
def skedastic(x, a0, a1):
    return np.exp(a0 + a1 * x)


def skedastic_jac(x, a0, a1):
    fitted = np.exp(a0 + a1 * x)
    return np.column_stack([fitted, fitted * x])


resid_sq = resid**2

# ขั้นที่ 1: nonlinear least squares ของส่วนตกค้างยกกำลังสอง
start = [np.log(resid_sq.mean()), 0.0]
alpha_nls, cov_nls = optimize.curve_fit(skedastic, x2, resid_sq, p0=start, jac=skedastic_jac)
varu = skedastic(x2, *alpha_nls)

J = skedastic_jac(x2, *alpha_nls)
JJ_inv = np.linalg.inv(J.T @ J)
nls_resid = resid_sq - varu
cov_nls_rob = JJ_inv @ ((J.T * nls_resid**2) @ J) @ JJ_inv * N_OBS / (N_OBS - 2)

alpha_true = np.array([-1 + np.log(25), 0.2])
nls_table = pd.DataFrame(
    {
        "True value": alpha_true,
        "NLS": alpha_nls,
        "Default SE": np.sqrt(np.diag(cov_nls)),
        "Robust SE": np.sqrt(np.diag(cov_nls_rob)),
    },
    index=["intercept (a0)", "x2 (a1)"],
)
print("Skedasticity function by nonlinear least squares: E[uhat^2 | x] is approximately exp(a0 + a1*x2)")
print(nls_table.round(4).to_string())

# เปรียบเทียบกับการถดถอยเชิงเส้นของ log ส่วนตกค้างยกกำลังสอง
log_reg = sm.OLS(np.log(resid_sq), sm.add_constant(x2)).fit()
alpha_log = np.asarray(log_reg.params)
shift = special.digamma(0.5) + np.log(2)
print("\nRegression of log(uhat^2) on x2")
print(f"  intercept = {alpha_log[0]:.4f}, slope = {alpha_log[1]:.4f}")
print(f"  E[log(chi2(1))] = {shift:.4f}, so the large-sample intercept is {alpha_true[0]:.4f} + ({shift:.4f}) = {alpha_true[0] + shift:.4f}")

# %%
grid = np.linspace(x2.min(), x2.max(), 200)
plt.figure(figsize=(7, 4))
plt.plot(grid, np.sqrt(skedastic(grid, *alpha_true)), color="black", linewidth=2, label="True")
plt.plot(grid, np.sqrt(skedastic(grid, *alpha_nls)), color="darkred", linestyle="--", linewidth=2, label="NLS estimate")
plt.scatter(x2, abs_resid, s=10, alpha=0.25, color="steelblue", label="Absolute OLS residual")
plt.xlabel("x2")
plt.ylabel("Standard deviation of u")
plt.title("True and estimated standard deviation of u")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# **การตีความผล** ค่าประมาณ NLS ของจุดตัดแกนและความชันเท่ากับ 2.1486 และ 0.1945 ซึ่งใกล้ค่าจริง 2.2189 และ 0.2 ความชัน 0.1945 หมายความว่า เมื่อ $x_2$ เพิ่มขึ้น 1 หน่วย ความแปรปรวนของค่าคลาดเคลื่อนเพิ่มขึ้นราวร้อยละ 21 ส่วนการถดถอยของ log ให้จุดตัดแกน 1.058 ซึ่งใกล้ค่าตามทฤษฎี 0.949 มิใช่ 2.219 และให้ความชัน 0.197 กราฟข้างต้นแสดงว่า ส่วนเบี่ยงเบนมาตรฐานที่ประมาณได้ใกล้เคียงกับค่าจริงตลอดช่วงของ $x_2$ และต่างกันมากขึ้นเล็กน้อยเมื่อ $x_2$ มีค่าสูง
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ความแปรปรวนของ $\hat u_i^2$ เพิ่มขึ้นตามกำลังสองของ $\sigma_i^2$ ดังนั้น standard error แบบ default ของ NLS จึงมักต่ำเกินไป ในตัวอย่างนี้ standard error แบบ robust ของความชันเท่ากับ 0.0163 เทียบกับแบบ default 0.0117 นอกจากนี้ ค่าประมาณ NLS อ่อนไหวต่อหน่วยสังเกตที่มีส่วนตกค้างขนาดใหญ่เพียงไม่กี่หน่วย ผล Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 12 ให้ความชัน 0.143 และ standard error 0.0128 ซึ่งห่างจากค่าจริงมากกว่า 4 เท่าของ standard error แบบ default กรณีดังกล่าวอาจสะท้อนข้อจำกัดทั้ง 2 ประการนี้

# %% [markdown]
# ### 4.2 ขั้นที่ 2 การประมาณค่าแบบถ่วงน้ำหนัก
#
# **แนวคิดและแบบจำลอง** ขั้นที่ 2 ถ่วงน้ำหนักแต่ละหน่วยสังเกตด้วยส่วนกลับของความแปรปรวนที่ประมาณได้
#
# $$ \hat\beta_{FGLS} = \arg\min_b\sum_{i=1}^{N}\frac{(y_i - x_i'b)^2}{\hat\sigma_i^2}, \qquad \hat\sigma_i^2 = \exp(\hat\alpha_0 + \hat\alpha_1x_{2i}) $$
#
# หน่วยสังเกตที่มีความแปรปรวนต่ำได้รับน้ำหนักมาก เพราะให้ข้อมูลที่แม่นยำกว่า ตัวประมาณค่านี้เท่ากับ OLS ของตัวแปรที่หารด้วย $\hat\sigma_i$ ทุกตัวรวมทั้งค่าคงที่ ในบทนี้ คำว่า FGLS หมายถึงกรณีที่ใช้ standard error จากแบบจำลองความแปรปรวน ส่วน WLS หมายถึงตัวประมาณค่าเดียวกันที่ใช้ robust standard error
#
# **ข้อสมมติ** ทั้ง 2 กรณีต้องอาศัย $E[u \mid x] = 0$ การอนุมานแบบ FGLS และข้อสรุปเรื่องประสิทธิภาพ ต้องอาศัยแบบจำลองความแปรปรวนที่ถูกต้องเพิ่มเติม ส่วนการอนุมานแบบ WLS ไม่ต้องอาศัยเงื่อนไขนี้
#
# | Stata | Python |
# |---|---|
# | `regress y x2 x3 [aweight=1/varu]` | `sm.WLS(y, X, weights=1/varu).fit()` |
# | `regress y x2 x3 [aweight=1/varu], vce(robust)` | `sm.WLS(y, X, weights=1/varu).fit(cov_type="HC1", use_t=True)` |
#
# **วิธีอ่านผล** สัมประสิทธิ์ของ FGLS และ WLS เท่ากันทุกตัว ความแตกต่างอยู่ที่ standard error เท่านั้น ทั้งนี้ ค่า standard error ที่ใกล้เคียงกันไม่ได้ยืนยันว่าแบบจำลองความแปรปรวนถูกต้อง

# %%
# ขั้นที่ 2: ถ่วงน้ำหนักด้วยส่วนกลับของความแปรปรวนที่ประมาณได้
weights = 1 / varu
fgls = sm.WLS(gen["y"], X, weights=weights).fit()
wls_robust = sm.WLS(gen["y"], X, weights=weights).fit(cov_type="HC1", use_t=True)

print("FGLS with default standard errors (regress y x2 x3 [aweight=1/varu])")
print(coef_table(fgls.params, fgls.bse, df_resid, names).to_string())
print("\nWLS: the same estimator with robust standard errors (regress y x2 x3 [aweight=1/varu], vce(robust))")
print(coef_table(wls_robust.params, wls_robust.bse, df_resid, names).to_string())

# FGLS คือ OLS ของตัวแปรที่หารด้วยส่วนเบี่ยงเบนมาตรฐานที่ประมาณได้
scale = np.sqrt(varu)
ols_transformed = sm.OLS(gen["y"].to_numpy() / scale, Xm / scale[:, None]).fit()
gap = np.abs(np.asarray(ols_transformed.params) - np.asarray(fgls.params)).max()
print(f"\nFGLS equals OLS on the transformed data: {gap < 1e-8}")

# %%
summary_table = pd.DataFrame(
    {
        "OLS": np.asarray(ols_default.params),
        "SE default": np.asarray(ols_default.bse),
        "SE robust": np.asarray(ols_robust.bse),
        "FGLS/WLS": np.asarray(fgls.params),
        "SE FGLS": np.asarray(fgls.bse),
        "SE WLS robust": np.asarray(wls_robust.bse),
        "True SD GLS": sd_gls_true,
    },
    index=names,
)
print("OLS and FGLS/WLS (true coefficients are all 1)")
print(summary_table.round(4).to_string())

# %% [markdown]
# **การตีความผล** ค่าประมาณ FGLS ของสัมประสิทธิ์ $x_2$ และ $x_3$ เท่ากับ 0.997 และ 1.014 ซึ่งใกล้ค่าจริงมากกว่า OLS ในตัวอย่างชุดนี้ ในด้านความแม่นยำ standard error ของ $x_2$ ลดจาก 0.0410 ในกรณี OLS แบบ robust เหลือ 0.0184 ในกรณี WLS แบบ robust หรือลดลงราวร้อยละ 55 และใกล้กับส่วนเบี่ยงเบนมาตรฐานจริงของ GLS ซึ่งเท่ากับ 0.0189 ในทำนองเดียวกัน standard error แบบ robust ของ $x_3$ ลดจาก 0.0349 เหลือ 0.0203 เพราะการถ่วงน้ำหนักลดอิทธิพลของหน่วยสังเกตที่มีความแปรปรวนสูง ซึ่งมีผลต่อทุกสัมประสิทธิ์
#
# การเปรียบเทียบที่เหมาะสมคือ OLS แบบ robust กับ WLS แบบ robust เนื่องจาก standard error แบบ default ของ OLS ไม่ถูกต้องในกรณีนี้ ค่าดังกล่าวจึงใช้วัดประสิทธิภาพที่เพิ่มขึ้นไม่ได้
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ประการที่หนึ่ง หากแบบจำลองความแปรปรวนห่างจากความจริงมาก WLS อาจมีประสิทธิภาพต่ำกว่า OLS ได้ แม้การอนุมานแบบ robust ยังใช้ได้ ประการที่สอง หากสมการค่าเฉลี่ยกำหนดไว้ผิด OLS และ WLS อาจลู่เข้าสู่ค่าต่างกัน เพราะให้น้ำหนักแก่หน่วยสังเกตต่างกัน ความแตกต่างที่ชัดเจนระหว่างสัมประสิทธิ์ทั้ง 2 ชุดจึงเป็นสัญญาณให้ทบทวนสมการค่าเฉลี่ย ประการที่สาม น้ำหนักต้องเป็นส่วนกลับของความแปรปรวน มิใช่ส่วนกลับของส่วนเบี่ยงเบนมาตรฐาน

# %% [markdown]
# ### 4.3 การพยากรณ์นอกตัวอย่าง
#
# สไลด์บรรยาย (ไฟล์ PDF) หน้า 13 เปรียบเทียบการพยากรณ์ของ OLS กับ FGLS โดยประมาณค่าจากหน่วยสังเกต 450 หน่วยแรก แล้วพยากรณ์ 50 หน่วยสุดท้าย ความคลาดเคลื่อนของการพยากรณ์คือ $y_i - x_i'\hat\beta$ ค่าที่ใช้เปรียบเทียบคือ root mean squared error (RMSE) ซึ่งรวมผลของค่าเฉลี่ยและการกระจายของความคลาดเคลื่อนไว้ด้วยกัน
#
# | Stata | Python |
# |---|---|
# | `regress y x2 x3 if _n < 451` | `sm.OLS(y_arr[train], Xm[train]).fit()` |
# | `regress y x2 x3 [aweight=1/varu] if _n < 451` | `sm.WLS(y_arr[train], Xm[train], weights=weights[train]).fit()` |
# | `generate double perr1 = y - yhat1` | `pred["y"] - pred["yhat1 (OLS)"]` |
#
# ในตารางผล แถว perr1 และ perr2 คือความคลาดเคลื่อนของการพยากรณ์จาก OLS และ FGLS คอลัมน์ Mean แสดงค่าเฉลี่ยของความคลาดเคลื่อน ซึ่งบอกทิศทางความเอนเอียงของการพยากรณ์ในตัวอย่างนี้ ส่วนคอลัมน์ Std. Dev. แสดงการกระจาย

# %%
n_train = 450
train, test = slice(0, n_train), slice(n_train, N_OBS)
y_arr = gen["y"].to_numpy()
fit_ols = sm.OLS(y_arr[train], Xm[train]).fit()
fit_wls = sm.WLS(y_arr[train], Xm[train], weights=weights[train]).fit()

pred = pd.DataFrame({"y": y_arr[test], "yhat1 (OLS)": Xm[test] @ fit_ols.params, "yhat2 (FGLS)": Xm[test] @ fit_wls.params})
pred["perr1 (OLS)"] = pred["y"] - pred["yhat1 (OLS)"]
pred["perr2 (FGLS)"] = pred["y"] - pred["yhat2 (FGLS)"]
print("Out-of-sample prediction for the last 50 observations")
print(summarize(pred).round(4).to_string())
for col in ("perr1 (OLS)", "perr2 (FGLS)"):
    print(f"RMSE {col}: {np.sqrt((pred[col] ** 2).mean()):.4f}")

# %% [markdown]
# RMSE ของ OLS และ FGLS เท่ากับ 3.40 และ 3.38 ซึ่งแทบไม่ต่างกัน ผลนี้มิได้ขัดแย้งกับประสิทธิภาพที่สูงกว่าของ FGLS เนื่องจากความคลาดเคลื่อนของการพยากรณ์ส่วนใหญ่มาจาก $u_i$ ของหน่วยสังเกตใหม่ ซึ่งไม่มีวิธีใดลดได้ ส่วนที่มาจากความไม่แน่นอนของ $\hat\beta$ มีขนาดเล็กเมื่อใช้ตัวอย่าง 450 หน่วย ประโยชน์หลักของ FGLS จึงอยู่ที่การอนุมานเกี่ยวกับ $\beta$ ทั้งนี้ น้ำหนักที่ใช้ในขั้นนี้คำนวณจากข้อมูลทั้ง 500 หน่วยตาม do-file หากต้องการประเมินการพยากรณ์อย่างเคร่งครัด ควรประมาณค่าฟังก์ชันความแปรปรวนจาก 450 หน่วยแรกเท่านั้น

# %% [markdown]
# ## 5. การกระจายของตัวประมาณค่าเมื่อสุ่มตัวอย่างซ้ำ
#
# ผลจากตัวอย่างชุดเดียวไม่เพียงพอสำหรับสรุปคุณสมบัติของตัวประมาณค่า หัวข้อนี้จึงใช้การจำลองแบบ Monte Carlo โดยสร้างตัวอย่างใหม่ 1,000 ชุดจากกระบวนการเดิม แล้วพิจารณาการกระจายของค่าประมาณสัมประสิทธิ์ $x_2$ จาก 4 วิธี ได้แก่ OLS, FGLS ที่ใช้ NLS, FGLS ที่ใช้การถดถอยของ log และ GLS ที่ใช้ส่วนกลับของความแปรปรวนจริงเป็นน้ำหนัก
#
# คอลัมน์ SD คือส่วนเบี่ยงเบนมาตรฐานของค่าประมาณข้ามตัวอย่าง ซึ่งเป็นค่าที่ standard error ต้องการประมาณ คอลัมน์ IQR/1.349 วัดการกระจายโดยไม่อ่อนไหวต่อค่าสุดขั้ว และเท่ากับ SD เมื่อการแจกแจงเป็นแบบปกติ คอลัมน์ Coverage คือสัดส่วนของตัวอย่างที่ช่วงความเชื่อมั่นร้อยละ 95 ครอบคลุมค่าจริง ค่าที่เหมาะสมคือ 0.95

# %%
N_SIM = 1000
rng_mc = np.random.default_rng(2009)


def wls_fit(y_s, X_s, w):
    """WLS พร้อม default SE และ robust SE (HC1)"""
    A = np.linalg.inv((X_s.T * w) @ X_s)
    b = A @ (X_s.T @ (w * y_s))
    r = y_s - X_s @ b
    n, k = X_s.shape
    se_def = np.sqrt(np.diag(A) * (w * r**2).sum() / (n - k))
    meat = (X_s.T * (w * r) ** 2) @ X_s
    se_rob = np.sqrt(np.diag(A @ meat @ A) * n / (n - k))
    return b, se_def, se_rob


draws = {"OLS": [], "FGLS (NLS)": [], "FGLS (log)": [], "GLS (true weights)": []}
alpha_draws = []
n_unstable = 0
for _ in range(N_SIM):
    x2_s, x3_s, e_s = 5 * rng_mc.standard_normal((3, N_OBS))
    var_s = 25 * np.exp(-1 + 0.2 * x2_s)
    y_s = 1 + x2_s + x3_s + np.sqrt(np.exp(-1 + 0.2 * x2_s)) * e_s
    X_s = np.column_stack([np.ones(N_OBS), x2_s, x3_s])
    draw_ols = wls_fit(y_s, X_s, np.ones(N_OBS))
    r2 = (y_s - X_s @ draw_ols[0]) ** 2
    # ค่าเริ่มต้นจากการถดถอยของ log โดยเลื่อนจุดตัดด้วยค่าคาดหมายของ log ไคสแควร์
    g_s = np.linalg.lstsq(X_s[:, :2], np.log(r2), rcond=None)[0]
    a_s, _ = optimize.curve_fit(skedastic, x2_s, r2, p0=[g_s[0] - shift, g_s[1]], jac=skedastic_jac, maxfev=5000)
    alpha_draws.append(a_s)
    draws["OLS"].append([v[1] for v in draw_ols])
    var_nls = skedastic(x2_s, *a_s)
    if var_nls.min() < 1e-8:
        n_unstable += 1  # NLS ให้ความแปรปรวนใกล้ศูนย์ที่บางค่าของ x2 จึงใช้เป็นน้ำหนักไม่ได้
    else:
        draws["FGLS (NLS)"].append([v[1] for v in wls_fit(y_s, X_s, 1 / var_nls)])
    draws["FGLS (log)"].append([v[1] for v in wls_fit(y_s, X_s, 1 / skedastic(x2_s, *g_s))])
    draws["GLS (true weights)"].append([v[1] for v in wls_fit(y_s, X_s, 1 / var_s)])

crit = stats.t.ppf(0.975, N_OBS - 3)
rows = {}
for name, values in draws.items():
    b, se_def, se_rob = np.array(values).T
    iqr = np.subtract(*np.percentile(b, [75, 25]))
    rows[name] = [len(b), b.mean(), b.std(ddof=1), iqr / 1.349, se_def.mean(), se_rob.mean(),
                  (np.abs(b - 1) < crit * se_def).mean(), (np.abs(b - 1) < crit * se_rob).mean()]
mc_table = pd.DataFrame(rows, index=["Samples", "Mean", "SD", "IQR/1.349", "Mean default SE", "Mean robust SE",
                                     "Coverage default", "Coverage robust"]).T
print(f"Coefficient on x2 in {N_SIM} simulated samples (true value 1, nominal coverage 0.95)")
mc_table["Samples"] = mc_table["Samples"].astype(int)
print(mc_table.round(4).to_string())
print(f"Samples in which NLS gave a variance close to zero (excluded from the FGLS (NLS) row): {n_unstable}")
pct = pd.DataFrame(np.percentile(np.array(alpha_draws), [5, 25, 50, 75, 95], axis=0),
                   index=["5%", "25%", "50%", "75%", "95%"], columns=["a0 (true 2.2189)", "a1 (true 0.2)"])
print("\nPercentiles of the NLS estimates of the skedasticity function")
print(pct.round(4).to_string())

# %% [markdown]
# ค่าเฉลี่ยของทุกวิธีใกล้ 1 ซึ่งสอดคล้องกับความไม่เอนเอียงของ OLS และ GLS สำหรับ OLS ค่าเฉลี่ยของ standard error แบบ default อยู่ที่ราว 0.035 ซึ่งต่ำกว่า SD ของค่าประมาณจากการจำลองที่ราว 0.048 ช่วงความเชื่อมั่นที่ใช้ standard error แบบ default จึงครอบคลุมค่าจริงเพียงราวร้อยละ 85 ขณะที่แบบ robust ครอบคลุมราวร้อยละ 95 ผลนี้แสดงขนาดของความผิดพลาดในการอนุมานเมื่อละเลยความแปรปรวนไม่คงที่
#
# SD ของ FGLS และ GLS อยู่ที่ราว 0.022 ถึง 0.024 ซึ่งเท่ากับราวครึ่งหนึ่งของ SD ของ OLS ประสิทธิภาพที่เพิ่มขึ้นจึงมีขนาดมากในแบบจำลองนี้ อย่างไรก็ตาม coverage ของ FGLS ที่ใช้ NLS ต่ำกว่าร้อยละ 95 เล็กน้อย ส่วนหนึ่งเนื่องจาก standard error ไม่ได้รวมความไม่แน่นอนจากการประมาณค่าน้ำหนัก นอกจากนี้ coverage ของช่วงความเชื่อมั่นแบบ robust ในกลุ่ม FGLS และ GLS อยู่ที่ราวร้อยละ 93 ถึง 94 แม้ในกรณีที่ใช้ส่วนกลับของความแปรปรวนจริงเป็นน้ำหนัก เนื่องจาก robust standard error มักต่ำกว่า SD เล็กน้อยเมื่อขนาดตัวอย่างจำกัด
#
# ค่าประมาณ NLS ของฟังก์ชันความแปรปรวนกระจายกว้าง โดยร้อยละ 90 ของค่าความชันอยู่ระหว่างราว 0.13 ถึง 0.34 และมีตัวอย่างราวร้อยละ 1 ถึง 2 ที่ NLS ปรับเส้นตามส่วนตกค้างขนาดใหญ่เพียงไม่กี่หน่วย จนให้ความแปรปรวนใกล้ 0 และใช้เป็นน้ำหนักไม่ได้ แถว FGLS (NLS) ในตารางจึงคำนวณจากตัวอย่าง 985 ชุดที่เหลือ และไม่ได้สะท้อนผลของตัวอย่างที่มีปัญหาดังกล่าว ส่วน FGLS ที่ใช้การถดถอยของ log ไม่พบปัญหานี้ในแบบจำลองที่พิจารณา งานประยุกต์จึงควรตรวจค่าของน้ำหนักก่อนประมาณค่าขั้นที่ 2 ทุกครั้ง

# %% [markdown]
# ## 6. ระบบสมการ Seemingly Unrelated Regression (SUR)
#
# ### 6.1 ข้อมูลค่าใช้จ่ายด้านสุขภาพ
#
# ตัวอย่างนี้พิจารณาค่าใช้จ่าย 2 ประเภทของบุคคลเดียวกัน คือค่ายาตามใบสั่งแพทย์และค่าใช้จ่ายทางการแพทย์อื่น ปัจจัยที่สังเกตไม่ได้ เช่น ความรุนแรงของโรค หรือทัศนคติต่อการรักษา อาจมีผลต่อค่าใช้จ่ายทั้ง 2 ประเภท ค่าคลาดเคลื่อนของ 2 สมการจึงมีแนวโน้มที่จะมีสหสัมพันธ์กัน

# %%
surdata = pd.read_excel(data_path("Chap3_surdata.xlsx"))
sur_vars = ["ldrugexp", "ltotothr", "age", "age2", "educyr", "actlim", "totchr", "medicaid", "private"]
print("All observations")
print(summarize(surdata[sur_vars]).round(4).to_string())

# ใช้เฉพาะหน่วยสังเกตที่มีค่าของตัวแปรตามครบทั้ง 2 สมการ
sur = surdata[sur_vars].dropna().reset_index(drop=True)
print("\nldrugexp when both dependent variables are observed")
print(summarize(sur[["ldrugexp"]]).round(4).to_string())

# %% [markdown]
# ข้อมูลมีบุคคล 3,384 คน ค่า log ของค่ายามีข้อมูล 3,285 คน และ log ของค่าใช้จ่ายอื่นมีข้อมูล 3,350 คน เนื่องจากไม่สามารถหา log ของค่าใช้จ่ายที่เท่ากับ 0 ได้ `sureg` และ `SUR` ใช้เฉพาะบุคคลที่มีข้อมูลครบทั้ง 2 สมการ จำนวน 3,251 คน ผลการวิเคราะห์จึงใช้กับผู้ที่มีค่าใช้จ่ายเป็นบวกทั้ง 2 ประเภท

# %% [markdown]
# ### 6.2 OLS รายสมการและสหสัมพันธ์ของส่วนตกค้าง
#
# ขั้นแรกของ SUR คือการประมาณค่าแต่ละสมการด้วย OLS แยกกัน ผลในเซลล์ต่อไปนี้จึงเป็น OLS รายสมการ ยังไม่ใช่ SUR ส่วนตกค้างของ 2 สมการใช้คำนวณสหสัมพันธ์ $r_{12}$ และใช้ทดสอบสมมติฐานว่าค่าคลาดเคลื่อนของ 2 สมการไม่มีสหสัมพันธ์กันด้วยค่าสถิติ Breusch-Pagan
#
# $$ LM = N r_{12}^2 \sim \chi^2(1) \quad \text{under } H_0: \sigma_{12} = 0 $$
#
# การแจกแจง $\chi^2$ ใช้ได้โดยประมาณเมื่อขนาดตัวอย่างใหญ่ ทั้งนี้ การทดสอบดังกล่าวใช้ชื่อเดียวกับหัวข้อ 3.2 แต่มีสมมติฐานหลักต่างกัน กล่าวคือ หัวข้อ 3.2 ทดสอบความแปรปรวนคงที่ ส่วนหัวข้อนี้ทดสอบว่าค่าคลาดเคลื่อนของ 2 สมการไม่มีสหสัมพันธ์กัน

# %%
x_drug = ["age", "age2", "actlim", "totchr", "medicaid", "private"]
x_other = ["age", "age2", "educyr", "actlim", "totchr", "private"]
N_SUR = len(sur)

X_drug = sm.add_constant(sur[x_drug])
X_other = sm.add_constant(sur[x_other])
ols_drug = sm.OLS(sur["ldrugexp"], X_drug).fit()
ols_other = sm.OLS(sur["ltotothr"], X_other).fit()

print("Equation-by-equation OLS (not SUR): dependent variable ldrugexp")
print(coef_table(ols_drug.params, ols_drug.bse, ols_drug.df_resid, X_drug.columns).to_string())
print("\nEquation-by-equation OLS (not SUR): dependent variable ltotothr")
print(coef_table(ols_other.params, ols_other.bse, ols_other.df_resid, X_other.columns).to_string())

rho = np.corrcoef(ols_drug.resid, ols_other.resid)[0, 1]
lm_indep = N_SUR * rho**2
print(f"\nCorrelation of the OLS residuals across equations: {rho:.4f}")
print(f"Breusch-Pagan test of independence: chi2(1) = {lm_indep:.3f}, p = {stats.chi2.sf(lm_indep, 1):.4f}")

# %% [markdown]
# สหสัมพันธ์ของส่วนตกค้างเท่ากับ 0.1741 ค่าสถิติ $\chi^2(1)$ เท่ากับ 98.590 และ p-value ต่ำกว่า 0.0001 จึงปฏิเสธสมมติฐานว่าไม่มีสหสัมพันธ์ อย่างมีนัยสำคัญทางสถิติที่ระดับร้อยละ 1 ผลนี้สนับสนุนการใช้ SUR อย่างไรก็ตาม ขนาดของสหสัมพันธ์ค่อนข้างต่ำ ประสิทธิภาพที่เพิ่มขึ้นจึงคาดว่าจะมีจำกัด การปฏิเสธสมมติฐานอย่างชัดเจนส่วนหนึ่งเป็นผลจากขนาดตัวอย่างที่ใหญ่

# %% [markdown]
# ### 6.3 การประมาณค่า SUR
#
# **แนวคิดและแบบจำลอง** ระบบสมการสำหรับบุคคล $i$ และสมการ $j = 1, 2$ คือ
#
# $$ y_{ij} = x_{ij}'\beta_j + u_{ij}, \qquad E[u_{ij}u_{ij'} \mid X] = \sigma_{jj'} $$
#
# ในหัวข้อนี้ $\Sigma$ คือเมทริกซ์ขนาด $2 \times 2$ ของ $\sigma_{jj'}$ ซึ่งต่างจาก working variance matrix ในหัวข้อที่ 1 เมื่อเรียงข้อมูลเป็นรายสมการ และค่าคลาดเคลื่อนของบุคคลต่างคนกันไม่มีสหสัมพันธ์กัน เมทริกซ์ความแปรปรวนของค่าคลาดเคลื่อนทั้งระบบคือ $\Omega = \Sigma \otimes I_N$ โดย $\otimes$ คือผลคูณ Kronecker และ $I_N$ คือเมทริกซ์เอกลักษณ์ขนาด $N$ ตัวประมาณค่า SUR จึงเป็น FGLS ของทั้งระบบ
#
# $$ \hat\beta_{SUR} = \left[X'(\hat\Sigma^{-1} \otimes I_N)X\right]^{-1}X'(\hat\Sigma^{-1} \otimes I_N)y, \qquad \hat\sigma_{jj'} = \frac{1}{N}\sum_{i=1}^{N}\hat u_{ij}\hat u_{ij'} $$
#
# โดย $\hat u_{ij}$ คือส่วนตกค้างจาก OLS รายสมการ วิธีนี้ใช้ข้อมูลจากส่วนตกค้างของสมการหนึ่ง เพื่อลดความไม่แน่นอนของอีกสมการหนึ่ง
#
# **ข้อสมมติ** ความคงเส้นคงวาต้องอาศัย $E[u_{ij} \mid x_{i1}, x_{i2}] = 0$ ทุกสมการ กล่าวคือ ค่าคลาดเคลื่อนของแต่ละสมการต้องไม่สัมพันธ์กับตัวแปรอธิบายของทุกสมการ ซึ่งเข้มงวดกว่า OLS รายสมการ ส่วนสูตร standard error แบบ default ต้องอาศัยความเป็นอิสระระหว่างบุคคล และ $\Sigma$ ที่เท่ากันทุกบุคคล
#
# | Stata | Python |
# |---|---|
# | `sureg (ldrugexp ...) (ltotothr ...)` | `SUR(equations).fit(method="gls", cov_type="unadjusted")` |
# | ตัวเลือก `corr` | `np.corrcoef` ของส่วนตกค้าง OLS และค่า $N r_{12}^2$ |
#
# **วิธีอ่านผล** ตารางของแต่ละสมการแสดงสัมประสิทธิ์และค่า z เนื่องจาก `sureg` ใช้การแจกแจงปกติสำหรับตัวอย่างขนาดใหญ่ และใช้ตัวหาร $N$ ในการคำนวณ $\hat\Sigma$ ค่า $\chi^2$ ที่หัวตารางทดสอบว่าสัมประสิทธิ์ทุกตัวในสมการนั้น ยกเว้นค่าคงที่ เท่ากับ 0 ร่วมกัน สัมประสิทธิ์ของตัวแปรหุ่นในสมการ log แปลงเป็นร้อยละได้ด้วย $100[\exp(\hat\beta) - 1]$ ร้อยละดังกล่าวเป็นความแตกต่างของค่าเฉลี่ยเรขาคณิต (geometric mean) ของค่าใช้จ่าย และเท่ากับความแตกต่างของค่าเฉลี่ยเลขคณิตเมื่อการแจกแจงของค่าคลาดเคลื่อนไม่ขึ้นกับตัวแปรอธิบายนั้น ส่วน RMSE และ R-sq ที่หัวตารางคำนวณแยกรายสมการจากส่วนตกค้างของ SUR โดย RMSE ใช้ตัวหาร $N$

# %%
equations = {
    "ldrugexp": {"dependent": sur["ldrugexp"], "exog": X_drug},
    "ltotothr": {"dependent": sur["ltotothr"], "exog": X_other},
}
sur_model = SUR(equations)
sur_res = sur_model.fit(method="gls", cov_type="unadjusted")


def wald(params, cov, restrictions):
    """Wald test ของข้อจำกัดเชิงเส้น R b = 0 โดย restrictions เป็นรายการของ dict {ชื่อสัมประสิทธิ์: ค่าถ่วง}"""
    R = np.array([[row.get(name, 0.0) for name in params.index] for row in restrictions])
    diff = R @ params.to_numpy()
    stat = diff @ np.linalg.solve(R @ cov.to_numpy() @ R.T, diff)
    return stat, len(restrictions), stats.chi2.sf(stat, len(restrictions))


def print_system(res):
    for eq, spec in equations.items():
        slopes = [f"{eq}_{v}" for v in spec["exog"].columns if v != "const"]
        chi2, dof, p = wald(res.params, res.cov, [{s: 1.0} for s in slopes])
        fitted_resid = res.resids[eq]
        rmse = np.sqrt((fitted_resid**2).mean())
        r2_eq = 1 - (fitted_resid**2).sum() / ((spec["dependent"] - spec["dependent"].mean()) ** 2).sum()
        print(f"\nEquation {eq}: N = {len(fitted_resid)}, RMSE = {rmse:.6f}, R-sq = {r2_eq:.4f}, chi2({dof}) = {chi2:.2f}, p = {p:.4f}")
        keep = [f"{eq}_{v}" for v in spec["exog"].columns]
        print(coef_table(res.params[keep], res.std_errors[keep], None, spec["exog"].columns).to_string())


print("Seemingly unrelated regression (sureg)")
print_system(sur_res)

# %%
small = np.sqrt(ols_drug.df_resid / N_SUR)
b_hat = sur_res.params
gain = pd.DataFrame(
    {
        "OLS coef.": np.r_[ols_drug.params, ols_other.params],
        "SUR coef.": b_hat.to_numpy(),
        "OLS SE (divisor N)": np.r_[ols_drug.bse, ols_other.bse] * small,
        "SUR SE": sur_res.std_errors.to_numpy(),
    },
    index=b_hat.index,
)
gain["SE ratio SUR/OLS"] = gain["SUR SE"] / gain["OLS SE (divisor N)"]
print("Efficiency of SUR relative to equation-by-equation OLS")
print(gain.round(4).to_string())
print(f"\nLower bound of the ratio with two equations: sqrt(1 - rho^2) = {np.sqrt(1 - rho**2):.4f}")

for eq in ("ldrugexp", "ltotothr"):
    peak = -b_hat[f"{eq}_age"] / (2 * b_hat[f"{eq}_age2"])
    pct_private = 100 * (np.exp(b_hat[f"{eq}_private"]) - 1)
    pct_chronic = 100 * (np.exp(b_hat[f"{eq}_totchr"]) - 1)
    pct_actlim = 100 * (np.exp(b_hat[f"{eq}_actlim"]) - 1)
    print(f"{eq}: age of maximum = {peak:.1f}; percent difference: private {pct_private:.1f}, "
          f"one more chronic condition {pct_chronic:.1f}, actlim {pct_actlim:.1f}")

# เมื่อทุกสมการใช้ตัวแปรอธิบายชุดเดียวกัน SUR ให้ค่าประมาณเท่ากับ OLS
X_same = sm.add_constant(sur[["age", "age2", "educyr", "actlim", "totchr", "medicaid", "private"]])
same = SUR({"ldrugexp": {"dependent": sur["ldrugexp"], "exog": X_same},
            "ltotothr": {"dependent": sur["ltotothr"], "exog": X_same}}).fit(method="gls", cov_type="unadjusted")
ols_same = np.r_[sm.OLS(sur["ldrugexp"], X_same).fit().params, sm.OLS(sur["ltotothr"], X_same).fit().params]
print(f"\nIdentical regressors in both equations: SUR equals OLS: {np.abs(same.params.to_numpy() - ols_same).max() < 1e-6}")

# %% [markdown]
# **การตีความผล** ร้อยละในย่อหน้านี้และย่อหน้าถัดไปหมายถึงความแตกต่างของค่าเฉลี่ยเรขาคณิตของค่าใช้จ่าย เมื่อตัวแปรอื่นในสมการคงที่ จำนวนโรคเรื้อรังมีความสัมพันธ์กับค่าใช้จ่ายทั้ง 2 ประเภท โดยโรคเรื้อรังที่เพิ่มขึ้น 1 โรคสัมพันธ์กับค่ายาที่สูงขึ้นราวร้อยละ 49 และค่าใช้จ่ายอื่นที่สูงขึ้นราวร้อยละ 33 ผู้ที่มีข้อจำกัดในการทำกิจกรรมมีค่าใช้จ่ายอื่นสูงกว่าราวร้อยละ 109 ความสัมพันธ์กับอายุเป็นรูปโค้งคว่ำ โดยค่าเฉลี่ยเรขาคณิตของค่าใช้จ่ายสูงสุดที่อายุราว 75 ถึง 76 ปีในทั้ง 2 สมการ นอกจากนี้ ในสมการค่าใช้จ่ายอื่น จำนวนปีการศึกษาที่เพิ่มขึ้น 1 ปีสัมพันธ์กับค่าใช้จ่ายที่สูงขึ้นราวร้อยละ 7 และมีนัยสำคัญทางสถิติที่ระดับร้อยละ 1 ส่วนผู้ได้รับสิทธิ Medicaid มีค่ายาสูงกว่าราวร้อยละ 11 แต่ p-value เท่ากับ 0.071 จึงไม่มีนัยสำคัญทางสถิติที่ระดับร้อยละ 5
#
# ผู้ที่มีประกันเอกชนมีค่าใช้จ่ายอื่นสูงกว่าราวร้อยละ 31 และมีนัยสำคัญทางสถิติที่ระดับร้อยละ 1 ส่วนค่ายาสูงกว่าราวร้อยละ 8 โดยมี p-value เท่ากับ 0.063 จึงไม่มีนัยสำคัญทางสถิติที่ระดับร้อยละ 5 ความสัมพันธ์นี้ไม่ควรตีความเป็นผลเชิงสาเหตุของประกัน เนื่องจากบุคคลเลือกซื้อประกันเอง และการเลือกอาจสัมพันธ์กับสุขภาพและรายได้ที่ไม่ได้อยู่ในสมการ
#
# ด้านประสิทธิภาพ การเปรียบเทียบนี้ปรับ standard error ของ OLS ให้ใช้ตัวหาร $N$ เช่นเดียวกับ `sureg` คอลัมน์ OLS SE (divisor N) จึงต่ำกว่าค่าในหัวข้อ 6.2 เล็กน้อย ผลการเปรียบเทียบพบว่า standard error ของ SUR ต่ำกว่า OLS ไม่เกินร้อยละ 1.5 สำหรับระบบ 2 สมการที่ทราบ $\Sigma$ อัตราส่วนของ standard error มีค่าต่ำสุดเท่ากับ $\sqrt{1 - \rho^2}$ โดย $\rho$ คือสหสัมพันธ์ของค่าคลาดเคลื่อนระหว่าง 2 สมการ เมื่อแทนด้วย $r_{12}$ ค่าต่ำสุดเท่ากับ 0.985 ประสิทธิภาพที่เพิ่มขึ้นปรากฏเกือบทั้งหมดที่ `medicaid` และ `educyr` ซึ่งแต่ละตัวอยู่ในสมการเดียว ส่วนตัวแปรที่อยู่ในทั้ง 2 สมการแทบไม่เปลี่ยนแปลง ผลบรรทัดสุดท้ายแสดงว่า เมื่อทั้ง 2 สมการใช้ตัวแปรอธิบายชุดเดียวกัน SUR ให้ค่าประมาณเท่ากับ OLS
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ประการที่หนึ่ง หากสมการใดสมการหนึ่งกำหนดไว้ผิด ค่าประมาณของอีกสมการหนึ่งอาจเอนเอียงตามไปด้วย เพราะ SUR ใช้ส่วนตกค้างของทั้ง 2 สมการร่วมกันในการประมาณค่า ขณะที่ OLS รายสมการไม่มีปัญหานี้ ประการที่สอง ข้อดีของ SUR มิได้มีเพียงประสิทธิภาพ แต่ยังให้ความแปรปรวนร่วมของสัมประสิทธิ์ข้ามสมการ ซึ่งจำเป็นสำหรับการทดสอบในหัวข้อที่ 7 ประการที่สาม คำสั่ง `breusch_pagan()` ของ linearmodels ใช้ส่วนตกค้างของ SUR จึงให้ค่าต่างจาก `sureg` ซึ่งใช้ส่วนตกค้างของ OLS เล็กน้อย

# %% [markdown]
# ### 6.4 Robust standard error และ bootstrap สำหรับ SUR
#
# **แนวคิดและแบบจำลอง** สูตรความแปรปรวนของ `sureg` กำหนดให้ $\Sigma$ เท่ากันทุกบุคคล หากเงื่อนไขนี้ไม่เป็นจริง สามารถใช้ bootstrap แบบสุ่มบุคคลใส่คืน (pairs bootstrap) ได้ แต่ละรอบของ bootstrap ประกอบด้วยการสุ่มบุคคล $N$ คนแบบใส่คืน และการประมาณค่า SUR ใหม่ทั้ง 2 ขั้น จากนั้นใช้ส่วนเบี่ยงเบนมาตรฐานของค่าประมาณข้ามรอบเป็น standard error
#
# $$ se_{boot}(\hat\beta_k) = \sqrt{\frac{1}{B-1}\sum_{b=1}^{B}\left(\hat\beta_k^{(b)} - \bar\beta_k\right)^2} $$
#
# โดย $B$ คือจำนวนรอบ $\hat\beta_k^{(b)}$ คือค่าประมาณจากรอบที่ $b$ และ $\bar\beta_k$ คือค่าเฉลี่ยของค่าประมาณทุกรอบ
#
# **ข้อสมมติ** วิธีนี้ถือว่าบุคคลแต่ละคนเป็นหน่วยสังเกตที่สุ่มมาอย่างอิสระจากประชากรเดียวกัน เนื่องจากข้อมูลที่ใช้ไม่มีตัวแปรน้ำหนัก ชั้นภูมิ และ PSU การวิเคราะห์ในหัวข้อนี้จึงไม่ได้คำนึงถึงการออกแบบการสำรวจของ MEPS นอกจากนี้ ต้องสุ่มทั้ง 2 สมการของบุคคลเดียวกันพร้อมกัน เพื่อรักษาสหสัมพันธ์ข้ามสมการไว้
#
# | Stata | Python |
# |---|---|
# | `bootstrap, reps(400) seed(10101): sureg ...` | วนรอบ `N_BOOT` ครั้งด้วยฟังก์ชัน `sur_fgls` |
# | ไม่มีตัวเลือก `vce(robust)` ใน `sureg` | `SUR(...).fit(cov_type="robust")` |
#
# **วิธีอ่านผล** ตารางเปรียบเทียบ standard error 3 แบบของสัมประสิทธิ์ชุดเดียวกัน คือแบบ `sureg` แบบ bootstrap และแบบ robust sandwich ซึ่งคำนวณจากสูตรโดยใช้ส่วนตกค้างของแต่ละบุคคล แทนข้อสมมติว่า $\Sigma$ เท่ากันทุกบุคคล จำนวนรอบ 400 เท่ากับที่ใช้ในสไลด์บรรยาย

# %%
N_BOOT = 400
rng_boot = np.random.default_rng(10101)

y1, y2 = sur["ldrugexp"].to_numpy(), sur["ltotothr"].to_numpy()
Z1, Z2 = X_drug.to_numpy(), X_other.to_numpy()


def sur_fgls(y1, y2, Z1, Z2):
    """SUR แบบ 2 ขั้นสำหรับ 2 สมการ คืนเวกเตอร์สัมประสิทธิ์ของทั้งระบบ"""
    r1 = y1 - Z1 @ np.linalg.solve(Z1.T @ Z1, Z1.T @ y1)
    r2 = y2 - Z2 @ np.linalg.solve(Z2.T @ Z2, Z2.T @ y2)
    S = np.linalg.inv(np.cov(np.vstack([r1, r2]), bias=True))
    A = np.block([[S[0, 0] * Z1.T @ Z1, S[0, 1] * Z1.T @ Z2], [S[1, 0] * Z2.T @ Z1, S[1, 1] * Z2.T @ Z2]])
    c = np.r_[Z1.T @ (S[0, 0] * y1 + S[0, 1] * y2), Z2.T @ (S[1, 0] * y1 + S[1, 1] * y2)]
    return np.linalg.solve(A, c)


boot = np.empty((N_BOOT, len(sur_res.params)))
for b in range(N_BOOT):
    idx = rng_boot.integers(0, N_SUR, N_SUR)  # สุ่มบุคคลแบบใส่คืน โดยคงทั้ง 2 สมการของบุคคลเดียวกันไว้ด้วยกัน
    boot[b] = sur_fgls(y1[idx], y2[idx], Z1[idx], Z2[idx])

sur_rob = sur_model.fit(method="gls", cov_type="robust")
boot_table = pd.DataFrame(
    {
        "Coef.": sur_res.params,
        "SE (sureg)": sur_res.std_errors,
        "SE (bootstrap)": boot.std(axis=0, ddof=1),
        "SE (robust sandwich)": sur_rob.std_errors,
    }
)
print(f"Standard errors of the SUR estimator ({N_BOOT} bootstrap replications)")
print(boot_table.round(6).to_string())

# %% [markdown]
# **การตีความผล** standard error ทั้ง 3 แบบใกล้เคียงกัน โดยความแตกต่างจากแบบ `sureg` ไม่เกินร้อยละ 10 ในทุกสัมประสิทธิ์ ข้อสรุปเรื่องนัยสำคัญของตัวแปรหลักจึงไม่เปลี่ยนแปลง ผลนี้ชี้ว่าความแปรปรวนไม่คงที่มีผลต่อการอนุมานไม่มากในตัวอย่างนี้
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ค่า bootstrap มีความคลาดเคลื่อนจากการจำลอง เมื่อใช้ 400 รอบ ความคลาดเคลื่อนของ standard error อยู่ที่ราวร้อยละ 3 ถึง 4 และตัวเลขเปลี่ยนไปตามค่า seed ที่กำหนดให้ตัวสร้างตัวเลขสุ่ม การสุ่มส่วนตกค้างแยกรายสมการเป็นข้อผิดพลาด เพราะไม่รักษาสหสัมพันธ์ระหว่างสมการไว้

# %% [markdown]
# ## 7. การทดสอบและการประมาณค่าภายใต้ข้อจำกัดข้ามสมการ
#
# ### 7.1 Wald test
#
# **แนวคิดและแบบจำลอง** ข้อจำกัดเชิงเส้น (linear restriction) จำนวน $q$ ข้อเขียนได้ในรูป $H_0: R\beta = r$ โดย $\beta$ รวมสัมประสิทธิ์ของทุกสมการ $R$ คือเมทริกซ์ที่กำหนดผลรวมเชิงเส้นของสัมประสิทธิ์ในแต่ละข้อ และ $r$ คือเวกเตอร์ของค่าที่กำหนด ค่าสถิติ Wald คือ
#
# $$ W = (R\hat\beta - r)'\left[R\,\widehat{\mathrm{Var}}(\hat\beta)\,R'\right]^{-1}(R\hat\beta - r) \sim \chi^2(q) $$
#
# การทดสอบข้ามสมการต้องใช้ความแปรปรวนร่วมระหว่าง $\hat\beta_1$ และ $\hat\beta_2$ ซึ่ง SUR ให้ค่าโดยตรง การเปรียบเทียบสัมประสิทธิ์จาก OLS รายสมการโดยถือว่าเป็นอิสระต่อกันจึงไม่ถูกต้องเมื่อ $\sigma_{12} \neq 0$
#
# **ข้อสมมติ** การแจกแจง $\chi^2$ ใช้ได้โดยประมาณเมื่อขนาดตัวอย่างใหญ่ และอาศัยข้อสมมติของความแปรปรวนที่ใช้ในการประมาณค่า SUR
#
# | Stata | Python |
# |---|---|
# | `test age age2` | `wald(...)` กับข้อจำกัด 4 ข้อ |
# | `test [ldrugexp]age [ldrugexp]age2` | `wald(...)` กับข้อจำกัด 2 ข้อ |
# | `test [ldrugexp]private = [ltotothr]private` | `wald(...)` กับผลต่างของสัมประสิทธิ์ 2 ตัว |
#
# **วิธีอ่านผล** ตัวเลขในวงเล็บของ chi2 คือจำนวนข้อจำกัด p-value ที่ต่ำหมายถึงข้อมูลขัดแย้งกับข้อจำกัดที่กำหนด

# %%
tests = {
    "age = age2 = 0 in both equations": [{"ldrugexp_age": 1}, {"ltotothr_age": 1}, {"ldrugexp_age2": 1}, {"ltotothr_age2": 1}],
    "age = age2 = 0 in ldrugexp": [{"ldrugexp_age": 1}, {"ldrugexp_age2": 1}],
    "private equal across equations": [{"ldrugexp_private": 1, "ltotothr_private": -1}],
}
print("Wald tests after SUR")
for label, restrictions in tests.items():
    chi2, dof, p = wald(sur_res.params, sur_res.cov, restrictions)
    print(f"  {label:<34} chi2({dof}) = {chi2:6.2f}, p = {p:.4f}")

# %% [markdown]
# **การตีความผล** การทดสอบแรกให้ $\chi^2(4)$ เท่ากับ 16.55 และ p-value เท่ากับ 0.0024 จึงปฏิเสธที่ระดับนัยสำคัญร้อยละ 1 ว่าสัมประสิทธิ์ของอายุและอายุยกกำลังสองเท่ากับ 0 พร้อมกันในทั้ง 2 สมการ การทดสอบเฉพาะสมการค่ายาให้ $\chi^2(2)$ เท่ากับ 10.98 และ p-value เท่ากับ 0.0041 จึงได้ข้อสรุปเดียวกันสำหรับสมการค่ายา การทดสอบที่ 3 ให้ $\chi^2(1)$ เท่ากับ 8.35 และ p-value เท่ากับ 0.0038 จึงปฏิเสธสมมติฐานว่าสัมประสิทธิ์ของประกันเอกชนเท่ากันใน 2 สมการอย่างมีนัยสำคัญทางสถิติที่ระดับร้อยละ 1
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** คำสั่ง `test age age2` หลัง `sureg` ทดสอบทุกสมการพร้อมกัน หากต้องการทดสอบสมการเดียว ต้องระบุชื่อสมการ นอกจากนี้ การที่สัมประสิทธิ์ตัวหนึ่งมีนัยสำคัญและอีกตัวหนึ่งไม่มีนัยสำคัญ มิได้แสดงว่าสัมประสิทธิ์ 2 ตัวต่างกัน ข้อสรุปดังกล่าวต้องมาจากการทดสอบผลต่างโดยตรง

# %% [markdown]
# ### 7.2 การประมาณค่าภายใต้ข้อจำกัด
#
# **แนวคิดและแบบจำลอง** หากทฤษฎีกำหนดให้สัมประสิทธิ์บางตัวเท่ากันข้ามสมการ สามารถใส่ข้อจำกัดดังกล่าวในการประมาณค่าได้
#
# $$ \min_{\beta}\;(y - X\beta)'(\hat\Sigma^{-1} \otimes I_N)(y - X\beta) \quad \text{subject to} \quad R\beta = r $$
#
# **ข้อสมมติ** ข้อจำกัดต้องเป็นจริง หากเป็นจริง ตัวประมาณค่าจะมีความแปรปรวนไม่สูงกว่ากรณีไม่มีข้อจำกัด หากไม่เป็นจริง ตัวประมาณค่าจะเอนเอียง
#
# | Stata | Python |
# |---|---|
# | `constraint 1 [ldrugexp]private = [ltotothr]private` | `model.add_constraints(constraint)` |
# | `sureg (...) (...), constraints(1)` | `model.fit(method="gls", cov_type="unadjusted")` |
#
# **วิธีอ่านผล** สัมประสิทธิ์และ standard error ของ `private` ต้องเท่ากันใน 2 สมการ ตัวแปรอื่นอ่านค่าเช่นเดียวกับ SUR ที่ไม่มีข้อจำกัด

# %%
constraint = pd.DataFrame(0.0, index=["private equal"], columns=sur_res.params.index)
constraint.loc["private equal", "ldrugexp_private"] = 1.0
constraint.loc["private equal", "ltotothr_private"] = -1.0

sur_model_c = SUR(equations)
sur_model_c.add_constraints(constraint)
sur_con = sur_model_c.fit(method="gls", cov_type="unadjusted")
print("SUR subject to [ldrugexp]private = [ltotothr]private")
print_system(sur_con)

# %% [markdown]
# **การตีความผล** สัมประสิทธิ์ร่วมของประกันเอกชนเท่ากับ 0.148 และ standard error เท่ากับ 0.037 ค่านี้อยู่ระหว่างค่าที่ไม่มีข้อจำกัด คือ 0.081 และ 0.269 โดยใกล้กับสมการค่ายามากกว่า เพราะสมการค่ายาประมาณค่าได้แม่นยำกว่า ข้อจำกัดยังกระทบตัวแปรอื่นที่สัมพันธ์กับประกันเอกชน โดยสัมประสิทธิ์ของ `medicaid` เพิ่มจาก 0.107 เป็น 0.147
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** การทดสอบในหัวข้อ 7.1 ปฏิเสธสมมติฐานว่าสัมประสิทธิ์ของประกันเอกชนเท่ากันใน 2 สมการ ตัวอย่างในหัวข้อนี้จึงมีไว้เพื่อแสดงวิธีการ ผลที่ควรรายงานคือ SUR ที่ไม่มีข้อจำกัด ทั้งนี้ standard error ที่ลดลงจากการใส่ข้อจำกัดที่ข้อมูลไม่สนับสนุน มิใช่หลักฐานว่าการประมาณค่าดีขึ้น

# %% [markdown]
# ## 8. ข้อมูลสำรวจ: น้ำหนัก การเกาะกลุ่ม และการแบ่งชั้นภูมิ
#
# ### 8.1 การออกแบบการสำรวจ
#
# การสำรวจระดับประเทศส่วนใหญ่ไม่ได้สุ่มบุคคลแบบง่าย (simple random sampling) แต่ใช้การสุ่มหลายขั้น ซึ่งมีองค์ประกอบ 3 ส่วนที่กระทบการประมาณค่า ส่วนที่ 1 คือ **น้ำหนัก (sampling weight)** ซึ่งเป็นส่วนกลับของความน่าจะเป็นที่บุคคลจะได้รับเลือก พร้อมการปรับอื่นตามการออกแบบ ค่าน้ำหนักบอกจำนวนประชากรที่บุคคลหนึ่งในตัวอย่างเป็นตัวแทน ส่วนที่ 2 คือ **การเกาะกลุ่ม (clustering)** การสำรวจเลือกหน่วยสุ่มขั้นแรก (PSU) ก่อน ซึ่งใน NHANES II คือเคาน์ตีหรือกลุ่มของเคาน์ตีที่อยู่ติดกัน แล้วจึงสุ่มบุคคลภายใน PSU ที่ได้รับเลือก บุคคลใน PSU เดียวกันมักมีลักษณะคล้ายกัน ข้อมูลที่ได้จากบุคคลเพิ่มเติมใน PSU เดิมจึงน้อยกว่าการสุ่มอย่างอิสระ และมักทำให้ความแปรปรวนสูงขึ้น ส่วนที่ 3 คือ **การแบ่งชั้นภูมิ (stratification)** การสุ่มแยกในแต่ละชั้นภูมิทำให้ความแตกต่างระหว่างชั้นภูมิ ไม่เป็นส่วนหนึ่งของความคลาดเคลื่อนจากการสุ่ม และมักทำให้ความแปรปรวนลดลง
#
# | Stata | Python |
# |---|---|
# | `keep if age >= 21 & age <= 65` | `nhanes["age"].between(21, 65)` |
# | `svyset psu [pweight=finalwgt], strata(strata)` | ส่ง `finalwgt`, `strata` และ `psu` ให้ฟังก์ชันในหัวข้อ 8.2 |
# | `svydescribe` | `groupby(["strata", "psu"]).size()` |

# %%
nhanes = pd.read_excel(data_path("Chap3_nhanes2.xlsx"))
adult = nhanes.loc[nhanes["age"].between(21, 65), ["sampl", "hgb", "age", "female", "finalwgt", "strata", "psu"]].copy()
print("NHANES II, age 21 to 65")
print(summarize(adult).round(4).to_string())
print(f"\nMissing values: {int(adult.isna().sum().sum())}")
print(f"Sum of the sampling weights (estimated population): {adult['finalwgt'].sum():,.0f}")

per_psu = adult.groupby(["strata", "psu"]).size()
design = per_psu.groupby(level="strata").agg(["count", "sum", "min", "mean", "max"])
design.columns = ["#PSUs", "#Obs", "min", "mean", "max"]
print("\nSurvey design (observations per PSU)")
print(design.to_string())
print(f"Strata = {len(design)}, PSUs = {len(per_psu)}, observations = {len(adult)}, design df = {len(per_psu) - len(design)}")
print(f"Stratum codes 1 to 32 that do not appear: {sorted(set(range(1, 33)) - set(design.index))}")

# %% [markdown]
# น้ำหนักมีค่าตั้งแต่ 2,079 ถึง 79,634 กล่าวคือ บุคคลหนึ่งในตัวอย่างเป็นตัวแทนของประชากรราว 2,000 ถึง 80,000 คน ผลรวมของน้ำหนักเท่ากับ 102,959,526 ซึ่งเป็นค่าประมาณของจำนวนประชากรกลุ่มอายุนี้ กลุ่มที่สุ่มมาในสัดส่วนสูงกว่าสัดส่วนจริง (oversampled) มีน้ำหนักต่ำเมื่อเทียบกับกลุ่มอื่น เพราะบุคคลหนึ่งในกลุ่มนั้นเป็นตัวแทนของประชากรจำนวนน้อยกว่า
#
# รหัสชั้นภูมิมีค่า 1 ถึง 32 แต่ข้อมูลไม่มีรหัส 19 จึงมีชั้นภูมิ 31 ชั้น แต่ละชั้นมี PSU 2 หน่วย รวมเป็น 62 หน่วย องศาอิสระของการออกแบบ (design degrees of freedom) เท่ากับจำนวน PSU ลบด้วยจำนวนชั้นภูมิ คือ 31 แม้มีบุคคลในตัวอย่างถึง 8,136 คน ข้อมูลสำหรับประมาณความแปรปรวนมาจากความแตกต่างระหว่าง PSU เพียง 31 คู่

# %% [markdown]
# ### 8.2 การประมาณค่าเฉลี่ยของประชากร
#
# **แนวคิดและแบบจำลอง** ค่าเฉลี่ยของประชากรประมาณได้ด้วยค่าเฉลี่ยถ่วงน้ำหนัก
#
# $$ \bar y_w = \frac{\sum_i w_iy_i}{\sum_i w_i} $$
#
# ตัวประมาณค่านี้เป็นอัตราส่วนของผลรวม 2 ค่า ความแปรปรวนจึงคำนวณด้วยวิธี Taylor linearization โดยกำหนดค่า linearized ของแต่ละบุคคลเป็น $z_i = w_i(y_i - \bar y_w)/\sum_j w_j$ แล้วรวมเป็นราย PSU ให้ $z_{hc}$ เป็นผลรวมของ PSU ที่ $c$ ในชั้นภูมิ $h$ ซึ่งมี PSU จำนวน $n_h$ หน่วย จะได้
#
# $$ \widehat{\mathrm{Var}}(\bar y_w) = \sum_{h=1}^{H}\frac{n_h}{n_h - 1}\sum_{c=1}^{n_h}(z_{hc} - \bar z_h)^2 $$
#
# สูตรนี้วัดความแตกต่างระหว่าง PSU ภายในชั้นภูมิเดียวกันเท่านั้น ความแตกต่างระหว่างชั้นภูมิจึงไม่เข้ามาในความแปรปรวน
#
# **ข้อสมมติ** PSU ต้องสุ่มอย่างอิสระระหว่างชั้นภูมิ และถือว่าสุ่ม PSU แบบใส่คืน จึงไม่มีการปรับสำหรับประชากรจำกัด (finite population correction) ตามที่ `svyset` กำหนดไว้ในสไลด์บรรยาย แต่ละชั้นภูมิต้องมี PSU อย่างน้อย 2 หน่วย ส่วนภายใน PSU บุคคลมีสหสัมพันธ์กันได้โดยไม่จำกัดรูปแบบ
#
# | Stata | Python |
# |---|---|
# | `mean hgb` | `hgb.mean()` และ `hgb.std(ddof=1) / np.sqrt(N)` |
# | `svy: mean hgb` | `np.average(hgb, weights=w)` และ `between_psu_variance(...)` |
#
# **วิธีอ่านผล** ตารางแสดงค่าเฉลี่ย standard error องศาอิสระ และช่วงความเชื่อมั่นร้อยละ 95 ซึ่งใช้การแจกแจง t ที่มีองศาอิสระตามคอลัมน์ df

# %%
def between_psu_variance(scores, strata, psu):
    """ความแปรปรวนของผลรวม scores จากความแตกต่างระหว่าง PSU ภายในชั้นภูมิเดียวกัน"""
    totals = pd.DataFrame(scores).groupby([np.asarray(strata), np.asarray(psu)]).sum()
    k = totals.shape[1]
    V = np.zeros((k, k))
    for _, block in totals.groupby(level=0):
        z = block.to_numpy()
        n_h = len(z)
        dev = z - z.mean(axis=0)
        V += n_h / (n_h - 1) * dev.T @ dev
    return V


hgb = adult["hgb"].to_numpy()
w = adult["finalwgt"].to_numpy(dtype=float)
design_df = len(per_psu) - len(design)

mean_unw = hgb.mean()
se_unw = hgb.std(ddof=1) / np.sqrt(len(hgb))
mean_svy = np.average(hgb, weights=w)
score_mean = (w * (hgb - mean_svy) / w.sum())[:, None]
se_svy = np.sqrt(between_psu_variance(score_mean, adult["strata"], adult["psu"])[0, 0])

rows = []
for label, m, s, dof in (("No weights, no cluster (mean)", mean_unw, se_unw, len(hgb) - 1),
                         ("Survey design (svy: mean)", mean_svy, se_svy, design_df)):
    half = stats.t.ppf(0.975, dof) * s
    rows.append([label, f"{m:.5f}", f"{s:.7f}", dof, f"{m - half:.5f}", f"{m + half:.5f}"])
print("Mean hemoglobin (g/dL)")
print(pd.DataFrame(rows, columns=["Method", "Mean", "Std. Err.", "df", "95% CI low", "95% CI high"]).to_string(index=False))
print(f"\nRatio of the standard errors: {se_svy / se_unw:.2f}, ratio of the variances: {(se_svy / se_unw) ** 2:.2f}")

# %% [markdown]
# **การตีความผล** ค่าเฉลี่ย hemoglobin ของประชากรอายุ 21 ถึง 65 ปีประมาณได้ 14.297 g/dL และช่วงความเชื่อมั่นร้อยละ 95 อยู่ระหว่าง 14.227 ถึง 14.368 ค่าเฉลี่ยที่ไม่ถ่วงน้ำหนักเท่ากับ 14.286 ซึ่งต่างกันเพียงเล็กน้อย แต่ standard error ต่างกันมาก กล่าวคือ standard error ตามการออกแบบการสำรวจเท่ากับ 0.0345 หรือ 2.25 เท่าของค่าที่ถือว่าเป็นการสุ่มอย่างง่าย ความแปรปรวนจึงมีขนาดราว 5 เท่าของค่าที่ถือว่าเป็นการสุ่มอย่างง่าย การละเลยการออกแบบการสำรวจทำให้ผลดูแม่นยำเกินจริง
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ประการที่หนึ่ง การที่ค่าเฉลี่ย 2 แบบใกล้กันในตัวแปรนี้ มิได้หมายความว่าน้ำหนักไม่มีผลต่อตัวแปรอื่น ประการที่สอง การตัดข้อมูลบางกลุ่มออกก่อนคำนวณความแปรปรวนอาจทำให้จำนวน PSU ผิดไป วิธีที่ปลอดภัยกว่าคือการใช้ตัวเลือก `subpop()` ของ Stata สำหรับกรณีนี้ PSU ทั้ง 62 หน่วยยังอยู่ครบหลังจำกัดช่วงอายุ ผลจึงไม่ต่างกัน

# %% [markdown]
# ### 8.3 การถดถอยกับข้อมูลสำรวจ
#
# **แนวคิดและแบบจำลอง** การถดถอยของ hemoglobin กับอายุและเพศคือ
#
# $$ hgb_i = \beta_0 + \beta_1 age_i + \beta_2 female_i + u_i $$
#
# ตัวประมาณค่าถ่วงน้ำหนักคือ $\hat\beta_w = (X'WX)^{-1}X'Wy$ โดย $W$ คือเมทริกซ์ทแยงมุมของน้ำหนัก $w_i$ ตัวประมาณค่านี้ประมาณสัมประสิทธิ์ที่จะได้หากถดถอยกับประชากรทั้งหมด ความแปรปรวนใช้หลักการเดียวกับหัวข้อ 8.2 โดยเปลี่ยนค่า linearized เป็น score ของแต่ละบุคคล $s_i = w_i\hat u_ix_i$ แล้วรวมเป็นราย PSU ได้เวกเตอร์ $s_{hc}$
#
# $$ \widehat{\mathrm{Var}}(\hat\beta_w) = (X'WX)^{-1}\left[\sum_{h=1}^{H}\frac{n_h}{n_h - 1}\sum_{c=1}^{n_h}(s_{hc} - \bar s_h)(s_{hc} - \bar s_h)'\right](X'WX)^{-1} $$
#
# ส่วนวิธีที่ถ่วงน้ำหนักและใช้ cluster-robust standard error ไม่ใช้ข้อมูลชั้นภูมิ สูตรของวิธีนี้เปลี่ยนพจน์ในวงเล็บเป็นผลรวมของ $s_cs_c'$ จาก PSU ทั้ง $G$ หน่วย และคูณด้วย $\frac{G}{G-1}\cdot\frac{N-1}{N-K}$ ความแตกต่างระหว่างชั้นภูมิจึงนับเป็นความคลาดเคลื่อนจากการสุ่มด้วย
#
# **ข้อสมมติ** เงื่อนไขของการสุ่มเหมือนหัวข้อ 8.2 การตีความ $\hat\beta_w$ เป็นค่าสัมประสิทธิ์ของประชากรไม่ต้องอาศัยแบบจำลองที่ถูกต้องสมบูรณ์ แต่การตีความเชิงสาเหตุต้องอาศัยข้อสมมติเพิ่มเติมว่า ปัจจัยอื่นที่มีผลต่อ hemoglobin และไม่ได้อยู่ในสมการ ไม่มีความสัมพันธ์กับตัวแปรอธิบาย
#
# | วิธี | Stata | Python |
# |---|---|---|
# | (1) ไม่ถ่วงน้ำหนัก | `regress hgb age female` | `sm.OLS(...).fit()` |
# | (2) ถ่วงน้ำหนัก | `regress ... [pweight=finalwgt]` | `sm.WLS(...).fit(cov_type="HC1", use_t=True)` |
# | (3) ถ่วงน้ำหนักและ cluster | `regress ... [pweight=finalwgt], vce(cluster uniqpsu)` | `sm.WLS(...).fit(cov_type="cluster", ..., use_t=True)` |
# | (4) การออกแบบการสำรวจครบถ้วน | `svy: regress hgb age female` | `between_psu_variance(...)` กับ score |
#
# **วิธีอ่านผล** วิธีที่ 2 ถึง 4 ให้สัมประสิทธิ์เท่ากันทุกตัว ความแตกต่างอยู่ที่ standard error และองศาอิสระ ซึ่งเท่ากับ 8,133, 61 และ 31 ตามลำดับ ค่า F ของวิธีที่ 4 คือ Wald test ที่ปรับด้วยองศาอิสระของการออกแบบตามแบบแผนของ `svy:`

# %%
X_nh = sm.add_constant(adult[["age", "female"]]).astype(float)
nh_names = list(X_nh.columns)
Xh = X_nh.to_numpy()

# (1) ไม่ถ่วงน้ำหนักและไม่ปรับการเกาะกลุ่ม
nh_unw = sm.OLS(adult["hgb"], X_nh).fit()

# (2) ถ่วงน้ำหนัก และใช้ robust standard error ที่ถือว่าหน่วยสังเกตเป็นอิสระต่อกัน
nh_wgt = sm.WLS(adult["hgb"], X_nh, weights=adult["finalwgt"]).fit(cov_type="HC1", use_t=True)

# (3) ถ่วงน้ำหนักและปรับการเกาะกลุ่มระดับ PSU โดยไม่ใช้ข้อมูลชั้นภูมิ
adult["uniqpsu"] = 2 * adult["strata"] + adult["psu"]
nh_clu = sm.WLS(adult["hgb"], X_nh, weights=adult["finalwgt"]).fit(
    cov_type="cluster", cov_kwds={"groups": adult["uniqpsu"].to_numpy()}, use_t=True
)
n_psu = adult["uniqpsu"].nunique()

# (4) ความแปรปรวนตามการออกแบบการสำรวจด้วย Taylor linearization
D = np.linalg.inv((Xh.T * w) @ Xh)
beta_svy = D @ (Xh.T @ (w * hgb))
resid_svy = hgb - Xh @ beta_svy
scores = Xh * (w * resid_svy)[:, None]
V_svy = D @ between_psu_variance(scores, adult["strata"], adult["psu"]) @ D
se_reg_svy = np.sqrt(np.diag(V_svy))

# q คือจำนวนสัมประสิทธิ์ความชันที่ทดสอบร่วมกัน
q = len(nh_names) - 1

print("(1) No weights, no cluster (regress hgb age female)")
print(coef_table(nh_unw.params, nh_unw.bse, nh_unw.df_resid, nh_names).to_string())
print(f"F({q}, {int(nh_unw.df_resid)}) = {float(nh_unw.fvalue):.2f}, R-squared = {nh_unw.rsquared:.4f}, Root MSE = {np.sqrt(nh_unw.mse_resid):.4f}")
print("\n(2) Weights, robust, no cluster (regress ... [pweight=finalwgt])")
print(coef_table(nh_wgt.params, nh_wgt.bse, nh_wgt.df_resid, nh_names).to_string())
print(f"\n(3) Weights, clustered on PSU, no strata (regress ... [pweight=finalwgt], vce(cluster uniqpsu)), df = {n_psu - 1}")
print(coef_table(nh_clu.params, nh_clu.bse, n_psu - 1, nh_names).to_string())
# Root MSE ปรับน้ำหนักให้มีค่าเฉลี่ยเท่ากับ 1 ตามแบบแผนของ Stata
rmse_clu = np.sqrt(nh_clu.mse_resid / w.mean())
print(f"F({q}, {n_psu - 1}) = {float(nh_clu.fvalue):.2f}, R-squared = {nh_clu.rsquared:.4f}, Root MSE = {rmse_clu:.4f}")
print(f"\n(4) Full survey design: weights, PSUs and strata (svy: regress hgb age female), df = {design_df}")
print(coef_table(beta_svy, se_reg_svy, design_df, nh_names).to_string())

W_svy = beta_svy[1:] @ np.linalg.solve(V_svy[1:, 1:], beta_svy[1:])
df_svy = design_df - q + 1
F_svy = df_svy * W_svy / (q * design_df)
R2_svy = 1 - (w * resid_svy**2).sum() / (w * (hgb - mean_svy) ** 2).sum()
print(f"F({q}, {df_svy}) = {F_svy:.2f}, p = {stats.f.sf(F_svy, q, df_svy):.4f}, R-squared = {R2_svy:.4f}")

# %%
se_compare = pd.DataFrame(
    {
        "(1) Unweighted": np.asarray(nh_unw.bse),
        "(2) Weighted": np.asarray(nh_wgt.bse),
        "(3) Weighted+cluster": np.asarray(nh_clu.bse),
        "(4) Survey design": se_reg_svy,
    },
    index=nh_names,
)
print("Standard errors under four treatments of the design")
print(se_compare.round(6).to_string())
print("\nt critical values: "
      + ", ".join(f"df {d} = {stats.t.ppf(0.975, d):.3f}" for d in (int(nh_unw.df_resid), n_psu - 1, design_df)))
p_age = [2 * stats.t.sf(abs(b / s), d) for b, s, d in (
    (nh_unw.params["age"], nh_unw.bse["age"], nh_unw.df_resid),
    (nh_wgt.params["age"], nh_wgt.bse["age"], nh_wgt.df_resid),
    (nh_clu.params["age"], nh_clu.bse["age"], n_psu - 1),
    (beta_svy[1], se_reg_svy[1], design_df))]
print("p-value of age: " + ", ".join(f"({i}) {p:.3f}" for i, p in enumerate(p_age, 1)))
print(f"Predicted difference between age 65 and age 21: {44 * beta_svy[1]:.3f} g/dL")

# %% [markdown]
# **การตีความผล** จากวิธีที่ 4 ผู้หญิงมีระดับ hemoglobin ต่ำกว่าผู้ชายที่อายุเท่ากัน 1.70 g/dL และมีนัยสำคัญทางสถิติที่ระดับร้อยละ 1 ส่วนอายุที่เพิ่มขึ้น 1 ปีสัมพันธ์กับ hemoglobin ที่สูงขึ้น 0.0022 g/dL โดยมี p-value เท่ากับ 0.048 แม้มีนัยสำคัญทางสถิติที่ระดับร้อยละ 5 ความแตกต่างระหว่างผู้มีอายุ 65 ปีกับ 21 ปีมีเพียง 0.095 g/dL ซึ่งเล็กมากเมื่อเทียบกับความแตกต่างระหว่างเพศ ค่า F ที่มีองศาอิสระ 2 และ 30 เท่ากับ 2,071.57 จึงปฏิเสธสมมติฐานว่าสัมประสิทธิ์ของอายุและเพศเท่ากับ 0 พร้อมกันที่ระดับนัยสำคัญร้อยละ 1 ส่วนค่า R-squared เท่ากับ 0.374 หมายความว่า อายุและเพศอธิบายความผันแปรของ hemoglobin ได้ราวร้อยละ 37
#
# การเปลี่ยนจากวิธีที่ 1 เป็นวิธีที่ 2 ทำให้ค่าสัมประสิทธิ์เปลี่ยน โดยสัมประสิทธิ์อายุเปลี่ยนจาก 0.0013 เป็น 0.0022 เพราะน้ำหนักปรับองค์ประกอบของตัวอย่างให้ตรงกับประชากร การเปลี่ยนจากวิธีที่ 2 เป็นวิธีที่ 3 ทำให้ standard error สูงขึ้นทุกตัว เพราะคำนึงถึงสหสัมพันธ์ของบุคคลใน PSU เดียวกัน การเปลี่ยนจากวิธีที่ 3 เป็นวิธีที่ 4 ทำให้ standard error ของ `female` ลดจาก 0.0318 เหลือ 0.0261 เพราะหักความแตกต่างระหว่างชั้นภูมิออก ส่วนค่าคงที่และอายุลดลงเพียงเล็กน้อย
#
# p-value ของอายุเท่ากับ 0.114, 0.028, 0.056 และ 0.048 ใน 4 วิธีตามลำดับ ข้อสรุปที่ระดับร้อยละ 5 จึงขึ้นกับการจัดการการออกแบบการสำรวจ ผลที่ควรรายงานคือวิธีที่ 4 เพราะใช้ข้อมูลการออกแบบครบทั้ง 3 ส่วน อย่างไรก็ตาม p-value ที่ 0.056 และ 0.048 แสดงหลักฐานในระดับที่แทบไม่ต่างกัน การตีความจึงควรพิจารณาขนาดของสัมประสิทธิ์ และช่วงความเชื่อมั่นประกอบด้วย
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ประการที่หนึ่ง วิธีที่ 3 ไม่เทียบเท่ากับ `svy: regress` เพราะไม่ใช้ข้อมูลชั้นภูมิ แต่เป็นทางเลือกที่ใช้ได้เมื่อข้อมูลไม่มีรหัสชั้นภูมิ และมักให้ standard error สูงกว่า ประการที่สอง รหัส `psu` มีค่า 1 และ 2 ซ้ำกันทุกชั้นภูมิ จึงต้องสร้างรหัส `uniqpsu` ก่อน หากใช้ `psu` โดยตรงจะได้กลุ่มเพียง 2 กลุ่ม ประการที่สาม น้ำหนักการสุ่มตัวอย่าง (pweight) มีความหมายต่างจากน้ำหนักในหัวข้อที่ 4 ซึ่งเป็นส่วนกลับของความแปรปรวน การใช้ standard error แบบ default ของ WLS กับน้ำหนักการสุ่มตัวอย่างจึงไม่ถูกต้อง ประการที่สี่ หากไม่มีรหัส PSU ในข้อมูลที่เผยแพร่ อาจใช้กลุ่มที่ใหญ่กว่าและครอบคลุม PSU เช่น ภูมิภาคหรือรัฐ แทนได้ หากมีจำนวนกลุ่มมากพอ

# %% [markdown]
# ## สรุปท้ายบท
#
# บทนี้แสดงว่า การอนุมานจากแบบจำลองถดถอยเชิงเส้น ขึ้นกับข้อสมมติเกี่ยวกับความแปรปรวนของค่าคลาดเคลื่อน เมื่อความแปรปรวนไม่คงที่ OLS ยังคงมีความคงเส้นคงวาภายใต้ $E[u \mid X] = 0$ แต่ standard error แบบ default โดยทั่วไปไม่ถูกต้อง การใช้ robust standard error แก้ปัญหาการอนุมาน ส่วน FGLS และ WLS เพิ่มประสิทธิภาพเมื่อแบบจำลองความแปรปรวนใกล้เคียงความจริง การใช้ WLS ควบคู่กับ robust standard error จึงอาจเพิ่มประสิทธิภาพได้ โดยการอนุมานไม่ต้องพึ่งพาความถูกต้องของแบบจำลองความแปรปรวน
#
# ในระบบสมการ SUR ใช้สหสัมพันธ์ของค่าคลาดเคลื่อนข้ามสมการเพื่อเพิ่มประสิทธิภาพ และให้ความแปรปรวนร่วมสำหรับทดสอบข้อจำกัดข้ามสมการ ในกรณีค่าใช้จ่ายด้านสุขภาพ สหสัมพันธ์เท่ากับ 0.174 ประสิทธิภาพที่เพิ่มขึ้นจึงมีไม่มาก ประโยชน์หลักอยู่ที่การทดสอบ ซึ่งพบว่าความสัมพันธ์ของประกันเอกชนกับค่าใช้จ่าย 2 ประเภทมีขนาดต่างกัน
#
# สำหรับข้อมูลสำรวจ น้ำหนักมีผลต่อค่าประมาณ ส่วน PSU และชั้นภูมิมีผลต่อ standard error และองศาอิสระ การวิเคราะห์ที่ใช้เพียงน้ำหนัก หรือใช้เพียงการปรับ cluster ไม่เทียบเท่ากับการใช้ข้อมูลการออกแบบการสำรวจครบทุกส่วน

# %% [markdown]
# ## แบบฝึกหัดท้ายบท
#
# 1. เปลี่ยนค่า `SEED` ในหัวข้อ 2.1 เป็นค่าอื่น 3 ค่า แล้วบันทึกค่าประมาณและ standard error ของสัมประสิทธิ์ $x_2$ จาก OLS และ WLS อธิบายผลที่ได้โดยเทียบกับคอลัมน์ SD ในหัวข้อที่ 5
# 2. ประมาณค่า FGLS โดยใช้ฟังก์ชันความแปรปรวนที่ไม่ตรงกับกระบวนการสร้างข้อมูล กล่าวคือ ให้ความแปรปรวนขึ้นกับ $x_3$ แทน $x_2$ จากนั้นเปรียบเทียบ standard error แบบ default และแบบ robust แล้วอภิปรายว่าผลสอดคล้องกับทฤษฎีในหัวข้อที่ 1 อย่างไร
# 3. เพิ่มตัวแปร `female` และ `income` จาก `Chap3_surdata.xlsx` ในสมการของ SUR ทั้ง 2 สมการ โดยเพิ่มชื่อตัวแปรในรายการ `sur_vars` ก่อน จากนั้นทดสอบว่าสัมประสิทธิ์ของ `totchr` เท่ากันใน 2 สมการหรือไม่ และอธิบายเหตุผลที่ต้องใช้ความแปรปรวนร่วมข้ามสมการ
# 4. ใช้ข้อมูล NHANES II โดยเพิ่ม `bpsystol` ในรายการคอลัมน์ของ `adult` ก่อน แล้วประมาณค่าเฉลี่ยของความดันโลหิต `bpsystol` และ standard error ทั้งแบบไม่คำนึงถึงการออกแบบการสำรวจและแบบ Taylor linearization แล้วเปรียบเทียบอัตราส่วนความแปรปรวนกับกรณีของ `hgb`
# 5. เพิ่มตัวแปร `black` และ `orace` ในรายการคอลัมน์ของ `adult` และในสมการถดถอยของ `hgb` ประมาณค่าทั้ง 4 วิธีในหัวข้อ 8.3 และอธิบายว่า ความแตกต่างระหว่างสัมประสิทธิ์แบบถ่วงน้ำหนักและไม่ถ่วงน้ำหนัก เปลี่ยนแปลงอย่างไรเมื่อเพิ่มตัวแปรดังกล่าว

# %% [markdown]
# ## เอกสารอ้างอิง
#
# Cameron, A. C., & Trivedi, P. K. (2009). *Microeconometrics using Stata*. Stata Press.
