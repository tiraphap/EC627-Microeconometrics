# MIT License
# Copyright (c) 2026 Tiraphap Fakthong
# See LICENSE file for full license text.

# %% [markdown]
# # บทที่ 7 การออกแบบความไม่ต่อเนื่องของการถดถอย (Chapter 7: Regression Discontinuity Designs (RDD))
#
# **EC627 เศรษฐมิติจุลภาค (Microeconometrics)** · รศ.ดร.ถิรภาพ ฟักทอง · คณะเศรษฐศาสตร์ มหาวิทยาลัยธรรมศาสตร์
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap7_RD.ipynb)

# %% [markdown]
# ## วัตถุประสงค์ของบท
#
# เมื่อจบบทนี้ ผู้เรียนสามารถอธิบายได้ว่า การออกแบบความไม่ต่อเนื่องของการถดถอย (regression discontinuity design: RDD) ระบุผลเชิงสาเหตุได้ภายใต้ข้อสมมติใด และผลที่ประมาณได้ใช้กับหน่วยสังเกตกลุ่มใด นอกจากนี้ ผู้เรียนสามารถสร้าง RD plot ประมาณผลด้วย local linear regression และคำสั่ง `rdrobust` เลือก bandwidth ด้วยเกณฑ์ทางสถิติ และอ่านช่วงความเชื่อมั่นแบบ robust bias-corrected ได้ ในขั้นสุดท้าย ผู้เรียนสามารถประเมินความน่าเชื่อถือของการออกแบบด้วยการทดสอบความหนาแน่นของตัวแปรกำหนดสิทธิ (running variable) ความสมดุลของตัวแปรก่อนการแทรกแซง (pre-treatment covariates) ผลลัพธ์หลอก (placebo outcome) จุดตัดหลอก (placebo cutoff) และการตัดหน่วยสังเกตที่อยู่ชิดจุดตัด (cutoff) ออก ซึ่งเรียกว่า donut hole

# %% [markdown]
# ## ข้อมูลและแหล่งอ้างอิงหลัก
#
# บทนี้ใช้ข้อมูลของ Ludwig and Miller (2007) ซึ่งศึกษาผลของโครงการ Head Start ต่อการตายของเด็กในสหรัฐอเมริกา Head Start เป็นโครงการพัฒนาเด็กก่อนวัยเรียนที่ให้ทั้งการศึกษาและบริการสุขภาพแก่เด็กจากครัวเรือนยากจน ใน ค.ศ. 1965 สำนักงาน Office of Economic Opportunity (OEO) ให้ความช่วยเหลือในการเขียนข้อเสนอขอทุน (grant-writing assistance) แก่เคาน์ตีที่ยากจนที่สุด 300 แห่ง โดยเรียงลำดับตามอัตราความยากจน ค.ศ. 1960 เคาน์ตีลำดับที่ 300 มีอัตราความยากจนร้อยละ 59.1984 ค่านี้จึงเป็นจุดตัด (cutoff) ของการได้รับความช่วยเหลือ
#
# หน่วยสังเกตคือเคาน์ตี ตัวแปรหลักมีดังนี้
#
# | ตัวแปร | ความหมาย | ชนิด |
# |---|---|---|
# | `povrate60` | อัตราความยากจนของเคาน์ตี ค.ศ. 1960 (ร้อยละ) ใช้เป็นตัวแปรกำหนดสิทธิ (running variable หรือ score) | ต่อเนื่อง |
# | `mort_age59_related_postHS` | อัตราการตายต่อปีของเด็กอายุ 5 ถึง 9 ปี ต่อเด็กในกลุ่มอายุเดียวกัน 100,000 คน จากกลุ่มสาเหตุที่บริการสุขภาพของ Head Start อาจช่วยป้องกันได้ ช่วง ค.ศ. 1973 ถึง 1983 ใช้เป็นตัวแปรผลลัพธ์ | ต่อเนื่อง ไม่ติดลบ |
# | `mort_age25plus_related_postHS` | อัตราการตายของผู้มีอายุ 25 ปีขึ้นไป จากสาเหตุกลุ่มเดียวกันและช่วงเวลาเดียวกัน ใช้เป็น placebo outcome | ต่อเนื่อง ไม่ติดลบ |
# | `mort_age25plus_injuries_postHS` | อัตราการตายของผู้มีอายุ 25 ปีขึ้นไป จากการบาดเจ็บ ใช้เป็น placebo outcome | ต่อเนื่อง ไม่ติดลบ |
# | `census1960_*` | ลักษณะของเคาน์ตีจากสำมะโนประชากร ค.ศ. 1960 รวมตัวแปร 9 ตัว ได้แก่ จำนวนประชากรรวมและรายกลุ่มอายุ การศึกษา สัดส่วนประชากรเมือง และสัดส่วนประชากรผิวดำ ตัวแปรสัดส่วนมีหน่วยเป็นร้อยละ ยกเว้น `census1960_pctsch534` ซึ่งมีค่าระหว่าง 0 ถึง 1 | ต่อเนื่อง |
#
# ตัวแปรที่สร้างขึ้นใน notebook คือ `R` ซึ่งเท่ากับอัตราความยากจนลบด้วยจุดตัด และ `T` ซึ่งมีค่าเป็น 1 เมื่อเคาน์ตีมีอัตราความยากจนตั้งแต่จุดตัดขึ้นไป
#
# คำอธิบายตัวแปร (variable label) ของ `census1960_pcturban` และ `census1960_pctblack` ในไฟล์ `Chap 7 headstart.dta` ระบุว่า Census 1990 ซึ่งไม่ตรงกับชื่อตัวแปร บทนี้ใช้ตัวแปรทั้ง 2 ตามชื่อ คือเป็นข้อมูลสำมะโนประชากร ค.ศ. 1960 ตาม do-file ต้นฉบับ
#
# เนื้อหาเชิงทฤษฎีเรียบเรียงตาม Angrist and Pischke (2009) บทที่ 6 และเอกสารคำสอนบทที่ 7 ซึ่งสรุปแนวปฏิบัติจาก Cattaneo, Keele, and Titiunik (2023) ส่วนรายการวิเคราะห์และตัวเลือกของคำสั่งอ้างอิงจาก do-file ของ Cattaneo and Titiunik (2021)

# %% [markdown]
# ## ขอบเขตของ notebook
#
# notebook นี้ครอบคลุมการวิเคราะห์ตามกรอบ continuity-based และกรอบ local randomization รวมทั้งการทดสอบความน่าเชื่อถือของ sharp RD ที่กล่าวถึงในเอกสารคำสอน การประมาณค่าตามกรอบแรกใช้แพ็กเกจ `rdrobust` ของ Python ส่วนกรอบที่ 2 เขียนการทดสอบแบบสุ่มสลับ (permutation test) โดยตรงแทนคำสั่ง `rdrandinf` และ `rdwinselect` ของ Stata การวิเคราะห์จึงไม่ครอบคลุมตัวเลือกย่อยของคำสั่งทั้ง 2 เช่น การปรับผลลัพธ์ด้วยพหุนามภายใน window และไม่ได้แสดงกราฟทุกรูปแบบของ do-file เช่น `rdplot` ที่กำหนด `nbins(1000)` การทดสอบความหนาแน่นใช้แพ็กเกจ `rddensity` ซึ่งเซลล์ในหัวข้อ 10.1 ติดตั้งให้โดยอัตโนมัติ หากติดตั้งไม่สำเร็จ เซลล์จะข้ามการทดสอบนี้ สำหรับ fuzzy RD ข้อมูลชุดนี้ไม่มีตัวแปรการได้รับทุน Head Start จริง notebook จึงอธิบายเฉพาะแนวคิด และไม่ได้ทดสอบตัวแปรเครื่องมือที่อ่อน (weak IV test)

# %% [markdown]
# ## วิธีใช้งานบน Google Colab
#
# ให้รันเซลล์ตามลำดับจากบนลงล่าง โดยเลือกเมนู Runtime แล้วเลือก Run all หรือกด Shift และ Enter ทีละเซลล์ เซลล์แรกตรวจว่ามีแพ็กเกจ `openpyxl` และ `rdrobust` หรือไม่ และติดตั้งเฉพาะแพ็กเกจที่ยังไม่มี ส่วนแพ็กเกจ `rddensity` ติดตั้งในหัวข้อ 10.1 เมื่อรันเซลล์อ่านข้อมูลในหัวข้อที่ 1 ไฟล์ข้อมูลจะดาวน์โหลดจาก repository ของวิชาโดยอัตโนมัติ หากดาวน์โหลดไม่สำเร็จ ให้อัปโหลดไฟล์ `Chap7_headstart.xlsx` ผ่านแถบ Files ทางซ้ายของ Colab แล้วรันเซลล์อ่านข้อมูลอีกครั้ง

# %%
import importlib.util
import subprocess
import sys

# ติดตั้งแพ็กเกจที่ Google Colab ยังไม่มีให้ หากมีอยู่แล้วจะข้ามขั้นตอนนี้
for _pkg in ["openpyxl", "rdrobust"]:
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

# %% [markdown]
# ## 1. การเตรียมข้อมูล
#
# การเตรียมข้อมูลของ RDD มีประเด็นสำคัญอยู่ที่ตัวแปรกำหนดสิทธิ เนื่องจากสถานะการได้รับการแทรกแซงคำนวณจากตัวแปรนี้โดยตรง เคาน์ตีที่ไม่มีข้อมูลอัตราความยากจนจึงระบุสถานะไม่ได้ และต้องตัดออกก่อนสร้างตัวแปร `T`
#
# | ขั้นตอน | Stata | Python |
# |---|---|---|
# | เปิดข้อมูล | `use "Chap 7 headstart.dta", clear` | `pd.read_excel(...)` |
# | ตัวแปรกำหนดสิทธิที่ปรับจุดตัดเป็นศูนย์ | `gen R = povrate60 - 59.1984` | `df["R"] = df[X] - C` |
# | สถานะการได้รับความช่วยเหลือ | `gen T = (povrate60 >= 59.1984) if !missing(povrate60)` | `df["T"] = (df["R"] >= 0).astype(int)` หลังตัดค่าว่าง |
#
# โปรแกรมทั้ง 2 จัดการค่าว่างต่างกัน กล่าวคือ Stata ถือว่าค่าว่างมีค่ามากกว่าตัวเลขทุกจำนวน คำสั่ง `gen T = (X >= C)` ที่ไม่มีเงื่อนไข `if !missing(X)` จึงกำหนดให้เคาน์ตีที่ไม่มีข้อมูลเป็นกลุ่มที่ได้รับการแทรกแซง ส่วน Python ให้ผลการเปรียบเทียบกับค่าว่างเป็นเท็จ เคาน์ตีดังกล่าวจึงกลายเป็นกลุ่มควบคุม ผลทั้ง 2 แบบไม่ตรงกับความเป็นจริง

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from rdrobust import rdbwselect, rdplot, rdrobust
from scipy import stats

Y = "mort_age59_related_postHS"  # ตัวแปรผลลัพธ์
X = "povrate60"  # ตัวแปรกำหนดสิทธิ
C = 59.1984  # จุดตัด
Z = [
    "census1960_pop", "census1960_pctsch1417", "census1960_pctsch534",
    "census1960_pctsch25plus", "census1960_pop1417", "census1960_pop534",
    "census1960_pop25plus", "census1960_pcturban", "census1960_pctblack",
]
PLACEBO = ["mort_age25plus_related_postHS", "mort_age25plus_injuries_postHS"]
BLUE, ORANGE = "#2F5D8A", "#C8641B"

raw = pd.read_excel(data_path("Chap7_headstart.xlsx"))

# ตัดเคาน์ตีที่ไม่มีค่าตัวแปรกำหนดสิทธิ แล้วจึงสร้าง R และ T
df = raw.dropna(subset=[X]).copy()
df["R"] = df[X] - C
df["T"] = (df["R"] >= 0).astype(int)

# ตัวอย่างสำหรับตัวแปรผลลัพธ์หลัก
main = df.dropna(subset=[Y]).copy()

print(f"Rows in file:                          {len(raw)}")
print(f"Missing running variable (excluded):   {raw[X].isna().sum()}")
print(f"Counties with a running variable:      {len(df)}")
print(f"  below the cutoff (T = 0):            {(df['T'] == 0).sum()}")
print(f"  at or above the cutoff (T = 1):      {(df['T'] == 1).sum()}")
print(f"Counties with outcome observed:        {len(main)}"
      f"  (T = 0: {(main['T'] == 0).sum()}, T = 1: {(main['T'] == 1).sum()})")

summary = df[[Y, X] + PLACEBO + Z].describe().T[["count", "mean", "std", "min", "max"]]
print("\nSummary statistics")
print(summary.round(3).to_string())
print(f"\nShare of counties with a zero outcome: {100 * (main[Y] == 0).mean():.1f}%")

# %% [markdown]
# ผลข้างต้นแสดงว่า ไฟล์มีเคาน์ตีที่ไม่มีค่า `povrate60` จำนวน 5 แถว เมื่อตัดออกแล้วเหลือเคาน์ตี 2,804 แห่ง ในจำนวนนี้ 300 แห่งมีอัตราความยากจนตั้งแต่จุดตัดขึ้นไป ซึ่งตรงกับจำนวนเคาน์ตีที่ OEO ให้ความช่วยเหลือ ตัวแปรผลลัพธ์มีข้อมูลครบ 2,783 แห่ง แบ่งเป็นฝั่งต่ำกว่าจุดตัด 2,489 แห่ง และฝั่งตั้งแต่จุดตัดขึ้นไป 294 แห่ง
#
# อัตราการตายของเด็กเฉลี่ยอยู่ที่ 2.254 รายต่อเด็กในกลุ่มอายุเดียวกัน 100,000 คนต่อปี เคาน์ตีร้อยละ 62.7 มีค่าเป็นศูนย์ ขณะที่ค่าสูงสุดอยู่ที่ 136.054 ค่าที่สูงเช่นนี้มักเกิดในเคาน์ตีที่มีเด็กจำนวนน้อย เนื่องจากการตายเพียง 1 รายทำให้อัตราเปลี่ยนแปลงมาก ตัวแปรผลลัพธ์จึงมีความแปรปรวนสูง และส่งผลให้ standard error ของการประมาณในหัวข้อต่อไปมีขนาดใหญ่เมื่อเทียบกับผลที่ประมาณได้

# %% [markdown]
# ## 2. กรอบแนวคิดของ RDD
#
# ### 2.1 แนวคิดและพารามิเตอร์
#
# RDD ใช้ประโยชน์จากกติกาที่กำหนดสถานะการได้รับการแทรกแซงด้วยจุดตัดและค่าของตัวแปรกำหนดสิทธิ ซึ่งบทนี้เรียกว่าคะแนน (score) หากหน่วยสังเกตไม่สามารถปรับคะแนนของตนได้อย่างแม่นยำ หน่วยสังเกตที่มีคะแนนต่ำกว่าจุดตัดเล็กน้อยกับหน่วยสังเกตที่มีคะแนนสูงกว่าจุดตัดเล็กน้อยควรมีลักษณะใกล้เคียงกัน แต่ได้รับการแทรกแซงต่างกัน ความแตกต่างของผลลัพธ์ที่จุดตัดจึงสะท้อนผลของการแทรกแซงได้ภายใต้ข้อสมมติที่กล่าวถึงในหัวข้อ 2.2
#
# ให้ $X_i$ เป็นตัวแปรกำหนดสิทธิ $c$ เป็นจุดตัด และ $Y_i(1), Y_i(0)$ เป็นผลลัพธ์ศักยภาพ (potential outcomes) เมื่อได้รับและไม่ได้รับการแทรกแซง ในกรณี sharp RD สถานะการแทรกแซงขึ้นอยู่กับคะแนนเพียงอย่างเดียว
#
# $$T_i = \mathbf{1}(X_i \ge c)$$
#
# พารามิเตอร์ที่สนใจคือผลเฉลี่ยของการแทรกแซงที่จุดตัด
#
# $$\tau_{SRD} = E[Y_i(1) - Y_i(0) \mid X_i = c] = \lim_{x \downarrow c} E[Y_i \mid X_i = x] - \lim_{x \uparrow c} E[Y_i \mid X_i = x]$$
#
# ในกรณี fuzzy RD การข้ามจุดตัดเปลี่ยนเพียงความน่าจะเป็นที่จะได้รับการแทรกแซง ให้ $D_i$ เป็นการได้รับการแทรกแซงจริง พารามิเตอร์คืออัตราส่วนระหว่างการเปลี่ยนแปลงของผลลัพธ์เฉลี่ยกับการเปลี่ยนแปลงของความน่าจะเป็นที่จะได้รับการแทรกแซง ณ จุดตัด
#
# $$\tau_{FRD} = \frac{\lim_{x \downarrow c} E[Y_i \mid X_i = x] - \lim_{x \uparrow c} E[Y_i \mid X_i = x]}{\lim_{x \downarrow c} E[D_i \mid X_i = x] - \lim_{x \uparrow c} E[D_i \mid X_i = x]}$$
#
# Angrist and Pischke (2009) ชี้ว่า fuzzy RD มีโครงสร้างเดียวกับตัวแปรเครื่องมือ (instrumental variable) โดยการข้ามจุดตัดทำหน้าที่เป็นตัวแปรเครื่องมือของการได้รับการแทรกแซง ประเด็นเรื่องตัวแปรเครื่องมือที่อ่อน (weak instrument) จึงเกิดขึ้นได้เช่นเดียวกัน การตีความ $\tau_{FRD}$ เป็นผลเฉลี่ยของหน่วยสังเกตที่เปลี่ยนสถานะเมื่อข้ามจุดตัด (compliers) ต้องอาศัยข้อสมมติเพิ่มเติมว่า การข้ามจุดตัดมีผลต่อผลลัพธ์ผ่านการแทรกแซงเท่านั้น (exclusion restriction) และไม่ทำให้หน่วยสังเกตใดเปลี่ยนสถานะไปในทิศทางตรงกันข้าม (monotonicity)
#
# ### 2.2 ข้อสมมติ
#
# กรอบ continuity-based อาศัยข้อสมมติว่า $E[Y_i(1) \mid X_i = x]$ และ $E[Y_i(0) \mid X_i = x]$ ต่อเนื่องที่ $x = c$ ข้อสมมตินี้มีความหมายว่า หากไม่มีการแทรกแซง ผลลัพธ์เฉลี่ยจะไม่เปลี่ยนแปลงอย่างฉับพลันที่จุดตัด ผลลัพธ์เฉลี่ยของฝั่งหนึ่งจึงใช้ประมาณผลลัพธ์ศักยภาพของอีกฝั่งหนึ่งที่จุดตัดได้ ข้อสมมติดังกล่าวอาจไม่เป็นจริงในกรณีที่หน่วยสังเกตปรับคะแนนของตนเพื่อให้ผ่านจุดตัด หรือมีนโยบายอื่นที่ใช้จุดตัดเดียวกัน
#
# กรอบ local randomization อาศัยข้อสมมติที่เข้มกว่า กล่าวคือ ภายใน window แคบ ๆ รอบจุดตัด สถานะการแทรกแซงเสมือนได้มาจากการสุ่ม และคะแนนไม่มีผลต่อผลลัพธ์โดยตรงภายใน window นั้น หัวข้อที่ 8 นำเสนอกรอบนี้
#
# ### 2.3 การแทรกแซงในกรณี Head Start
#
# การแทรกแซงในงานของ Ludwig and Miller (2007) คือความช่วยเหลือในการเขียนข้อเสนอขอทุน ไม่ใช่การได้รับเงินทุนหรือการเข้าร่วม Head Start ของเด็กโดยตรง ผู้แต่งอ้างหลักฐานว่า เคาน์ตีในกลุ่ม 300 แห่งได้รับทุน Head Start ร้อยละ 80 เทียบกับร้อยละ 43 ของเคาน์ตีทั้งประเทศ และพบว่าอัตราการเข้าร่วมและเงินทุนต่อเด็กในเคาน์ตีที่อยู่เหนือจุดตัดสูงกว่าฝั่งที่อยู่ใต้จุดตัดราวร้อยละ 50 ถึง 100
#
# การวิเคราะห์ในบทนี้จึงเป็น sharp RD ของความช่วยเหลือในการเขียนข้อเสนอขอทุน และผู้แต่งอธิบายว่าผลที่ประมาณได้มีลักษณะใกล้เคียงผลแบบ intent-to-treat (ITT) การแปลผลเป็นผลของเงินทุน Head Start ต้องอาศัยข้อสมมติเพิ่มเติมว่าความช่วยเหลือดังกล่าวส่งผลต่อการตายของเด็กผ่าน Head Start เท่านั้น

# %% [markdown]
# ## 3. ผลต่างค่าเฉลี่ยอย่างง่าย
#
# ผลต่างค่าเฉลี่ยระหว่างเคาน์ตี 2 กลุ่มเป็นจุดเริ่มต้นที่แสดงให้เห็นว่าเหตุใดจึงต้องใช้ RDD การทดสอบ t เปรียบเทียบค่าเฉลี่ยของผลลัพธ์โดยไม่คำนึงถึงตัวแปรกำหนดสิทธิ
#
# $$\hat{\Delta} = \bar{Y}_{T=1} - \bar{Y}_{T=0}$$
#
# การแปลผลต่างนี้เป็นผลเชิงสาเหตุต้องอาศัยข้อสมมติว่าเคาน์ตีทั้ง 2 กลุ่มมีผลลัพธ์ศักยภาพเฉลี่ยเท่ากัน ข้อสมมตินี้ไม่น่าเป็นจริง เนื่องจากเคาน์ตีเหนือจุดตัดยากจนกว่าโดยนิยาม และความยากจนสัมพันธ์กับสุขภาพของเด็ก
#
# | Stata | Python | ผลที่ใช้ |
# |---|---|---|
# | `ttest Y, by(T)` | `stats.ttest_ind(y1, y0)` | ค่าสถิติ t ภายใต้ข้อสมมติว่าความแปรปรวนของ 2 กลุ่มเท่ากัน |
#
# คำสั่ง `ttest` ของ Stata รายงานผลต่างเป็นกลุ่ม 0 ลบกลุ่ม 1 เครื่องหมายจึงตรงข้ามกับผลต่างที่พิมพ์ด้านล่าง

# %%
y1 = main.loc[main["T"] == 1, Y]
y0 = main.loc[main["T"] == 0, Y]
t_stat, p_val = stats.ttest_ind(y1, y0)

print(f"Mean, at or above cutoff (n = {len(y1)}):   {y1.mean():.4f}")
print(f"Mean, below cutoff       (n = {len(y0)}):  {y0.mean():.4f}")
print(f"Difference:   {y1.mean() - y0.mean():.4f}")
print(f"t statistic:  {t_stat:.4f}")
print(f"p-value:      {p_val:.4f}")

# %% [markdown]
# ค่าเฉลี่ยของอัตราการตายในเคาน์ตีที่อยู่เหนือจุดตัดเท่ากับ 2.4216 ส่วนเคาน์ตีที่อยู่ใต้จุดตัดเท่ากับ 2.2339 ผลต่างเท่ากับ 0.1877 รายต่อเด็ก 100,000 คน และมี p-value เท่ากับ 0.5952 จึงปฏิเสธสมมติฐานว่าค่าเฉลี่ยเท่ากันไม่ได้
#
# ผลต่างที่เป็นบวกนี้ไม่ได้แสดงว่าความช่วยเหลือไม่มีผล เนื่องจากกลุ่มใต้จุดตัดรวมเคาน์ตีที่มีอัตราความยากจนเพียงร้อยละ 15 ไว้ด้วย ความแตกต่างด้านฐานะจึงรวมอยู่ในผลต่างนี้ ข้อผิดพลาดที่พบบ่อยคือการนำผลต่างค่าเฉลี่ยทั้งตัวอย่างไปเทียบกับผลของ RDD เสมือนว่าประมาณพารามิเตอร์เดียวกัน

# %% [markdown]
# ## 4. RD plot
#
# ### 4.1 แนวคิดและแบบจำลอง
#
# RD plot แสดงความสัมพันธ์ระหว่างผลลัพธ์กับตัวแปรกำหนดสิทธิ เอกสารคำสอนแนะนำให้เริ่มการวิเคราะห์ด้วยกราฟนี้ กราฟประกอบด้วย 2 ส่วน ส่วนแรกคือค่าเฉลี่ยของผลลัพธ์ภายในแต่ละช่วง (bin) ของตัวแปรกำหนดสิทธิ และส่วนที่ 2 คือเส้นพหุนามที่ประมาณแยกกันในแต่ละฝั่งของจุดตัด
#
# $$\bar{Y}_j = \frac{1}{N_j} \sum_{i:\, X_i \in B_j} Y_i, \qquad \hat{\mu}_{\pm}(x) = \sum_{k=0}^{p} \hat{\beta}_{\pm,k} (x - c)^k$$
#
# การแบ่ง bin ต้องเริ่มจากจุดตัดออกไปแต่ละฝั่ง หาก bin หนึ่งคร่อมจุดตัด ค่าเฉลี่ยของ bin นั้นจะรวมหน่วยสังเกตที่ได้รับและไม่ได้รับการแทรกแซงไว้ด้วยกัน ภาพที่จุดตัดจึงคลาดเคลื่อน
#
# การตีความช่องว่างที่จุดตัดเป็นผลของการแทรกแซงอาศัยข้อสมมติความต่อเนื่องในหัวข้อ 2.2 นอกจากนี้ ค่าพยากรณ์ที่จุดตัดขึ้นอยู่กับข้อสมมติว่าพหุนามอันดับ $p$ อธิบายความสัมพันธ์ในแต่ละฝั่งได้เหมาะสม ส่วนค่าเฉลี่ยของแต่ละ bin เป็นสถิติพรรณนา จึงไม่ต้องอาศัยข้อสมมติเรื่องรูปแบบของฟังก์ชัน
#
# ### 4.2 การเลือกจำนวน bin
#
# จำนวน bin เป็นตัวกำหนดความเรียบของภาพ คำสั่ง `rdplot` มีเกณฑ์ให้เลือกหลายแบบ เกณฑ์ 2 แบบที่ใช้ในบทนี้แบ่ง bin ให้กว้างเท่ากันภายในแต่ละฝั่ง (evenly spaced) เกณฑ์ `es` เลือกจำนวน bin ที่ทำให้ integrated mean squared error ต่ำที่สุด จึงได้ bin จำนวนน้อยและเห็นรูปทรงของฟังก์ชันโดยรวม ส่วนเกณฑ์ `esmv` เลือกจำนวน bin ที่ทำให้การกระจายของจุดใกล้เคียงกับความแปรปรวนของข้อมูล จึงได้ bin จำนวนมากกว่า
#
# | Stata | Python |
# |---|---|
# | `rdplot Y X, c(59.1984) binselect(esmv)` | `rdplot(y, x, c=C, binselect="esmv", hide=True)` |
# | `rdplot Y X, c(59.1984) p(1)` | `rdplot(y, x, c=C, p=1, hide=True)` |
# | `rdplot Y R if abs(R)<=9, binselect(esmv) kernel(uniform) h(9 9) p(1)` | `rdplot(y, r, binselect="esmv", p=1, h=[9, 9], hide=True)` เฉพาะตัวอย่างที่ค่าสัมบูรณ์ของ `R` ไม่เกิน 9 |
#
# หากไม่ระบุ `p` คำสั่งใช้พหุนามอันดับที่ 4 ตัวเลือก `hide=True` ทำให้ฟังก์ชันคืนค่าเฉลี่ยของ bin (`vars_bins`) และเส้นพหุนาม (`vars_poly`) โดยไม่วาดกราฟ จากนั้นจึงวาดด้วย matplotlib

# %%
def draw_rdplot(ax, res, title, cutoff, xlabel="Poverty rate 1960 (%)", ylabel="Deaths per 100,000"):
    """วาด RD plot จากผลของ rdplot โดยแยกสีตามฝั่งของจุดตัด"""
    bins, poly = res.vars_bins, res.vars_poly
    left = bins["rdplot_max_bin"] <= cutoff + 1e-9
    ax.scatter(bins.loc[left, "rdplot_mean_x"], bins.loc[left, "rdplot_mean_y"], s=16, color=BLUE, alpha=0.8, label="Below cutoff")
    ax.scatter(bins.loc[~left, "rdplot_mean_x"], bins.loc[~left, "rdplot_mean_y"], s=16, color=ORANGE, alpha=0.8, label="At or above cutoff")
    half = len(poly) // 2
    ax.plot(poly["rdplot_x"].iloc[:half], poly["rdplot_y"].iloc[:half], color=BLUE, linewidth=2)
    ax.plot(poly["rdplot_x"].iloc[half:], poly["rdplot_y"].iloc[half:], color=ORANGE, linewidth=2)
    ax.axvline(cutoff, color="0.3", linestyle="--", linewidth=1)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


near9 = main[main["R"].abs() <= 9]
plots = {
    "(a) es bins, 4th-order polynomial": rdplot(main[Y], main[X], c=C, binselect="es", p=4, hide=True),
    "(b) esmv bins, 4th-order polynomial": rdplot(main[Y], main[X], c=C, binselect="esmv", p=4, hide=True),
    "(c) esmv bins, linear fit": rdplot(main[Y], main[X], c=C, binselect="esmv", p=1, hide=True),
    "(d) |R| <= 9, esmv bins, linear fit": rdplot(near9[Y], near9[X], c=C, binselect="esmv", p=1, h=[9, 9], hide=True),
}

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
rows = []
for ax, (name, res) in zip(axes.ravel(), plots.items()):
    draw_rdplot(ax, res, name, C)
    jump = res.coef.iloc[0, 1] - res.coef.iloc[0, 0]
    # จำนวน bin ที่มีขอบอยู่คนละฝั่งของจุดตัด ต้องเท่ากับศูนย์
    b = res.vars_bins
    straddle = ((b["rdplot_min_bin"] < C - 1e-9) & (b["rdplot_max_bin"] > C + 1e-9)).sum()
    rows.append([name, res.J[0], res.J[1], straddle, jump])
axes[0, 0].legend(fontsize=8)
fig.suptitle("RD plots: child mortality (ages 5-9, Head Start-related causes)", fontsize=12)
plt.tight_layout()
plt.show()

print(pd.DataFrame(rows, columns=["plot", "selected_left", "selected_right", "bins_straddling_cutoff", "jump_at_cutoff"]).round(3).to_string(index=False))

# %% [markdown]
# ### 4.3 การอ่านกราฟ
#
# จุดแต่ละจุดคือค่าเฉลี่ยของอัตราการตายใน bin หนึ่ง ๆ เส้นแต่ละเส้นคือค่าพยากรณ์จากพหุนามในฝั่งนั้น ช่องว่างระหว่างปลายเส้น 2 เส้นที่จุดตัดคือผลที่กราฟแสดง ซึ่งตารางด้านบนรายงานในคอลัมน์ `jump_at_cutoff` คอลัมน์ `bins_straddling_cutoff` เท่ากับศูนย์ทุกกรณี จึงไม่มี bin ใดคร่อมจุดตัด
#
# เกณฑ์ `es` เลือก bin 5 ช่วงทางซ้ายและ 6 ช่วงทางขวา ส่วนเกณฑ์ `esmv` เลือก 37 และ 38 ช่วง กราฟทั้ง 4 ภาพแสดงว่าอัตราการตายที่จุดตัดลดลงเมื่อเปลี่ยนจากฝั่งซ้ายไปฝั่งขวา อย่างไรก็ตาม ขนาดของการลดลงขึ้นอยู่กับรูปแบบของพหุนาม โดยเส้นพหุนามอันดับที่ 4 ให้ค่า -3.065 ขณะที่เส้นตรงซึ่งใช้ข้อมูลทั้งฝั่งให้ค่า -1.054 กราฟ (a) และ (b) ให้ค่าเท่ากัน เนื่องจากจำนวน bin มีผลต่อจุดในภาพเท่านั้น ไม่มีผลต่อเส้นพหุนาม ส่วนกราฟ (d) ซึ่งใช้เฉพาะเคาน์ตีที่อยู่ห่างจากจุดตัดไม่เกิน 9 จุดร้อยละ ให้ค่า -1.895 เท่ากับผลของ local linear regression ในหัวข้อที่ 5 ทั้งนี้ จำนวนจุดในภาพอาจน้อยกว่าจำนวน bin ที่เลือก เนื่องจาก bin ที่ไม่มีหน่วยสังเกตไม่มีจุดในภาพ
#
# ### 4.4 ข้อจำกัด
#
# RD plot เป็นเครื่องมือพรรณนา ไม่ใช่การทดสอบสมมติฐาน เส้นพหุนามที่ประมาณจากข้อมูลทั้งฝั่งให้น้ำหนักแก่หน่วยสังเกตที่อยู่ไกลจากจุดตัด และพหุนามอันดับสูงมักแปรปรวนมากบริเวณขอบของข้อมูล ซึ่งในที่นี้คือจุดตัดพอดี เอกสารคำสอนจึงแนะนำให้ประมาณผลเฉพาะบริเวณใกล้จุดตัด ดังที่กราฟ (d) และหัวข้อที่ 5 แสดง

# %% [markdown]
# ## 5. Local linear regression ที่กำหนด bandwidth เอง
#
# ### 5.1 แนวคิดและแบบจำลอง
#
# local linear regression ประมาณเส้นตรงแยกกันในแต่ละฝั่งของจุดตัด โดยใช้เฉพาะหน่วยสังเกตที่อยู่ห่างจากจุดตัดไม่เกิน bandwidth $h$ เมื่อให้น้ำหนักเท่ากันทุกหน่วย (uniform kernel) การประมาณ 2 ฝั่งพร้อมกันเขียนเป็นสมการถดถอยได้ดังนี้
#
# $$Y_i = \alpha + \tau T_i + \beta R_i + \gamma (T_i \times R_i) + \varepsilon_i, \qquad |R_i| \le h, \quad R_i = X_i - c$$
#
# เนื่องจาก $R_i$ มีค่าเป็นศูนย์ที่จุดตัด สัมประสิทธิ์ $\alpha$ จึงเป็นค่าเฉลี่ยของผลลัพธ์เมื่อเข้าใกล้จุดตัดจากฝั่งซ้าย และ $\tau$ เป็นผลที่จุดตัด ส่วน $\beta$ และ $\beta + \gamma$ เป็นความชันของฝั่งซ้ายและฝั่งขวาตามลำดับ
#
# ### 5.2 ข้อสมมติ
#
# การตีความ $\tau$ เป็นผลเชิงสาเหตุอาศัยข้อสมมติความต่อเนื่องในหัวข้อ 2.2 นอกจากนี้ การใช้เส้นตรงอาศัยข้อสมมติว่าความสัมพันธ์ภายใน bandwidth ใกล้เคียงเส้นตรงเพียงพอ หากความสัมพันธ์จริงมีความโค้ง ค่าประมาณจะมีความเอนเอียง (bias) ซึ่งโดยทั่วไปเพิ่มขึ้นตามขนาดของ $h$
#
# ### 5.3 คำสั่ง
#
# | Stata | Python |
# |---|---|
# | `reg Y T##c.R if abs(R)<=9, robust` | `sm.OLS(y, X).fit(cov_type="HC1", use_t=True)` |
#
# ตัวเลือก `robust` ของ Stata ใช้ robust standard error แบบ HC1 และการแจกแจง t คำสั่งของ Python จึงกำหนด `cov_type="HC1"` และ `use_t=True` เพื่อให้ใช้แบบแผนเดียวกัน

# %%
def rd_ols(data, y, h, p=1, cov_type="HC1"):
    """พหุนามอันดับ p แยกฝั่ง ใช้น้ำหนักเท่ากันภายใน bandwidth h"""
    d = data.loc[data["R"].abs() <= h, [y, "R", "T"]].dropna()
    design = pd.DataFrame({"const": 1.0, "T": d["T"].astype(float)})
    for k in range(1, p + 1):
        suffix = "" if k == 1 else str(k)
        design["R" + suffix] = d["R"] ** k
        design["TxR" + suffix] = d["T"] * d["R"] ** k
    return sm.OLS(d[y], design).fit(cov_type=cov_type, use_t=True)


m9 = rd_ols(df, Y, h=9)
table = pd.DataFrame({"coef": m9.params, "se_HC1": m9.bse, "t": m9.tvalues, "p": m9.pvalues})
ci9 = m9.conf_int()
table["ci_low"], table["ci_high"] = ci9[0], ci9[1]
print(f"Local linear RD, uniform kernel, h = 9, N = {int(m9.nobs)}")
print(table.round(4).to_string())
print(f"\nEffect relative to the left limit at the cutoff: {100 * m9.params['T'] / m9.params['const']:.1f}%")

# %% [markdown]
# ### 5.4 การอ่านผลและการตีความ
#
# แถว `T` รายงานผลที่จุดตัด ค่าประมาณเท่ากับ -1.8952 และ standard error เท่ากับ 0.9839 จากเคาน์ตี 524 แห่ง แถว `const` เท่ากับ 3.4661 ซึ่งเป็นอัตราการตายที่จุดตัดของฝั่งที่ไม่ได้รับความช่วยเหลือ ผลที่ประมาณได้จึงคิดเป็นการลดลงร้อยละ 54.7 ของอัตราการตายดังกล่าว
#
# ผลนี้หมายความว่า ภายใต้ข้อสมมติความต่อเนื่อง ความช่วยเหลือในการเขียนข้อเสนอขอทุน Head Start ลดอัตราการตายของเด็กอายุ 5 ถึง 9 ปี ลงราว 1.9 รายต่อเด็กในกลุ่มอายุเดียวกัน 100,000 คนต่อปี สำหรับเคาน์ตีที่มีอัตราความยากจนใกล้ร้อยละ 59.2 ทั้งนี้ p-value เท่ากับ 0.0546 จึงปฏิเสธสมมติฐานว่าผลเป็นศูนย์ได้ที่ระดับนัยสำคัญร้อยละ 10 แต่ปฏิเสธไม่ได้ที่ระดับร้อยละ 5 ซึ่งสอดคล้องกับช่วงความเชื่อมั่นร้อยละ 95 ที่อยู่ระหว่าง -3.828 ถึง 0.038 และครอบคลุมศูนย์
#
# แถว `R` เท่ากับ 0.1042 เป็นความชันของฝั่งซ้าย ส่วนแถว `TxR` เท่ากับ 0.0797 เป็นผลต่างของความชัน ความชันของฝั่งขวาจึงเท่ากับ 0.1839 สัมประสิทธิ์ทั้ง 2 ไม่มีนัยสำคัญที่ระดับร้อยละ 10 จึงไม่พบหลักฐานว่าความชันของ 2 ฝั่งต่างกัน
#
# ### 5.5 การเปรียบเทียบกับ Ludwig and Miller (2007)
#
# Table III ของบทความรายงานผลจากหลาย bandwidth เซลล์ถัดไปประมาณค่าเดียวกันด้วยข้อมูลของบทนี้ คอลัมน์ `N_score` คือจำนวนเคาน์ตีที่มีอัตราความยากจนภายใน bandwidth ซึ่งเป็นจำนวนที่บทความรายงาน ส่วน `N_used` คือจำนวนที่มีข้อมูลผลลัพธ์และใช้ประมาณจริง

# %%
paper = [
    ("Local linear, h = 9", 9, 1, -1.895, 0.980),
    ("Local linear, h = 18", 18, 1, -1.198, 0.796),
    ("Local linear, h = 36", 36, 1, -1.114, 0.544),
    ("Parametric linear, h = 8", 8, 1, -2.201, 1.004),
    ("Parametric quadratic, h = 16", 16, 2, -2.558, 1.261),
]
rows = []
for name, h, p, est, se in paper:
    m = rd_ols(df, Y, h, p, cov_type="HC0")
    m_classic = rd_ols(df, Y, h, p, cov_type="nonrobust")
    rows.append([name, m.params["T"], m.bse["T"], m_classic.bse["T"], est, se, (df["R"].abs() <= h).sum(), int(m.nobs)])
print(pd.DataFrame(rows, columns=["specification", "estimate", "se_HC0", "se_classical", "paper_est", "paper_se", "N_score", "N_used"]).round(3).to_string(index=False))

# %% [markdown]
# ค่าประมาณทั้ง 5 แบบตรงกับ Table III ของบทความทุกค่า และ `N_score` ตรงกับจำนวนเคาน์ตีที่บทความรายงาน สำหรับ standard error ที่ $h = 9$ ค่า 0.980 ตรงกับแบบ HC0 ส่วนแบบจำลอง parametric ทั้ง 2 แบบตรงกับ standard error แบบดั้งเดิมที่สมมติว่าความแปรปรวนคงที่ ค่าของ $h = 18$ และ $h = 36$ ต่างออกไป โดย HC0 ให้ค่า 0.661 และ 0.500 ขณะที่บทความรายงาน 0.796 และ 0.544 ทั้งนี้ บทความระบุว่าใช้สูตรเชิงวิเคราะห์เฉพาะของแบบจำลอง nonparametric นอกจากนี้ บทความรายงาน p-value จากวิธี percentile-t bootstrap ที่ $h = 9$ เท่ากับ 0.036 ซึ่งต่ำกว่าค่า 0.0546 ที่คำนวณจาก HC1 และการแจกแจง t
#
# หมายเหตุใต้ตารางของบทความระบุว่าใช้ triangular kernel แต่ค่าประมาณที่รายงานตรงกับ uniform kernel ซึ่งเป็นตัวเลือกที่ do-file ของ Cattaneo and Titiunik (2021) ใช้ หากใช้ triangular kernel ที่ $h = 9$ ค่าประมาณจะเท่ากับ -2.182 ดังที่แสดงในหัวข้อที่ 6
#
# ### 5.6 ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ประเด็นแรกคือการเลือก $h = 9$ ไม่ได้มาจากเกณฑ์ทางสถิติ ผู้แต่งรายงานหลาย bandwidth เนื่องจากขณะนั้นยังไม่มีวิธีเลือกที่ยอมรับร่วมกัน ประเด็นที่ 2 คือ standard error ของการถดถอยนี้ไม่ได้คำนึงถึงความเอนเอียงจากการใช้เส้นตรงประมาณความสัมพันธ์ที่อาจมีความโค้ง และประเด็นที่ 3 คือการไม่ใส่ตัวแปร $T_i \times R_i$ ซึ่งบังคับให้ความชันของ 2 ฝั่งเท่ากันโดยไม่มีเหตุผลรองรับ

# %% [markdown]
# ## 6. Local polynomial และการอนุมานแบบ robust bias-corrected
#
# ### 6.1 แนวคิดและแบบจำลอง
#
# คำสั่ง `rdrobust` ขยาย local linear regression ใน 3 ด้าน ได้แก่ การให้น้ำหนักด้วย kernel การเลือก bandwidth จากข้อมูล และการปรับช่วงความเชื่อมั่นให้คำนึงถึงความเอนเอียง ค่าประมาณของแต่ละฝั่งได้จากการแก้ปัญหา weighted least squares
#
# $$\hat{\beta}_{+} = \arg\min_{\beta} \sum_{i:\, X_i \ge c} \left(Y_i - \sum_{k=0}^{p} \beta_k (X_i - c)^k\right)^2 K\!\left(\frac{X_i - c}{h}\right), \qquad \hat{\tau} = \hat{\beta}_{+,0} - \hat{\beta}_{-,0}$$
#
# โดย $K(\cdot)$ เป็นฟังก์ชันน้ำหนัก ค่าเริ่มต้นของคำสั่งคือ triangular kernel $K(u) = (1 - |u|)\mathbf{1}(|u| \le 1)$ ซึ่งให้น้ำหนักมากแก่หน่วยสังเกตที่อยู่ใกล้จุดตัด
#
# bandwidth ที่ทำให้ mean squared error ต่ำที่สุดยังคงมีความเอนเอียงในระดับที่มองข้ามไม่ได้เมื่อสร้างช่วงความเชื่อมั่น `rdrobust` จึงประมาณความเอนเอียง $\hat{B}$ ด้วยพหุนามอันดับ $q = p + 1$ และ bandwidth $b$ แล้วหักออก พร้อมทั้งปรับความแปรปรวนให้รวมความไม่แน่นอนจากการประมาณ $\hat{B}$ คำว่า robust ในที่นี้หมายถึงการปรับความแปรปรวนดังกล่าว ซึ่งต่างจาก robust standard error ในหัวข้อที่ 5 ที่หมายถึงการยอมให้ความแปรปรวนของค่าคลาดเคลื่อนไม่คงที่
#
# $$\hat{\tau}_{bc} = \hat{\tau} - \hat{B}, \qquad CI_{rbc} = \hat{\tau}_{bc} \pm z_{1-\alpha/2} \sqrt{\hat{V}_{bc}}$$
#
# ### 6.2 ข้อสมมติ
#
# วิธีนี้อาศัยข้อสมมติความต่อเนื่องเช่นเดียวกับหัวข้อที่ 5 และเพิ่มเงื่อนไขว่าฟังก์ชันค่าเฉลี่ยมีความเรียบเพียงพอที่จะประมาณอนุพันธ์ได้ เงื่อนไขนี้จำเป็นต่อการประมาณความเอนเอียง นอกจากนี้ ตัวแปรกำหนดสิทธิควรมีค่าต่อเนื่องหรือมีค่าที่แตกต่างกันจำนวนมาก
#
# ### 6.3 คำสั่ง
#
# | Stata | Python |
# |---|---|
# | `rdrobust Y X, c(59.1984)` | `rdrobust(y, x, c=C)` |
# | `rdrobust Y X, c(59.1984) h(9) kernel(uni) vce(hc0)` | `rdrobust(y, x, c=C, h=9, kernel="uni", vce="hc0")` |
# | `rdrobust Y X, c(59.1984) bwselect(msetwo)` | `rdrobust(y, x, c=C, bwselect="msetwo")` |
#
# ผลลัพธ์ของ `rdrobust` เก็บอยู่ในตาราง `coef`, `se`, `pv`, `ci` และ `bws` แถวที่ใช้คือ `Conventional` และ `Robust`

# %%
def rd_row(res):
    """ดึงค่าหลักจากผลของ rdrobust ด้วยชื่อแถว"""
    ci = res.ci.loc["Robust"]
    return {
        "coef": res.coef.loc["Conventional"].iloc[0],
        "se": res.se.loc["Conventional"].iloc[0],
        "p_conv": res.pv.loc["Conventional"].iloc[0],
        "coef_bc": res.coef.loc["Robust"].iloc[0],
        "p_robust": res.pv.loc["Robust"].iloc[0],
        "ci_low": ci.iloc[0],
        "ci_high": ci.iloc[1],
        "h_left": float(res.bws.loc["h"].iloc[0]),
        "h_right": float(res.bws.loc["h"].iloc[1]),
        "N_left": int(res.N_h[0]),
        "N_right": int(res.N_h[1]),
    }


rd_default = rdrobust(main[Y], main[X], c=C)
print(rd_default)
left_limit = float(np.ravel(rd_default.beta_p_l)[0])
print(f"\nLeft limit at the cutoff: {left_limit:.3f}")
print(f"Conventional estimate relative to the left limit: {100 * rd_row(rd_default)['coef'] / left_limit:.1f}%")

# %% [markdown]
# ### 6.4 การอ่านผลและการตีความ
#
# ส่วนบนของผลลัพธ์รายงานจำนวนหน่วยสังเกตทั้งหมด จำนวนที่อยู่ภายใน bandwidth (`Number of Effective Obs.`) และ bandwidth ที่เลือกได้ ในที่นี้ $h = 6.81$ จึงใช้เคาน์ตีฝั่งซ้าย 234 แห่งและฝั่งขวา 180 แห่ง ส่วน bandwidth สำหรับประมาณความเอนเอียงมีค่าราว 10.7 ทศนิยมตำแหน่งที่ 3 ของ bandwidth อาจต่างกันเล็กน้อยตามรุ่นของแพ็กเกจ
#
# แถว `Conventional` รายงานค่าประมาณ local linear เท่ากับ -2.409 และ standard error เท่ากับ 1.206 แถว `Robust` รายงาน p-value เท่ากับ 0.042 (แสดงในรูปเลขยกกำลังเป็น 4.21e-02) และช่วงความเชื่อมั่นร้อยละ 95 ตั้งแต่ -5.462 ถึง -0.099 ช่วงนี้มีจุดกึ่งกลางอยู่ที่ค่าประมาณที่หักความเอนเอียงแล้ว ซึ่งเท่ากับ -2.781 ไม่ใช่ -2.409 ค่านี้แสดงในคอลัมน์ `coef_bc` ของตารางถัดไป แนวปฏิบัติที่ใช้กันคือรายงานค่าประมาณจากแถว `Conventional` คู่กับช่วงความเชื่อมั่นและ p-value จากแถว `Robust`
#
# ผลนี้ปฏิเสธสมมติฐานว่าไม่มีผลได้ที่ระดับนัยสำคัญร้อยละ 5 ค่าประมาณคิดเป็นการลดลงราวร้อยละ 67 ของอัตราการตายฝั่งซ้ายที่จุดตัด ซึ่งเท่ากับ 3.586 รายต่อเด็ก 100,000 คน อย่างไรก็ตาม ช่วงความเชื่อมั่นกว้างมากและมีขอบบนใกล้ศูนย์ ข้อมูลจึงสอดคล้องทั้งกับผลขนาดเล็กมากและผลขนาดใหญ่ ข้อสรุปที่เหมาะสมคือมีหลักฐานว่าอัตราการตายลดลง แต่ขนาดของผลยังไม่แน่นอน

# %%
specs = {
    "Default: triangular, MSE h, nn": {},
    "Uniform, h = 9, hc0": {"h": 9, "kernel": "uni", "vce": "hc0"},
    "Uniform, h = 9, nn": {"h": 9, "kernel": "uni"},
    "Triangular, h = 9, hc0": {"h": 9, "kernel": "tri", "vce": "hc0"},
    "Triangular, h = 9, nn": {"h": 9, "kernel": "tri"},
    "Triangular, msetwo, nn": {"bwselect": "msetwo"},
}
rows = {name: rd_row(rdrobust(main[Y], main[X], c=C, **opts)) for name, opts in specs.items()}
print(pd.DataFrame(rows).T.astype({"N_left": int, "N_right": int}).round(3).to_string())
print(f"\nUniform, h = 9: robust p-value with hc0 = {rows['Uniform, h = 9, hc0']['p_robust']:.4f},"
      f" with nn = {rows['Uniform, h = 9, nn']['p_robust']:.4f}")

# %% [markdown]
# ตารางเปรียบเทียบข้อกำหนดที่ do-file ใช้ แถว `Uniform, h = 9, hc0` ให้ค่าประมาณ -1.895 และ standard error 0.980 ซึ่งตรงกับ Table III ของ Ludwig and Miller (2007)
#
# วิธีประมาณความแปรปรวนมีผลต่อข้อสรุปในกรณีนี้ เมื่อใช้ HC0 ค่า p-value แบบ robust เท่ากับ 0.0448 แต่เมื่อใช้วิธี nearest neighbor (`nn`) ซึ่งเป็นค่าเริ่มต้นของคำสั่ง p-value เท่ากับ 0.0588 ผลทั้ง 2 ค่าอยู่คนละฝั่งของระดับร้อยละ 5 ทั้งที่ค่าประมาณเท่ากัน จึงควรระบุตัวเลือก `vce` ทุกครั้งที่รายงานผล และไม่ควรสรุปโดยใช้ระดับนัยสำคัญร้อยละ 5 เป็นเกณฑ์เพียงอย่างเดียว
#
# เมื่อกำหนดเฉพาะ `h` คำสั่งจะใช้ `b` เท่ากับ `h` ค่าประมาณที่หักความเอนเอียงแล้ว (`coef_bc`) จึงเท่ากับค่าประมาณจากพหุนามอันดับที่ 2 ที่ bandwidth เดียวกัน ส่วนตัวเลือก `msetwo` เลือก bandwidth แยกฝั่ง ฝั่งซ้ายซึ่งมีเคาน์ตีจำนวนมากได้ $h$ เท่ากับ 16.7 และฝั่งขวาได้ 4.6 ค่าประมาณ `Conventional` จากข้อกำหนดทั้ง 6 แบบมีเครื่องหมายลบทั้งหมด และมีค่าตั้งแต่ -2.781 ถึง -1.895 ส่วน p-value แบบ robust มีค่าตั้งแต่ 0.004 ถึง 0.059
#
# ### 6.5 ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ข้อผิดพลาดที่พบบ่อยคือการนำช่วงความเชื่อมั่นจากแถว `Conventional` ไปใช้กับ bandwidth ที่เลือกด้วยเกณฑ์ MSE ช่วงดังกล่าวไม่ได้คำนึงถึงความเอนเอียง จึงมักครอบคลุมค่าจริงน้อยกว่าระดับที่ระบุ ข้อผิดพลาดอีกประการหนึ่งคือการตีความผลไปถึงเคาน์ตีที่อยู่ไกลจากจุดตัด ทั้งที่ RDD ประมาณผลเฉพาะที่จุดตัด Ludwig and Miller (2007) ชี้ว่าเคาน์ตีบริเวณจุดตัดยากจนมากและส่วนใหญ่อยู่ในภาคใต้ของสหรัฐอเมริกา ผลจึงอาจใช้กับพื้นที่อื่นไม่ได้

# %% [markdown]
# ## 7. การเลือก bandwidth และความอ่อนไหวของผล
#
# ### 7.1 แนวคิด
#
# bandwidth กำหนดความสมดุลระหว่างความเอนเอียงกับความแปรปรวน bandwidth ที่แคบใช้หน่วยสังเกตที่ใกล้จุดตัด ความเอนเอียงจึงต่ำแต่ความแปรปรวนสูง ส่วน bandwidth ที่กว้างให้ผลตรงกันข้าม สำหรับ local polynomial อันดับ $p$ เกณฑ์ MSE เลือก $h$ ที่ทำให้ค่าต่อไปนี้ต่ำที่สุด
#
# $$MSE(\hat{\tau}) \approx h^{2(p+1)} B^2 + \frac{V}{nh}, \qquad h_{MSE} = \left(\frac{V}{2(p+1) B^2}\right)^{1/(2p+3)} n^{-1/(2p+3)}$$
#
# โดย $B$ และ $V$ เป็นค่าคงที่ของความเอนเอียงและความแปรปรวน ส่วนเกณฑ์ coverage error rate (CER) เลือก bandwidth ที่ทำให้ระดับความครอบคลุมของช่วงความเชื่อมั่นคลาดเคลื่อนน้อยที่สุด จึงได้ bandwidth ที่แคบกว่าเกณฑ์ MSE
#
# ### 7.2 ข้อสมมติ
#
# การคำนวณ bandwidth อาศัยข้อสมมติว่าฟังก์ชันค่าเฉลี่ยมีอนุพันธ์ถึงอันดับที่ $p + 1$ ในแต่ละฝั่งใกล้จุดตัด และ $B$ ไม่เท่ากับศูนย์ นอกจากนี้ ค่า $B$ และ $V$ ต้องประมาณจากข้อมูล bandwidth ที่ได้จึงเป็นค่าประมาณที่เปลี่ยนตามตัวแปรผลลัพธ์ kernel และตัวแปรควบคุม
#
# ### 7.3 คำสั่ง
#
# | Stata | Python |
# |---|---|
# | `rdbwselect Y X, c(59.1984) kernel(uni) all` | `rdbwselect(y, x, c=C, kernel="uni", all=True)` |
# | `rdbwselect Y X, c(59.1984) all` | `rdbwselect(y, x, c=C, all=True)` |
#
# ชื่อแถวขึ้นต้นด้วย `mse` หรือ `cer` ตามเกณฑ์ที่ใช้ ส่วนท้าย `rd` หมายถึงใช้ค่าเดียวกันทั้ง 2 ฝั่ง `two` หมายถึงเลือกแยกฝั่ง และ `sum` หมายถึงใช้เกณฑ์สำหรับผลรวมของค่าประมาณ 2 ฝั่ง ส่วน `comb1` คือค่าต่ำสุดระหว่าง `rd` กับ `sum` และ `comb2` คือค่ามัธยฐานของ `two`, `rd` และ `sum` ซึ่งคำนวณแยกฝั่ง

# %%
for kernel in ["uni", "tri"]:
    bw = rdbwselect(main[Y], main[X], c=C, kernel=kernel, all=True).bws
    print(f"\nBandwidths, kernel = {kernel}")
    print(bw.astype(float).round(3).to_string())

# %%
grid = [4, 5.237, 6, 7, 8, 9, 10, 12, 15, 18]
rows = [rd_row(rdrobust(main[Y], main[X], c=C, h=h, kernel="uni", vce="hc0")) for h in grid]
sens = pd.DataFrame(rows)
sens.insert(0, "h", grid)
print("Sensitivity to the bandwidth (uniform kernel, hc0)")
print(sens[["h", "coef", "se", "p_conv", "coef_bc", "p_robust", "ci_low", "ci_high", "N_left", "N_right"]].round(3).to_string(index=False))

# bandwidth h ตามเกณฑ์ MSE โดยกำหนด b ตามเกณฑ์ MSE ด้วย แทนการใช้ b เท่ากับ h
with_b = rd_row(rdrobust(main[Y], main[X], c=C, h=5.237, b=9.292, kernel="uni", vce="hc0"))
print(f"\nh = 5.237 with b = 9.292: coef = {with_b['coef']:.3f}, coef_bc = {with_b['coef_bc']:.3f}, robust p-value = {with_b['p_robust']:.3f}")

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.vlines(sens["h"], sens["ci_low"], sens["ci_high"], color=BLUE, linewidth=2, label="Robust 95% CI")
ax.scatter(sens["h"], sens["coef_bc"], color=BLUE, s=28, zorder=3, label="Bias-corrected estimate")
ax.scatter(sens["h"], sens["coef"], color=ORANGE, marker="D", s=28, zorder=3, label="Conventional estimate")
ax.axhline(0, color="0.3", linewidth=1)
ax.set_xlabel("Bandwidth h (percentage points of the poverty rate)")
ax.set_ylabel("RD effect (deaths per 100,000)")
ax.set_title("RD estimates by bandwidth")
ax.legend(fontsize=9, loc="lower right")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 7.4 การอ่านผลและการตีความ
#
# เมื่อใช้ uniform kernel เกณฑ์ MSE (แถว `mserd`) เลือก $h = 5.24$ และเกณฑ์ CER (แถว `cerrd`) เลือก 3.52 ส่วน triangular kernel ให้ค่า 6.81 และ 4.58 ตามลำดับ ค่าทั้งหมดนี้แคบกว่า $h = 9$ ซึ่งเป็นค่าที่แคบที่สุดที่ Ludwig and Miller (2007) ใช้ในแบบจำลอง nonparametric ของอัตราการตาย
#
# ตารางและกราฟแสดงว่า ค่าประมาณ `Conventional` เป็นลบทุก bandwidth และอยู่ระหว่าง -3.173 ที่ $h = 4$ ถึง -1.198 ที่ $h = 18$ โดยรวมค่าประมาณมีขนาดเล็กลงเมื่อ bandwidth กว้างขึ้น แม้จะไม่ได้ลดลงทุกช่วง ค่า p-value แบบ robust ต่ำกว่า 0.05 ใน 8 ค่าจาก bandwidth 10 ค่า ยกเว้น $h = 8$ และ $h = 12$ ซึ่งเท่ากับ 0.100 และ 0.073 ตามลำดับ อย่างไรก็ตาม p-value เหล่านี้คำนวณโดยกำหนด `b` เท่ากับ `h` ส่วน p-value จากแถว `Conventional` (`p_conv`) ต่ำกว่า 0.05 เพียง 3 ค่า คือที่ $h = 4$, $h = 8$ และ $h = 12$ ค่าประมาณจึงมีเครื่องหมายลบในทุก bandwidth แต่ขนาดและนัยสำคัญทางสถิติขึ้นอยู่กับการเลือก `h` และ `b`
#
# ค่าประมาณที่หักความเอนเอียงแล้วต่างจากค่าประมาณ `Conventional` มากที่ bandwidth แคบ เช่น ที่ $h = 5.237$ มีค่า -4.346 เทียบกับ -2.111 สาเหตุคือการกำหนดเฉพาะ `h` ทำให้ `b` เท่ากับ `h` การประมาณความโค้งจึงใช้หน่วยสังเกตจำนวนน้อยและมีความแปรปรวนสูง ค่า `h` เท่ากับ 5.237 และ `b` เท่ากับ 9.292 ที่กำหนดในการวิเคราะห์นี้ใกล้เคียงกับค่าจากแถว `mserd` ของคำสั่ง `rdbwselect` ซึ่งประมาณความแปรปรวนด้วยวิธี nearest neighbor ตามค่าเริ่มต้น หากกำหนด `b` ตามค่าดังกล่าว p-value แบบ robust ที่ $h = 5.237$ จะเพิ่มจาก 0.002 เป็น 0.081 ในทางปฏิบัติควรเลือก `b` จากข้อมูลเมื่อใช้ bandwidth ที่แคบ
#
# ### 7.5 ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ตารางความอ่อนไหวมีไว้ประเมินว่าข้อสรุปขึ้นอยู่กับ bandwidth เพียงใด ไม่ได้มีไว้เลือก bandwidth ที่ให้ p-value ต่ำที่สุด การเลือกเช่นนั้นทำให้ระดับนัยสำคัญที่รายงานไม่ตรงกับความเป็นจริง ค่าประมาณในแต่ละแถวใช้หน่วยสังเกตร่วมกันเป็นจำนวนมาก จึงไม่ใช่หลักฐานที่เป็นอิสระต่อกัน ทั้งนี้ หากใช้ bandwidth ที่กว้างกว่าค่าจากเกณฑ์ MSE มาก ค่าประมาณอาจมีความเอนเอียงสูง

# %% [markdown]
# ## 8. กรอบ local randomization
#
# ### 8.1 แนวคิดและแบบจำลอง
#
# กรอบ local randomization พิจารณาว่าภายใน window $W = [c - w, c + w]$ ที่แคบเพียงพอ สถานะการแทรกแซงเสมือนได้มาจากการทดลองแบบสุ่ม เอกสารคำสอนแนะนำกรอบนี้เป็นพิเศษในกรณีที่ตัวแปรกำหนดสิทธิมีค่าไม่ต่อเนื่อง ส่วนอัตราความยากจนในบทนี้เป็นตัวแปรต่อเนื่อง ผลของกรอบนี้จึงใช้ประกอบผลจากกรอบ continuity-based ค่าสถิติที่ใช้คือผลต่างค่าเฉลี่ยภายใน window
#
# $$S = \bar{Y}_{T=1, W} - \bar{Y}_{T=0, W}$$
#
# การอนุมานใช้สมมติฐานหลักแบบเข้ม (sharp null) ว่าการแทรกแซงไม่มีผลต่อหน่วยสังเกตใดเลย ภายใต้สมมติฐานนี้ ผลลัพธ์ของแต่ละหน่วยไม่เปลี่ยนตามสถานะ จึงสลับสถานะการแทรกแซงแบบสุ่ม $M$ ครั้งแล้วคำนวณค่าสถิติใหม่ได้ p-value คือสัดส่วนของครั้งที่ค่าสถิติจากการสลับมีขนาดไม่น้อยกว่าค่าจริง
#
# $$p = \frac{1}{M} \sum_{m=1}^{M} \mathbf{1}\left(|S_m| \ge |S|\right)$$
#
# ### 8.2 ข้อสมมติ
#
# กรอบนี้ต้องการให้สถานะการแทรกแซงภายใน window มีคุณสมบัติเหมือนการสุ่ม และให้ผลลัพธ์ไม่ขึ้นกับคะแนนโดยตรงภายใน window เงื่อนไขที่ 2 เข้มกว่าข้อสมมติความต่อเนื่อง เนื่องจากไม่อนุญาตให้ผลลัพธ์มีความชันตามอัตราความยากจน window จึงต้องแคบ
#
# การเลือก window ใช้ความสมดุลของตัวแปรก่อนการแทรกแซงเป็นเกณฑ์ ขั้นแรกทดสอบความสมดุลของตัวแปรทุกตัวใน window ที่แคบที่สุดและบันทึก p-value ต่ำสุด จากนั้นขยาย window ออกทีละขั้นและทดสอบซ้ำ window ที่เลือกคือ window สุดท้ายก่อนที่ p-value ต่ำสุดจะน้อยกว่า 0.15
#
# ### 8.3 คำสั่ง
#
# | Stata | Python |
# |---|---|
# | `rdrandinf Y X, c(59.1984) wl(57) wr(61) reps(1000)` | `permutation_test(...)` ที่นิยามในเซลล์ถัดไป |
# | `rdwinselect X census1960_pop census1960_pcturban census1960_pctblack, c(59.1984) obsmin(10) wobs(5) nwindows(20) seed(43)` | การวนรอบตามความกว้างของ window |
#
# do-file ใช้การสลับ 1,000 ครั้ง ส่วนเซลล์ถัดไปใช้ 5,000 ครั้งเพื่อลดความคลาดเคลื่อนจากการสุ่มของ p-value นอกจากนี้ `rdwinselect` ขยาย window ตามจำนวนหน่วยสังเกต ขณะที่เซลล์ถัดไปขยายตามระยะห่างจากจุดตัด window ที่ได้จากโปรแกรมทั้ง 2 จึงอาจต่างกัน

# %%
N_PERM = 5000


def permutation_test(values, treated, reps, rng):
    """ผลต่างค่าเฉลี่ยและ p-value สองด้านจากการสลับสถานะแบบสุ่ม"""
    v, t = np.asarray(values, dtype=float), np.asarray(treated, dtype=bool)
    n, n1 = len(v), int(t.sum())
    observed = v[t].mean() - v[~t].mean()
    shuffled = rng.permuted(np.tile(v, (reps, 1)), axis=1)
    sum1 = shuffled[:, :n1].sum(axis=1)
    draws = sum1 / n1 - (v.sum() - sum1) / (n - n1)
    return observed, np.mean(np.abs(draws) >= abs(observed) - 1e-12)


def ks_permutation(values, treated, reps, rng):
    """ค่าสถิติ Kolmogorov-Smirnov และ p-value จากการสลับสถานะแบบสุ่ม ใช้ได้เมื่อข้อมูลมีค่าซ้ำกัน"""
    v, t = np.asarray(values, dtype=float), np.asarray(treated, dtype=bool)
    order = np.argsort(v)
    last = np.append(np.diff(v[order]) > 0, True)  # ตำแหน่งสุดท้ายของแต่ละค่าที่ซ้ำกัน
    n1, n0 = t.sum(), (~t).sum()

    def distance(s):
        steps = np.where(s, 1 / n1, -1 / n0)
        return np.abs(np.cumsum(steps, axis=-1)[..., last]).max(axis=-1)

    observed = distance(t[order])
    draws = distance(rng.permuted(np.tile(t, (reps, 1)), axis=1))
    return observed, np.mean(draws >= observed - 1e-12)


rng = np.random.default_rng(627)
balance_vars = ["census1960_pop", "census1960_pcturban", "census1960_pctblack"]
rows = []
for w in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
    # ใช้เคาน์ตีชุดเดียวกันที่มีข้อมูลครบทั้ง 3 ตัวแปร
    d = df.loc[df["R"].abs() <= w, balance_vars + ["T"]].dropna()
    row = {"window": w, "N_left": (d["T"] == 0).sum(), "N_right": (d["T"] == 1).sum()}
    for z in balance_vars:
        row["p_" + z.replace("census1960_", "")] = permutation_test(d[z], d["T"] == 1, N_PERM, rng)[1]
    row["min_p"] = min(v for k, v in row.items() if k.startswith("p_"))
    rows.append(row)
windows = pd.DataFrame(rows)
ok = (windows["min_p"] >= 0.15).cumprod().astype(bool)
w_star = windows.loc[ok, "window"].max()
print("Window selection: covariate balance by half-width of the window")
print(windows.round(3).to_string(index=False))
print(f"\nSelected half-width (min p >= 0.15 in every nested window): {w_star}")

# %%
rng = np.random.default_rng(7)
rng_ks = np.random.default_rng(77)
rows = []
for name, lo, hi in [("[57, 61] (do-file)", 57 - C, 61 - C), (f"cutoff +/- {w_star}", -w_star, w_star)]:
    d = main[(main["R"] >= lo) & (main["R"] <= hi)]
    t = d["T"] == 1
    diff, p_perm = permutation_test(d[Y], t, N_PERM, rng)
    _, p_rank = permutation_test(stats.rankdata(d[Y]), t, N_PERM, rng)
    p_ks = ks_permutation(d[Y], t, N_PERM, rng_ks)[1]
    p_welch = stats.ttest_ind(d.loc[t, Y], d.loc[~t, Y], equal_var=False).pvalue
    rows.append([name, (~t).sum(), t.sum(), d.loc[~t, Y].mean(), d.loc[t, Y].mean(), diff, p_perm, p_welch, p_rank, p_ks,
                 d.loc[~t, Y].max(), d.loc[t, Y].max()])
print(f"Local randomization inference ({N_PERM} permutations)")
print(pd.DataFrame(rows, columns=["window", "N_left", "N_right", "mean_left", "mean_right", "diff", "p_perm",
                                  "p_welch", "p_ranksum", "p_ks", "max_left", "max_right"]).round(3).to_string(index=False))

# %% [markdown]
# ### 8.4 การอ่านผลและการตีความ
#
# ตารางแรกแสดง p-value ของความสมดุลสำหรับตัวแปร 3 ตัว คอลัมน์ `min_p` เป็นค่าต่ำสุดของแต่ละ window เกณฑ์ข้างต้นเลือก window ที่ห่างจากจุดตัดฝั่งละ 2.5 จุดร้อยละ เมื่อขยายไปถึง 3.0 ค่า p-value ของสัดส่วนประชากรผิวดำลดลงเหลือราว 0.14 ซึ่งไม่ผ่านเกณฑ์ 0.15 และลดลงอีกเหลือราว 0.03 และ 0.01 ที่ 3.5 และ 4.0 จึงมีหลักฐานว่าเคาน์ตี 2 ฝั่งมีสัดส่วนประชากรผิวดำต่างกันเมื่อ window กว้างขึ้น
#
# ตารางที่ 2 แสดงผลต่อการตายของเด็ก ใน window ตั้งแต่ 57 ถึง 61 มีเคาน์ตีฝั่งซ้าย 72 แห่งและฝั่งขวา 49 แห่ง ผลต่างค่าเฉลี่ยเท่ากับ -2.300 และ p-value จากการสลับมีค่าราว 0.04 ผลต่างใน window ที่เลือกด้วยเกณฑ์ความสมดุลเท่ากับ -1.976 และ p-value จากการสลับมีค่าราว 0.03 คอลัมน์ `p_welch` รายงาน p-value ของการทดสอบ t ที่ไม่กำหนดให้ความแปรปรวนของ 2 กลุ่มเท่ากัน ซึ่งเท่ากับ 0.034 และ 0.048 ตามลำดับ ผลต่างทั้ง 2 ค่ามีทิศทางเดียวกันและมีขนาดใกล้เคียงกับค่าประมาณของ `rdrobust` แม้พารามิเตอร์จะต่างกัน เนื่องจากกรอบนี้ประมาณผลเฉลี่ยภายใน window ส่วน `rdrobust` ประมาณผลที่จุดตัด ค่า p-value จากการสลับเปลี่ยนแปลงได้เล็กน้อยตาม seed ของการสุ่ม
#
# การทดสอบด้วยอันดับ (`p_ranksum`) ให้ p-value ราว 0.10 ใน window แรกและราว 0.05 ใน window ที่ 2 ส่วนการทดสอบ Kolmogorov-Smirnov (`p_ks`) ให้ค่าราว 0.07 และ 0.05 ตามลำดับ จึงปฏิเสธสมมติฐานหลักได้ที่ระดับร้อยละ 10 ทั้ง 2 window แต่ผลที่ระดับร้อยละ 5 ไม่ชัดเจน p-value นี้คำนวณจากการสลับสถานะเช่นเดียวกัน เนื่องจากเคาน์ตีจำนวนมากมีอัตราการตายเป็นศูนย์เท่ากัน p-value จากสูตรสำหรับตัวแปรต่อเนื่องจึงไม่เหมาะสม การทดสอบทั้ง 2 พิจารณาอันดับหรือการแจกแจงทั้งหมด จึงไวต่อค่าสูงผิดปกติน้อยกว่าผลต่างค่าเฉลี่ย คอลัมน์ `max_left` แสดงว่าฝั่งซ้ายมีเคาน์ตี 1 แห่งที่มีอัตราการตายสูงถึง 65.1 ขณะที่ค่าสูงสุดของฝั่งขวาใน window ทั้ง 2 ไม่เกิน 15 ผลต่างค่าเฉลี่ยส่วนหนึ่งจึงมาจากเคาน์ตีดังกล่าว หัวข้อ 10.5 ประเมินอิทธิพลของเคาน์ตีนี้ต่อผลของ RDD
#
# ### 8.5 ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ความสมดุลของตัวแปรที่สังเกตได้ไม่ได้แสดงว่าตัวแปรที่สังเกตไม่ได้มีความสมดุลด้วย และการปฏิเสธสมมติฐานไม่ได้ใน window ที่แคบอาจเกิดจากจำนวนหน่วยสังเกตที่น้อย นอกจากนี้ การขยาย window เพื่อเพิ่มจำนวนหน่วยสังเกตทำให้ข้อสมมติว่าผลลัพธ์ไม่ขึ้นกับคะแนนมีโอกาสเป็นจริงน้อยลง

# %% [markdown]
# ## 9. การเพิ่มตัวแปรควบคุม
#
# ### 9.1 แนวคิดและแบบจำลอง
#
# การเพิ่มตัวแปรควบคุมใน RDD มีวัตถุประสงค์เพื่อเพิ่มความแม่นยำของการประมาณ ไม่ใช่เพื่อแก้ปัญหาการเลือกกลุ่ม แบบจำลองเพิ่มตัวแปร $Z_i$ โดยให้สัมประสิทธิ์เท่ากันทั้ง 2 ฝั่ง
#
# $$Y_i = \alpha + \tau T_i + \beta R_i + \gamma (T_i \times R_i) + Z_i'\delta + \varepsilon_i$$
#
# ค่าประมาณของ $\tau$ จากสมการนี้เท่ากับค่าประมาณ RD ของผลลัพธ์ที่ปรับแล้ว $\tilde{Y}_i = Y_i - Z_i'\hat{\delta}$ ตัวแปรควบคุมที่อธิบายผลลัพธ์ได้ดีทำให้ความแปรปรวนของ $\tilde{Y}_i$ ต่ำลง ช่วงความเชื่อมั่นจึงมักแคบลง
#
# ### 9.2 ข้อสมมติ
#
# ตัวแปรควบคุมต้องกำหนดขึ้นก่อนการแทรกแซง และต้องไม่มีความไม่ต่อเนื่องที่จุดตัด ภายใต้เงื่อนไขนี้ ค่าประมาณที่มีและไม่มีตัวแปรควบคุมควรใกล้เคียงกัน หากตัวแปรควบคุมได้รับผลจากการแทรกแซง ค่าประมาณจะไม่สะท้อนผลทั้งหมด (total effect) ของการแทรกแซง
#
# ### 9.3 คำสั่ง
#
# | Stata | Python |
# |---|---|
# | `rdrobust Y X, c(59.1984) covs(Z)` | `rdrobust(dz[Y], dz[X], c=C, covs=dz[Z])` |
#
# เซลล์ถัดไปคำนวณตามลำดับเดียวกับที่คำสั่งดำเนินการภายใน เพื่อให้เห็นบทบาทของตัวแปรควบคุม ขั้นแรกเลือก bandwidth โดยใส่ตัวแปรควบคุม ขั้นที่ 2 ประมาณ $\hat{\delta}$ ด้วย weighted least squares ภายใน bandwidth นั้น และขั้นสุดท้ายประมาณ RD ของผลลัพธ์ที่ปรับแล้ว ผลที่ได้เท่ากับผลของ `rdrobust` ที่ใส่ตัวเลือก `covs` ทั้งนี้ ตัวเลือก `covs` ของแพ็กเกจรุ่นเก่า เช่น รุ่น 1.3.0 อาจเกิดข้อผิดพลาดเมื่อใช้กับ NumPy รุ่นใหม่

# %%
dz = df.dropna(subset=[Y] + Z).copy()

# ขั้นที่ 1: เลือก bandwidth โดยใส่ตัวแปรควบคุม
bw_cov = rdbwselect(dz[Y], dz[X], c=C, covs=dz[Z]).bws.astype(float)
h_cov, b_cov = bw_cov.iloc[0, 0], bw_cov.iloc[0, 2]

# ขั้นที่ 2: ประมาณ delta ด้วย triangular kernel ภายใน h (ปรับหน่วยของ Z เพื่อความเสถียรของการคำนวณ)
weight = np.clip(1 - dz["R"].abs() / h_cov, 0, None)
z_sd = dz[Z].std()
design = pd.concat([pd.DataFrame({"const": 1.0, "T": dz["T"], "R": dz["R"], "TxR": dz["T"] * dz["R"]}),
                    (dz[Z] - dz[Z].mean()) / z_sd], axis=1)
delta = sm.WLS(dz[Y], design, weights=weight).fit().params[Z] / z_sd

# ขั้นที่ 3: RD ของผลลัพธ์ที่ปรับแล้ว
y_adj = dz[Y] - dz[Z] @ delta
rd_cov = rdrobust(y_adj, dz[X], c=C, h=h_cov, b=b_cov)

compare = pd.DataFrame({
    "No covariates": rd_row(rd_default),
    "No covariates, same sample": rd_row(rdrobust(dz[Y], dz[X], c=C)),
    "With 9 covariates": rd_row(rd_cov),
}).T
compare["ci_length"] = compare["ci_high"] - compare["ci_low"]
print(f"Counties with outcome and all covariates: {len(dz)}")
print(compare.astype({"N_left": int, "N_right": int}).round(3).to_string())
change = 100 * (compare.loc["With 9 covariates", "ci_length"] / compare.loc["No covariates", "ci_length"] - 1)
print(f"\nChange in the length of the robust CI: {change:.1f}%")

# %% [markdown]
# ### 9.4 การอ่านผลและการตีความ
#
# เมื่อใส่ตัวแปรควบคุม 9 ตัว ค่าประมาณเปลี่ยนจาก -2.409 เป็น -2.473 และ standard error ลดจาก 1.206 เหลือ 1.089 ช่วงความเชื่อมั่นแบบ robust อยู่ระหว่าง -5.206 ถึง -0.366 ความกว้างลดลงร้อยละ 9.8 ค่าประมาณที่เปลี่ยนแปลงน้อยสอดคล้องกับเงื่อนไขว่าตัวแปรควบคุมไม่มีความไม่ต่อเนื่องที่จุดตัด ส่วนช่วงความเชื่อมั่นที่แคบลงสะท้อนความแม่นยำที่เพิ่มขึ้น
#
# ตัวอย่างที่มีข้อมูลครบมีเคาน์ตี 2,779 แห่ง น้อยกว่าตัวอย่างหลัก 4 แห่ง แถวที่ 2 ของตารางแสดงว่าการตัดเคาน์ตีดังกล่าวแทบไม่มีผลต่อค่าประมาณ ความแตกต่างในแถวที่ 3 จึงมาจากการใส่ตัวแปรควบคุม ซึ่งรวมทั้งการปรับผลลัพธ์และการเลือก bandwidth ใหม่ โดย bandwidth เปลี่ยนจาก 6.81 เป็น 6.98 และจำนวนเคาน์ตีภายใน bandwidth เพิ่มจาก 414 เป็น 424 แห่ง
#
# ### 9.5 ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# การใส่ตัวแปรควบคุมไม่สามารถแก้ไขการออกแบบที่ขัดกับข้อสมมติความต่อเนื่องได้ หากค่าประมาณเปลี่ยนไปมากหลังใส่ตัวแปรควบคุม ควรพิจารณาว่าตัวแปรเหล่านั้นมีความไม่ต่อเนื่องที่จุดตัดหรือไม่ แทนที่จะเลือกรายงานเฉพาะผลที่มีตัวแปรควบคุม

# %% [markdown]
# ## 10. การทดสอบความน่าเชื่อถือของการออกแบบ
#
# ข้อสมมติความต่อเนื่องเกี่ยวข้องกับผลลัพธ์ศักยภาพที่สังเกตไม่ได้ จึงทดสอบโดยตรงไม่ได้ อย่างไรก็ตาม ข้อสมมตินี้มีนัยที่ทดสอบกับข้อมูลได้หลายประการ หัวข้อนี้นำเสนอการทดสอบ 4 กลุ่ม และปิดท้ายด้วยการประเมินอิทธิพลของค่าสูงผิดปกติ การทดสอบ 3 กลุ่มแรก ได้แก่ ความหนาแน่น ความสมดุลของตัวแปรก่อนการแทรกแซงและ placebo outcome และจุดตัดหลอก ใช้หลักการอ่านผลเดียวกัน กล่าวคือ การปฏิเสธสมมติฐานเป็นหลักฐานที่ขัดกับการออกแบบ ส่วนการปฏิเสธไม่ได้หมายความเพียงว่าไม่พบหลักฐานดังกล่าว และไม่ได้พิสูจน์ว่าข้อสมมติเป็นจริง สำหรับ donut hole ผลที่ประมาณคือผลที่จุดตัดจริง จึงพิจารณาว่าค่าประมาณเปลี่ยนไปจากผลหลักมากเพียงใด

# %% [markdown]
# ### 10.1 ความหนาแน่นของตัวแปรกำหนดสิทธิ
#
# การทดสอบนี้พิจารณาว่าหน่วยสังเกตปรับคะแนนของตนเพื่อให้อยู่ฝั่งใดฝั่งหนึ่งของจุดตัด (sorting หรือ manipulation) หรือไม่ หากหน่วยสังเกตปรับคะแนนเพื่อให้ได้รับการแทรกแซงได้ จำนวนหน่วยสังเกตที่อยู่เหนือจุดตัดเล็กน้อยมักสูงผิดปกติ สมมติฐานหลักคือความหนาแน่นของตัวแปรกำหนดสิทธิ $f(x)$ ต่อเนื่องที่จุดตัด
#
# $$H_0: \lim_{x \downarrow c} f(x) = \lim_{x \uparrow c} f(x)$$
#
# การทดสอบทวินามแบบแม่นตรง (exact binomial test) ใช้หลักว่า ภายใน window ที่แคบมาก หน่วยสังเกตแต่ละหน่วยควรมีโอกาสอยู่ฝั่งซ้ายหรือฝั่งขวาใกล้เคียงกัน จำนวนหน่วยสังเกตฝั่งขวา $N_{+}$ จึงมีการแจกแจงใกล้เคียงกับทวินามที่มีความน่าจะเป็น 0.5 ส่วนการทดสอบ `rddensity` ประมาณความหนาแน่นแต่ละฝั่งด้วย local polynomial จึงใช้ window ที่กว้างกว่าได้โดยยอมให้ความหนาแน่นมีความชัน
#
# | Stata | Python |
# |---|---|
# | `twoway (histogram X if X<59.1984, freq width(2)) (histogram X if X>=59.1984, freq width(2))` | `ax.hist(...)` โดยสร้างขอบ bin ออกจากจุดตัดทีละฝั่ง |
# | `bitesti 65 35 1/2` | `stats.binomtest(35, 65, 0.5)` |
# | `rddensity X, c(59.1984)` | `rddensity(x, c=C)` |

# %%
width = 2.0
x_all = df[X]
# สร้างขอบ bin จากจุดตัดออกไปแต่ละฝั่ง เพื่อไม่ให้มี bin คร่อมจุดตัดหรือขาดข้อมูลช่วงที่ติดจุดตัด
n_left = int(np.ceil((C - x_all.min()) / width))
n_right = int(np.ceil((x_all.max() - C) / width))
edges_left = C - width * np.arange(n_left, -1, -1)
edges_right = C + width * np.arange(0, n_right + 1)

fig, ax = plt.subplots(figsize=(10, 4.5))
count_left, _, _ = ax.hist(x_all[x_all < C], bins=edges_left, color=BLUE, edgecolor="white", label="Below cutoff")
count_right, _, _ = ax.hist(x_all[x_all >= C], bins=edges_right, color=ORANGE, edgecolor="white", label="At or above cutoff")
ax.axvline(C, color="0.3", linestyle="--", linewidth=1)
ax.set_xlabel("Poverty rate 1960 (%)")
ax.set_ylabel("Number of counties")
ax.set_title("Histogram of the running variable (bin width 2)")
ax.legend()
plt.tight_layout()
plt.show()

print(f"Counties drawn in the histogram: {int(count_left.sum() + count_right.sum())} of {len(df)}")
print(f"Counts in the last three bins below the cutoff:  {count_left[-3:].astype(int).tolist()}")
print(f"Counts in the first three bins above the cutoff: {count_right[:3].astype(int).tolist()}")

rows = []
for w in [0.3, 0.5, 1.0, 2.0]:
    n_lo = int(((df["R"] < 0) & (df["R"] >= -w)).sum())
    n_hi = int(((df["R"] >= 0) & (df["R"] <= w)).sum())
    rows.append([w, n_lo, n_hi, stats.binomtest(n_lo, n_lo + n_hi, 0.5).pvalue])
print("\nExact binomial test of the counts around the cutoff")
print(pd.DataFrame(rows, columns=["half_width", "N_below", "N_above", "p_value"]).round(4).to_string(index=False))

# %%
# ติดตั้งแพ็กเกจ rddensity หากยังไม่มี และข้ามการทดสอบนี้หากติดตั้งไม่สำเร็จ
try:
    if importlib.util.find_spec("rddensity") is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rddensity"])
        importlib.invalidate_caches()
    from rddensity import rddensity
except (ImportError, subprocess.CalledProcessError):
    rddensity = None

if rddensity is None:
    print("rddensity is not installed: the local polynomial density test is skipped.")
    print("To run it, install the package with  pip install rddensity  and run this cell again.")
else:
    dens = rddensity(df[X], c=C)
    print("Local polynomial density test (rddensity)")
    print(f"  density at the cutoff: left = {dens.hat['left']:.5f}, right = {dens.hat['right']:.5f}")
    print(f"  T = {dens.test['t_jk']:.3f}, p-value = {dens.test['p_jk']:.3f}")

# %% [markdown]
# ฮิสโทแกรมแสดงเคาน์ตีครบ 2,804 แห่ง โดยรวมจำนวนเคาน์ตีลดลงเมื่ออัตราความยากจนสูงขึ้น โดย bin ที่ติดจุดตัดฝั่งซ้ายมี 69 แห่งและฝั่งขวามี 56 แห่ง ภาพนี้ไม่แสดงการกระจุกตัวผิดปกติที่ฝั่งใดฝั่งหนึ่ง
#
# ภายในระยะ 1 จุดร้อยละจากจุดตัด มีเคาน์ตีฝั่งซ้าย 35 แห่งและฝั่งขวา 30 แห่ง การทดสอบทวินามให้ p-value เท่ากับ 0.6201 จึงปฏิเสธสมมติฐานว่าโอกาสอยู่แต่ละฝั่งเท่ากันไม่ได้ ผลใน window อื่นให้ข้อสรุปเดียวกัน ทั้งนี้ window ที่กว้างขึ้นมีเคาน์ตีฝั่งซ้ายมากกว่าเนื่องจากความหนาแน่นมีความชันลง การทดสอบทวินามจึงเหมาะกับ window แคบเท่านั้น
#
# การทดสอบ `rddensity` ให้ค่าสถิติเท่ากับ -0.269 และ p-value เท่ากับ 0.788 จึงปฏิเสธสมมติฐานว่าความหนาแน่นต่อเนื่องที่จุดตัดไม่ได้ ซึ่งสอดคล้องกับผลข้างต้น ผลเหล่านี้ไม่แสดงหลักฐานว่ามีการปรับคะแนนรอบจุดตัด นอกจากนี้ Ludwig and Miller (2007) ให้เหตุผลเชิงสถาบันประกอบว่า OEO ใช้อัตราความยากจนที่วัดไว้ก่อนหน้า 5 ปี เคาน์ตีจึงปรับค่าดังกล่าวเพื่อให้ได้รับความช่วยเหลือไม่ได้

# %% [markdown]
# ### 10.2 ความสมดุลของตัวแปรก่อนการแทรกแซงและ placebo outcome
#
# หากหน่วยสังเกต 2 ฝั่งของจุดตัดเปรียบเทียบกันได้ ตัวแปรที่กำหนดขึ้นก่อนการแทรกแซงและผลลัพธ์ที่การแทรกแซงไม่ควรมีผลย่อมไม่มีความไม่ต่อเนื่องที่จุดตัด การทดสอบใช้วิธีเดียวกับผลลัพธ์หลัก โดยเปลี่ยนตัวแปรตามเป็นตัวแปรเหล่านี้ และคำนวณ bandwidth ใหม่สำหรับแต่ละตัวแปร
#
# $$\tau_Z = \lim_{x \downarrow c} E[Z_i \mid X_i = x] - \lim_{x \uparrow c} E[Z_i \mid X_i = x], \qquad H_0: \tau_Z = 0$$
#
# placebo outcome ในที่นี้คืออัตราการตายของผู้มีอายุ 25 ปีขึ้นไป ซึ่งมีอายุเกินกว่าจะได้รับบริการสุขภาพของ Head Start ในวัยเด็ก
#
# | Stata | Python |
# |---|---|
# | `rdrobust census1960_pop X, c(59.1984)` | `rdrobust(z, x, c=C)` |
# | `rdrobust census1960_pop X, c(59.1984) h(9) kernel(uni)` | `rdrobust(z, x, c=C, h=9, kernel="uni")` |
# | `rdrobust mort_age25plus_related_postHS X, c(59.1984) h(9) kernel(uni) vce(hc0)` | `rdrobust(z, x, c=C, h=9, kernel="uni", vce="hc0")` |

# %%
rows = []
for z in Z + PLACEBO:
    d = df.dropna(subset=[z])
    a = rd_row(rdrobust(d[z], d[X], c=C))
    # ที่ h = 9 ใช้วิธีประมาณความแปรปรวนตาม do-file: nearest neighbor สำหรับตัวแปรก่อนการแทรกแซง และ HC0 สำหรับ placebo outcome
    vce_h9 = "hc0" if z in PLACEBO else "nn"
    b = rd_row(rdrobust(d[z], d[X], c=C, h=9, kernel="uni", vce=vce_h9))
    rows.append([z, a["coef"], a["se"], a["p_robust"], a["h_left"], vce_h9, b["coef"], b["se"], b["p_robust"]])
balance = pd.DataFrame(rows, columns=["variable", "coef", "se", "p_robust", "h_mse", "vce_h9", "coef_h9", "se_h9", "p_robust_h9"])
print("RD estimates for pre-treatment covariates and placebo outcomes")
print(balance.round(3).to_string(index=False))
print(f"\nSmallest robust p-value, MSE bandwidth: {balance['p_robust'].min():.3f}")
print(f"Smallest robust p-value, h = 9:         {balance['p_robust_h9'].min():.3f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, var, title, ylab in [
    (axes[0], Y, "Outcome: deaths, ages 5-9", "Deaths per 100,000"),
    (axes[1], "census1960_pop", "Covariate: population", "Persons"),
    (axes[2], "mort_age25plus_related_postHS", "Placebo outcome: deaths, ages 25+", "Deaths per 100,000"),
]:
    d = df.dropna(subset=[var])
    draw_rdplot(ax, rdplot(d[var], d[X], c=C, hide=True), title, C, ylabel=ylab)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# คอลัมน์ `coef` และ `p_robust` ใช้ bandwidth ที่เลือกด้วยเกณฑ์ MSE ของแต่ละตัวแปร ส่วนคอลัมน์ที่ลงท้ายด้วย `h9` ใช้ uniform kernel และ $h = 9$ โดยคอลัมน์ `vce_h9` ระบุวิธีประมาณความแปรปรวนของแต่ละแถว ซึ่งกำหนดตาม do-file กล่าวคือ ตัวแปรก่อนการแทรกแซงใช้วิธี nearest neighbor ซึ่งเป็นค่าเริ่มต้นของคำสั่ง `rdrobust` ส่วน placebo outcome ใช้ HC0 ทั้งนี้ do-file ใช้ตัวแปรในกลุ่มนี้เป็นตัวแปรตามของคำสั่ง `rdrobust` เพียง 2 ตัว คือ `census1960_pop` และ `mort_age25plus_related_postHS` ส่วน notebook นี้ใช้ข้อกำหนดเดียวกันกับตัวแปรก่อนการแทรกแซงอีก 8 ตัวและ placebo outcome อีก 1 ตัว ค่าในคอลัมน์ที่ลงท้ายด้วย `h9` ของ `census1960_pop`, `census1960_pcturban` และ `census1960_pctblack` ตรงกับตารางในสไลด์ HTML ของบทเมื่อใช้แพ็กเกจ `rdrobust` รุ่น 2.1.4 ส่วนรุ่น 2.0.0 ให้ standard error ต่างออกไปเล็กน้อย ตัวแปรทั้ง 11 ตัวมี p-value แบบ robust ตั้งแต่ 0.34 ขึ้นไป จึงไม่พบหลักฐานของความไม่ต่อเนื่องในตัวแปรก่อนการแทรกแซงหรือ placebo outcome
#
# ค่าประมาณที่ $h = 9$ ของอัตราการตายของผู้มีอายุ 25 ปีขึ้นไปจากสาเหตุที่เกี่ยวข้องเท่ากับ 2.204 และจากการบาดเจ็บเท่ากับ 5.697 ค่าประมาณทั้ง 2 ตรงกับ Table III ของ Ludwig and Miller (2007) ส่วน standard error เท่ากับ 5.624 และ 5.426 ขณะที่บทความรายงาน 5.719 และ 6.527 นอกจากนี้ standard error ของตัวแปรหลายตัวมีขนาดใหญ่เมื่อเทียบกับค่าประมาณ เช่น ที่ bandwidth ที่เลือกด้วยเกณฑ์ MSE ค่าประมาณของจำนวนประชากรมีค่าราว 2,970 คน แต่ standard error มีค่าราว 3,540 คน ข้อมูลจึงไม่สามารถปฏิเสธความแตกต่างขนาดปานกลางได้เช่นกัน การทดสอบหลายตัวแปรพร้อมกันยังมีโอกาสพบ p-value ต่ำโดยบังเอิญ จึงควรพิจารณาผลทั้งชุดประกอบกัน
#
# กราฟทั้ง 3 ภาพให้ผลในทิศทางเดียวกับตาราง เส้นของอัตราการตายของเด็กลดลงที่จุดตัด ส่วนเส้นของจำนวนประชากรและเส้นของอัตราการตายของผู้มีอายุ 25 ปีขึ้นไปมีระดับใกล้เคียงกันทั้ง 2 ฝั่ง ทั้งนี้ กราฟใช้พหุนามอันดับที่ 4 กับข้อมูลทั้งฝั่ง จึงใช้ประกอบการพิจารณาเท่านั้น

# %% [markdown]
# ### 10.3 จุดตัดหลอก
#
# การทดสอบนี้ประมาณผลที่จุดซึ่งไม่มีการเปลี่ยนแปลงของการแทรกแซง หากผลลัพธ์เฉลี่ยเปลี่ยนแปลงฉับพลันที่จุดเหล่านี้ด้วย ผลที่จุดตัดจริงอาจสะท้อนความผันผวนของข้อมูล การทดสอบใช้เฉพาะหน่วยสังเกตฝั่งเดียวกับจุดตัดหลอก เพื่อไม่ให้ผลที่จุดตัดจริงเข้ามาเกี่ยวข้อง และใช้ `rdrobust` เลือก bandwidth ใหม่สำหรับแต่ละจุด
#
# | Stata | Python |
# |---|---|
# | `rdrobust Y R if R>0, c(2) kernel(uni) vce(hc0)` | `rdrobust(y, r, c=2, kernel="uni", vce="hc0")` เฉพาะตัวอย่างที่ `R > 0` |

# %%
rows = {}
for fake in [-3, -2, 0, 2, 3]:
    if fake == 0:
        d = main
    else:
        d = main[main["R"] > 0] if fake > 0 else main[main["R"] < 0]
    name = "R = 0 (true cutoff)" if fake == 0 else f"R = {fake:+d}"
    rows[name] = rd_row(rdrobust(d[Y], d["R"], c=fake, kernel="uni", vce="hc0"))
placebo_cut = pd.DataFrame(rows).T.astype({"N_left": int, "N_right": int})
print("Placebo cutoffs (uniform kernel, MSE bandwidth, hc0)")
print(placebo_cut[["coef", "se", "p_robust", "ci_low", "ci_high", "h_left", "N_left", "N_right"]].round(3).to_string())

# %% [markdown]
# ค่าประมาณที่จุดตัดหลอก 4 จุดมีทั้งเครื่องหมายบวกและลบ และ p-value แบบ robust มีค่าตั้งแต่ 0.173 ขึ้นไป จึงไม่พบหลักฐานของความไม่ต่อเนื่องที่จุดเหล่านี้ อย่างไรก็ตาม bandwidth ที่เลือกได้แคบกว่า 2 จุดร้อยละทุกจุด และจำนวนหน่วยสังเกตในแต่ละฝั่งอยู่ระหว่าง 23 ถึง 67 แห่ง ค่าประมาณ 2.976 ที่ `R = -2` มีขนาดใหญ่กว่าค่าประมาณที่จุดตัดจริงในตารางเดียวกันด้วย นอกจากนี้ ค่าประมาณเปลี่ยนแปลงได้มากเมื่อจำนวนหน่วยสังเกตเปลี่ยนเพียงเล็กน้อย เช่น ค่าประมาณที่ `R = +2` ขึ้นอยู่กับรุ่นของแพ็กเกจ `rdrobust` โดยรุ่น 2.1.4 ให้ค่า 0.755 ขณะที่รุ่น 1.3.0 ให้ค่า 0.442 เนื่องจาก bandwidth ที่ต่างกันเพียงทศนิยมตำแหน่งที่ 3 ทำให้จำนวนเคาน์ตีฝั่งขวาต่างกัน 1 แห่ง การทดสอบจึงมีอำนาจ (statistical power) ต่ำ ดังนั้น การที่ปฏิเสธสมมติฐานไม่ได้จึงให้หลักฐานสนับสนุนการออกแบบเพียงเล็กน้อย
#
# แถวของจุดตัดจริงใช้ข้อกำหนดเดียวกับจุดตัดหลอก ได้ค่าประมาณ -2.017 ที่ $h$ เท่ากับ 5.4 และ p-value แบบ robust เท่ากับ 0.105 ผลที่จุดตัดจริงจึงไม่มีนัยสำคัญที่ระดับร้อยละ 10 เมื่อใช้ uniform kernel ร่วมกับ bandwidth ที่เลือกด้วยเกณฑ์ MSE ผลนี้แสดงว่านัยสำคัญทางสถิติของผลหลักขึ้นอยู่กับข้อกำหนดของการประมาณ ทั้งนี้ p-value ดังกล่าวต่างจากค่า 0.002 ที่ $h = 5.237$ ในหัวข้อ 7.4 เนื่องจาก bandwidth ต่างกันทั้ง `h` และ `b` หัวข้อนั้นกำหนด `h` เท่ากับ 5.237 ซึ่งใกล้เคียงกับค่าที่เลือกด้วยเกณฑ์ MSE เมื่อประมาณความแปรปรวนด้วยวิธี nearest neighbor และกำหนด `b` เท่ากับ `h` ส่วนหัวข้อนี้เลือก bandwidth ทั้ง 2 ค่าจากข้อมูลโดยประมาณความแปรปรวนด้วย HC0 จึงได้ `h` เท่ากับ 5.380 และได้ `b` ที่กว้างกว่า `h`
#
# ข้อผิดพลาดที่พบบ่อยคือการทดสอบจุดตัดหลอกด้วยการถดถอยที่ใช้ข้อมูลทั้งฝั่งโดยไม่จำกัด bandwidth วิธีดังกล่าวใช้เส้นตรงประมาณความสัมพันธ์ในช่วงกว้าง ผลที่ได้จึงอาจสะท้อนความโค้งของฟังก์ชันแทนความไม่ต่อเนื่อง

# %% [markdown]
# ### 10.4 Donut hole
#
# การทดสอบ donut hole ตัดหน่วยสังเกตที่อยู่ชิดจุดตัดที่สุดออก แล้วประมาณผลใหม่ หากมีการปรับคะแนน หน่วยสังเกตที่ปรับมักอยู่ชิดจุดตัด การตัดออกจึงแสดงว่าผลขึ้นอยู่กับหน่วยสังเกตกลุ่มนี้มากเพียงใด วิธีนี้ประมาณค่าที่จุดตัดโดยใช้เส้นถดถอยนอกช่วงที่มีข้อมูล (extrapolation) เมื่อช่วงที่ตัดกว้างขึ้น ผลที่ได้จึงขึ้นอยู่กับข้อสมมติเรื่องรูปแบบของฟังก์ชันมากขึ้น
#
# | Stata | Python |
# |---|---|
# | `rdrobust Y R if abs(R)>=0.10, h(9) kernel(uni) vce(hc0)` | `rdrobust(y, r, h=9, kernel="uni", vce="hc0")` เฉพาะตัวอย่างที่ `abs(R) >= 0.10` |

# %%
rows = {}
for radius in [0, 0.10, 0.25, 0.50, 1.00]:
    d = main[main["R"].abs() >= radius]
    row = rd_row(rdrobust(d[Y], d["R"], c=0, h=9, kernel="uni", vce="hc0"))
    row["dropped"] = len(main) - len(d)
    rows[f"|R| >= {radius:.2f}"] = row
donut = pd.DataFrame(rows).T.astype({"N_left": int, "N_right": int, "dropped": int})
print("Donut-hole estimates (uniform kernel, h = 9, hc0)")
print(donut[["dropped", "coef", "se", "p_conv", "p_robust", "ci_low", "ci_high", "N_left", "N_right"]].round(3).to_string())

# %% [markdown]
# เมื่อตัดเคาน์ตีที่อยู่ห่างจากจุดตัดน้อยกว่า 0.10 จุดร้อยละ ซึ่งมี 6 แห่ง ค่าประมาณเปลี่ยนจาก -1.895 เป็น -1.878 ขนาดของผลหลักจึงไม่ได้ขึ้นอยู่กับเคาน์ตีกลุ่มนี้ เมื่อขยายช่วงที่ตัดเป็น 0.25, 0.50 และ 1.00 จุดร้อยละ ค่าประมาณเท่ากับ -1.621, -1.721 และ -1.451 ตามลำดับ ค่าทั้งหมดยังเป็นลบ แต่ standard error เพิ่มขึ้นจนถึง 1.503 และช่วงความเชื่อมั่นครอบคลุมศูนย์ในทุกกรณีที่ตัดเคาน์ตีออก
#
# p-value แบบ robust เปลี่ยนจาก 0.045 เป็น 0.058 เมื่อตัดเคาน์ตีเพียง 6 แห่ง ซึ่งสอดคล้องกับผลในหัวข้อ 6.4 กล่าวคือ ค่าประมาณมีเครื่องหมายลบทุกกรณี แต่ p-value ของกรณีที่ไม่ตัดเคาน์ตีออกและกรณีที่ตัดในช่วง 0.10 จุดร้อยละ มีค่าใกล้ 0.05 ข้อสรุปเรื่องนัยสำคัญที่ระดับร้อยละ 5 จึงเปลี่ยนได้ตามข้อกำหนดของการประมาณ ส่วนกรณีที่ตัดในช่วง 0.25, 0.50 และ 1.00 จุดร้อยละ p-value แบบ robust สูงกว่า 0.10 ทุกกรณี โดยเท่ากับ 0.140, 0.195 และ 0.474 ตามลำดับ

# %% [markdown]
# ### 10.5 อิทธิพลของค่าสูงผิดปกติ
#
# อัตราการตายของเคาน์ตีที่มีประชากรน้อยแปรปรวนสูง ค่าสูงผิดปกติเพียงค่าเดียวจึงอาจมีผลต่อค่าประมาณ โดยเฉพาะเมื่ออยู่ใกล้จุดตัด เซลล์ถัดไประบุเคาน์ตีที่มีอัตราการตายสูงที่สุดภายในระยะ 9 จุดร้อยละจากจุดตัด แล้วประมาณผลใหม่โดยไม่รวมเคาน์ตีนั้น

# %%
extreme = main.loc[main["R"].abs() <= 9, Y].idxmax()
print("Largest outcome within 9 points of the cutoff")
print(main.loc[[extreme], [X, "R", Y, "census1960_pop"]].round(3).to_string(index=False))

without = main.drop(index=extreme)
rows = {}
for name, opts in [("Default (triangular, MSE h, nn)", {}), ("Uniform, h = 9, hc0", {"h": 9, "kernel": "uni", "vce": "hc0"})]:
    rows[name + ", all counties"] = rd_row(rdrobust(main[Y], main[X], c=C, **opts))
    rows[name + ", without it"] = rd_row(rdrobust(without[Y], without[X], c=C, **opts))
print("\nInfluence of the largest outcome")
print(pd.DataFrame(rows).T[["coef", "se", "p_conv", "coef_bc", "p_robust", "ci_low", "ci_high", "h_left"]].round(3).to_string())

# %% [markdown]
# เคาน์ตีที่มีอัตราการตายสูงที่สุดมีค่า 65.1 รายต่อเด็ก 100,000 คน มีประชากรเพียง 3,160 คน และอยู่ต่ำกว่าจุดตัด 1.26 จุดร้อยละ เมื่อไม่รวมเคาน์ตีนี้ ค่าประมาณของ `rdrobust` ที่ใช้ค่าเริ่มต้นเปลี่ยนจาก -2.409 เป็น -1.891 และค่าประมาณที่ $h = 9$ เปลี่ยนจาก -1.895 เป็น -1.225 ค่าประมาณยังเป็นลบทั้ง 2 กรณี แต่ขนาดของผลลดลงราวร้อยละ 22 และร้อยละ 35 ตามลำดับ
#
# standard error ลดลงด้วย ข้อสรุปเรื่องนัยสำคัญของข้อกำหนดเริ่มต้นจึงไม่เปลี่ยนแปลง โดย p-value แบบ robust เท่ากับ 0.035 ส่วนที่ $h = 9$ p-value เพิ่มเป็น 0.069 การวิเคราะห์นี้ไม่ได้เป็นเหตุผลให้ตัดเคาน์ตีดังกล่าวออก เนื่องจากค่าดังกล่าวอาจเกิดขึ้นจริง แต่ชี้ว่าขนาดของผลที่รายงานขึ้นอยู่กับหน่วยสังเกตจำนวนน้อย จึงควรนำเสนอผลทั้ง 2 แบบ

# %% [markdown]
# ## สรุปท้ายบท
#
# บทนี้ใช้ RDD ประเมินผลของความช่วยเหลือในการเขียนข้อเสนอขอทุน Head Start ต่ออัตราการตายของเด็กอายุ 5 ถึง 9 ปี จุดตัดมาจากกติกาของ OEO ที่ช่วยเหลือเคาน์ตีที่ยากจนที่สุด 300 แห่ง ผลต่างค่าเฉลี่ยทั้งตัวอย่างเท่ากับ 0.188 และไม่มีนัยสำคัญทางสถิติ แต่ตีความเป็นผลของความช่วยเหลือไม่ได้ เนื่องจากรวมความแตกต่างด้านความยากจนไว้ด้วย ขณะที่การเปรียบเทียบเฉพาะบริเวณจุดตัดพบว่าอัตราการตายลดลง
#
# local linear regression ที่ $h = 9$ ให้ค่าประมาณ -1.895 ซึ่งตรงกับ Ludwig and Miller (2007) ส่วน `rdrobust` ที่ใช้ค่าเริ่มต้นให้ค่าประมาณ -2.409 และช่วงความเชื่อมั่นแบบ robust ตั้งแต่ -5.462 ถึง -0.099 กรอบ local randomization ให้ผลในทิศทางเดียวกัน ค่าประมาณเป็นลบในทุก bandwidth และทุกข้อกำหนดที่พิจารณา แต่ช่วงความเชื่อมั่นกว้าง และนัยสำคัญที่ระดับร้อยละ 5 ขึ้นอยู่กับ kernel, bandwidth และวิธีประมาณความแปรปรวน นอกจากนี้ ขนาดของผลยังไวต่อเคาน์ตีขนาดเล็กที่มีอัตราการตายสูงผิดปกติ 1 แห่งใกล้จุดตัด
#
# การทดสอบความหนาแน่น ความสมดุลของตัวแปรก่อนการแทรกแซง placebo outcome และจุดตัดหลอกไม่พบหลักฐานที่ขัดกับการออกแบบ ผลดังกล่าวเพิ่มความน่าเชื่อถือ แต่ไม่ได้พิสูจน์ข้อสมมติความต่อเนื่อง เนื่องจากการทดสอบบางส่วนมีอำนาจต่ำ ทั้งนี้ ผลที่ประมาณได้ใช้กับเคาน์ตีที่มีอัตราความยากจนใกล้จุดตัด และเป็นผลของความช่วยเหลือในการเขียนข้อเสนอขอทุน การขยายผลไปยังพื้นที่อื่นหรือการแปลเป็นผลของเงินทุนโดยตรงต้องอาศัยข้อสมมติเพิ่มเติม

# %% [markdown]
# ## แบบฝึกหัดท้ายบท
#
# 1. ประมาณผลที่จุดตัดด้วย `rdrobust` โดยใช้พหุนามอันดับที่ 2 (`p=2`) และเปรียบเทียบ bandwidth ค่าประมาณ และช่วงความเชื่อมั่นแบบ robust กับผลจากพหุนามอันดับที่ 1 อธิบายความแตกต่างด้วยแนวคิดเรื่องความเอนเอียงและความแปรปรวน
# 2. ใช้ `bwselect="cerrd"` แทนเกณฑ์ MSE แล้วอธิบายว่าเหตุใด bandwidth จึงแคบลง และเกณฑ์ใดเหมาะกับการรายงานค่าประมาณ เกณฑ์ใดเหมาะกับการสร้างช่วงความเชื่อมั่น
# 3. ประมาณสมการในหัวข้อที่ 5 ที่ $h = 9$ โดยไม่ใส่ตัวแปร $T_i \times R_i$ เปรียบเทียบค่าประมาณของ $\tau$ และอภิปรายว่าข้อสมมติเรื่องความชันเท่ากันสมเหตุสมผลหรือไม่
# 4. ทดสอบจุดตัดหลอกเพิ่มเติมที่ `R` เท่ากับ -10, -5 และ 5 รายงาน bandwidth และจำนวนหน่วยสังเกตที่ใช้ แล้วอภิปรายอำนาจของการทดสอบ
# 5. ใช้ฟังก์ชัน `permutation_test` กับ window ที่ห่างจากจุดตัดฝั่งละ 1, 1.5 และ 2 จุดร้อยละ รายงานจำนวนเคาน์ตี ผลต่างค่าเฉลี่ย และ p-value แล้วอภิปรายว่าผลขึ้นอยู่กับความกว้างของ window เพียงใด

# %% [markdown]
# ## เอกสารอ้างอิง
#
# Angrist, J. D., & Pischke, J.-S. (2009). *Mostly harmless econometrics: An empiricist's companion*. Princeton University Press.
#
# Cattaneo, M. D., Keele, L., & Titiunik, R. (2023). A guide to regression discontinuity designs in medical applications. *Statistics in Medicine, 42*(24), 4484–4513. https://doi.org/10.1002/sim.9861
#
# Cattaneo, M. D., & Titiunik, R. (2021, July). *RD designs (Parts I and II)* [Stata do-file]. NBER Summer Institute Methods Lectures. https://rdpackages.github.io/
#
# Ludwig, J., & Miller, D. L. (2007). Does Head Start improve children's life chances? Evidence from a regression discontinuity design. *The Quarterly Journal of Economics, 122*(1), 159–208. https://doi.org/10.1162/qjec.122.1.159
