# MIT License
# Copyright (c) 2026 Tiraphap Fakthong
# See LICENSE file for full license text.

# %% [markdown]
# # บทที่ 1 ภาพรวมแนวคิดและแบบจำลองเชิงเส้น (Overview Concepts and Linear Models)
#
# **EC627 เศรษฐมิติจุลภาค (Microeconometrics)** · รศ.ดร.ถิรภาพ ฟักทอง · คณะเศรษฐศาสตร์ มหาวิทยาลัยธรรมศาสตร์
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap1_OLS.ipynb)

# %% [markdown]
# ## วัตถุประสงค์ของบท
#
# บทนี้ใช้ข้อมูลค่าใช้จ่ายทางการแพทย์ของผู้สูงอายุ เพื่อทบทวนการวิเคราะห์ถดถอยเชิงเส้นในงานเศรษฐมิติจุลภาคตั้งแต่ต้นจนจบ เมื่อเรียนจบบท นักศึกษาสามารถสรุปลักษณะของข้อมูลระดับบุคคล ที่มีการกระจายเบ้มากได้ สามารถประมาณแบบจำลองในรูประดับ (levels) ซึ่งใช้ค่าใช้จ่ายในหน่วยดอลลาร์เป็นตัวแปรตามโดยไม่แปลงค่า และในรูป log พร้อม robust standard error ได้ และสามารถแปลความหมายของสัมประสิทธิ์ ในหน่วยที่เหมาะสมได้
#
# นอกจากนี้ นักศึกษาสามารถทดสอบสมมติฐานเชิงเส้น วินิจฉัยการระบุแบบจำลอง พยากรณ์ค่าใช้จ่ายในหน่วยดอลลาร์จากแบบจำลอง log และใช้น้ำหนักการสุ่มตัวอย่างได้ ตลอดจนสามารถอธิบายได้ว่า ผลแต่ละส่วนขึ้นกับข้อสมมติใด

# %% [markdown]
# ## ข้อมูลและแหล่งอ้างอิงหลัก
#
# ข้อมูลของบทนี้มาจาก Medical Expenditure Panel Survey (MEPS) ของสหรัฐอเมริกา ปี 2003 หน่วยสังเกตคือบุคคลอายุ 65 ปีขึ้นไปที่มีสิทธิในโครงการ Medicare จำนวน 3,064 คน โครงการ Medicare ไม่ครอบคลุมค่าใช้จ่ายบางรายการ เช่น ส่วนร่วมจ่าย และค่ายาตามใบสั่งแพทย์ ในช่วงเวลาที่เก็บข้อมูล ผู้มีสิทธิส่วนหนึ่งจึงซื้อประกันสุขภาพเสริมจากภาคเอกชน คำถามหลักของบทคือ ค่าใช้จ่ายทางการแพทย์ต่อปีของผู้ที่มีประกันเสริม ต่างจากของผู้ที่ไม่มีประกันเสริมเพียงใด
#
# | ตัวแปร | ความหมาย | ชนิด |
# | --- | --- | --- |
# | `totexp` | ค่าใช้จ่ายทางการแพทย์รวมต่อปี (ดอลลาร์) | ต่อเนื่อง มีค่าศูนย์ |
# | `ltotexp` | ลอการิทึมธรรมชาติของ `totexp` เฉพาะผู้ที่มีค่าใช้จ่ายมากกว่าศูนย์ | ต่อเนื่อง |
# | `posexp` | มีค่า 1 เมื่อค่าใช้จ่ายมากกว่าศูนย์ | ตัวแปรหุ่น (dummy variable) |
# | `suppins` | มีค่า 1 เมื่อมีประกันสุขภาพเสริมของเอกชน | ตัวแปรหุ่น |
# | `phylim` | มีค่า 1 เมื่อมีข้อจำกัดด้านการทำงานของร่างกาย (functional limitation) | ตัวแปรหุ่น |
# | `actlim` | มีค่า 1 เมื่อมีข้อจำกัดในการทำกิจกรรม (activity limitation) | ตัวแปรหุ่น |
# | `totchr` | จำนวนโรคเรื้อรัง | จำนวนนับ |
# | `age` | อายุ (ปี) | จำนวนเต็ม |
# | `female` | มีค่า 1 เมื่อเป็นเพศหญิง | ตัวแปรหุ่น |
# | `income` | รายได้ครัวเรือนต่อปี (พันดอลลาร์) | ต่อเนื่อง |
# | `educyr` | จำนวนปีการศึกษา | จำนวนเต็ม |
# | `famsze` | จำนวนสมาชิกในครอบครัว | จำนวนนับ |
#
# เนื้อหาของบทอ้างอิง Cameron and Trivedi (2009, บทที่ 3) เป็นหลัก ส่วนประเด็นการตีความสัมประสิทธิ์ในเชิงสาเหตุอ้างอิง Angrist and Pischke (2009, บทที่ 3)

# %% [markdown]
# ## ขอบเขตของ notebook
#
# Notebook นี้ครอบคลุมการวิเคราะห์ของสไลด์บรรยาย (ไฟล์ PDF) บทที่ 1 ส่วนที่ 2 (Linear Models) ได้แก่ สถิติพรรณนา การถดถอยในรูประดับและรูป log การทดสอบสมมติฐาน การวินิจฉัยแบบจำลอง การพยากรณ์ และน้ำหนักการสุ่มตัวอย่าง รวมทั้งตัวอย่าง interaction และผลส่วนเพิ่มจาก do-file ของบท
#
# เนื้อหาส่วนที่ 1 ของสไลด์บรรยาย ซึ่งว่าด้วยแบบจำลองเชิงโครงสร้าง ความเป็นตัวแปรภายนอก และการระบุค่าพารามิเตอร์ เป็นเนื้อหาเชิงทฤษฎี จึงไม่มีการคำนวณใน notebook ส่วนการประมาณผลของขนาดครอบครัว รวมครอบครัวที่มีสมาชิก 5 คนขึ้นไปเป็นกลุ่มเดียวเช่นเดียวกับ do-file ด้วยเหตุผลที่อธิบายไว้ในหัวข้อที่ 5 นอกจากนี้ notebook แสดงตารางและกราฟในเซลล์ โดยไม่ส่งออกเป็นไฟล์ LaTeX หรือไฟล์ภาพ สำหรับการจำลองข้อมูลในหัวข้อที่ 6 ตัวเลขสุ่มของ Python และ Stata เป็นคนละชุดกัน ผลจึงเทียบกันได้ในเชิงขนาดและทิศทางเท่านั้น

# %% [markdown]
# ## วิธีใช้งานบน Google Colab
#
# ให้รันเซลล์ตามลำดับจากบนลงล่าง โดยเลือกเมนู Runtime แล้วเลือก Run all หรือกด Shift และ Enter ทีละเซลล์ เซลล์โค้ดแรกตรวจว่ามีแพ็กเกจ `openpyxl` ซึ่งใช้อ่านไฟล์ Excel หรือไม่ และติดตั้งให้เมื่อยังไม่มี ส่วนเซลล์อ่านข้อมูลดาวน์โหลดไฟล์จาก repository ของวิชาโดยอัตโนมัติ เมื่อไม่พบไฟล์ในเครื่อง หากการดาวน์โหลดไม่สำเร็จ ให้อัปโหลดไฟล์ `Chap1_data.xlsx` ผ่านแถบ Files ทางซ้ายของหน้าจอ แล้วรันเซลล์อ่านข้อมูลอีกครั้ง

# %%
import importlib.util
import subprocess
import sys

# ติดตั้งแพ็กเกจที่ Google Colab ยังไม่มีให้ หากมีอยู่แล้วจะข้ามขั้นตอนนี้
for _pkg in ["openpyxl"]:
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
import statsmodels.formula.api as smf
from scipy import stats
from scipy.optimize import minimize_scalar
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 130)

# %%
df = pd.read_excel(data_path("Chap1_data.xlsx"))
print("Observations and variables:", df.shape)

# %% [markdown]
# ## 1. ข้อมูลและสถิติพรรณนา
#
# ### 1.1 สถิติสรุปของตัวแปรหลัก
#
# การตรวจลักษณะของข้อมูลเป็นขั้นตอนแรกของงานเชิงประจักษ์ เนื่องจากข้อมูลระดับบุคคลมักมีค่าศูนย์ ค่าผิดปกติ (outlier) และค่าสูญหาย (missing value) ลักษณะดังกล่าวกำหนดทั้งรูปแบบของแบบจำลอง และขนาดตัวอย่างที่ใช้ได้จริง
#
# **คำสั่งที่ใช้**
#
# | Stata | Python |
# | --- | --- |
# | `summarize varlist` | `df[vars].agg(["count", "mean", "std", "min", "max"])` |
# | `tabulate income if income <= 0` | `df.loc[df["income"] <= 0, "income"].value_counts()` |
#
# **การอ่านผล** คอลัมน์ Obs แสดงจำนวนค่าสังเกตที่ไม่สูญหาย ค่าเฉลี่ยของตัวแปรหุ่นเท่ากับสัดส่วนของผู้ที่มีค่าเป็น 1 ส่วนเบี่ยงเบนมาตรฐานใช้ตัวหาร $N-1$ ทั้งใน Stata และ pandas

# %%
summary_vars = ["totexp", "ltotexp", "posexp", "suppins", "phylim", "actlim", "totchr", "age", "female", "income"]
summary = df[summary_vars].agg(["count", "mean", "std", "min", "max"]).T
summary.columns = ["Obs", "Mean", "Std. Dev.", "Min", "Max"]
summary["Obs"] = summary["Obs"].astype(int)
print(summary.round(4).to_string())

print("\nIncome not above zero (thousand dollars):")
print(df.loc[df["income"] <= 0, "income"].value_counts().sort_index().to_string())

# %% [markdown]
# **การตีความผล** ตัวอย่างมี 3,064 คน แต่ `ltotexp` มีเพียง 2,955 ค่า เนื่องจากมี 109 คนที่ไม่มีค่าใช้จ่ายทางการแพทย์ และลอการิทึมของศูนย์ไม่มีนิยาม แบบจำลอง log ในบทนี้จึงอธิบายเฉพาะผู้ที่มีค่าใช้จ่ายมากกว่าศูนย์ ผู้มีประกันเสริมคิดเป็นร้อยละ 58.1 ของตัวอย่าง ผู้มีข้อจำกัดด้านการทำงานของร่างกายคิดเป็นร้อยละ 42.6 และจำนวนโรคเรื้อรังเฉลี่ยอยู่ที่ 1.75 โรคต่อคน
#
# รายได้มีหน่วยเป็นพันดอลลาร์ ค่าเฉลี่ยจึงหมายถึง 22,475 ดอลลาร์ต่อปี ทั้งนี้ มี 87 คนที่รายงานรายได้เป็นศูนย์ และ 1 คนที่มีรายได้ติดลบ ผู้วิเคราะห์จึงไม่ควรใช้ลอการิทึมของรายได้โดยไม่พิจารณาค่าสังเกต 88 คนนี้ก่อน

# %% [markdown]
# ### 1.2 การกระจายของค่าใช้จ่ายและผลของการใช้ log
#
# ค่าใช้จ่ายทางการแพทย์มักมีการกระจายเบ้ขวา กล่าวคือ คนส่วนใหญ่มีค่าใช้จ่ายไม่สูง แต่คนจำนวนน้อยมีค่าใช้จ่ายสูงมาก ความเบ้ (skewness) และความโด่ง (kurtosis) ใช้วัดลักษณะดังกล่าว โดยมีนิยามดังนี้
#
# $$ \text{skewness} = \frac{m_3}{m_2^{3/2}}, \qquad \text{kurtosis} = \frac{m_4}{m_2^{2}}, \qquad m_r = \frac{1}{N}\sum_{i=1}^{N}(x_i-\bar{x})^r $$
#
# การแจกแจงปกติมีความเบ้เท่ากับ 0 และมีความโด่งเท่ากับ 3
#
# **คำสั่งที่ใช้**
#
# | Stata | Python |
# | --- | --- |
# | `summarize totexp, detail` | `np.percentile(x, probs, method="averaged_inverted_cdf")` |
# | `tabstat totexp ltotexp, stat(count mean p50 sd skew kurt) col(stat)` | `stats.skew(x)` และ `stats.kurtosis(x, fisher=False)` |
#
# **ข้อควรระวัง** คำสั่ง `.kurt()` ของ pandas รายงานความโด่งส่วนเกิน (excess kurtosis) ซึ่งหักค่า 3 ออกแล้ว และปรับค่าตามขนาดตัวอย่าง ตัวเลขจึงต่างจาก Stata นอกจากนี้ เปอร์เซ็นไทล์มีนิยามหลายแบบ notebook นี้ใช้นิยามเดียวกับ `summarize, detail`

# %%
def stata_percentile(x, probs):
    """เปอร์เซ็นไทล์ตามนิยามของ summarize, detail ใน Stata"""
    return np.percentile(np.asarray(x, dtype=float), probs, method="averaged_inverted_cdf")


def moments(x):
    """จำนวนข้อมูล ค่าเฉลี่ย มัธยฐาน ส่วนเบี่ยงเบนมาตรฐาน ความเบ้ และความโด่ง (การแจกแจงปกติมีความโด่ง 3)"""
    x = x.dropna()
    return pd.Series({
        "N": len(x), "mean": x.mean(), "p50": x.median(), "sd": x.std(),
        "skewness": stats.skew(x), "kurtosis": stats.kurtosis(x, fisher=False),
    })


probs = [1, 5, 10, 25, 50, 75, 90, 95, 99]
detail = pd.DataFrame({"percentile": probs, "totexp": stata_percentile(df["totexp"], probs)})
print("Percentiles of totexp")
print(detail.to_string(index=False))

print("\nMoments of expenditure in levels and in logs")
print(pd.DataFrame({v: moments(df[v]) for v in ["totexp", "ltotexp"]}).T.round(4).to_string())

# %% [markdown]
# **การตีความผล** ค่าเฉลี่ยของ `totexp` เท่ากับ 7,030.89 ดอลลาร์ ซึ่งสูงกว่ามัธยฐานที่ 3,134.50 ดอลลาร์มากกว่า 2 เท่า ตารางเปอร์เซ็นไทล์แสดงว่า ผู้มีค่าใช้จ่ายสูงสุดร้อยละ 10 มีค่าใช้จ่ายตั้งแต่ 17,050 ดอลลาร์ขึ้นไป และผู้มีค่าใช้จ่ายสูงสุดร้อยละ 1 มีค่าใช้จ่ายตั้งแต่ 62,346 ดอลลาร์ขึ้นไป ความเบ้เท่ากับ 4.17 และความโด่งเท่ากับ 26.27 ค่าเฉลี่ยจึงได้รับอิทธิพลจากผู้ที่มีค่าใช้จ่ายสูงมากจำนวนน้อย เมื่อแปลงเป็น log ความเบ้ลดลงเหลือ -0.39 และความโด่งลดลงเหลือ 3.84 การกระจายของ `ltotexp` จึงใกล้เคียงการแจกแจงปกติมากกว่า แต่ยังไม่ใช่การแจกแจงปกติ
#
# การใช้ log มีเหตุผลหลักจากความสัมพันธ์เชิงสัดส่วน และจากการลดอิทธิพลของค่าที่สูงมาก ทั้งนี้ การแจกแจงปกติของตัวแปรตามมิใช่เงื่อนไขที่ทำให้ตัวประมาณค่า OLS ไม่เอนเอียง (unbiased)

# %% [markdown]
# ### 1.3 ตารางไขว้
#
# ตารางไขว้ (cross tabulation) แสดงความสัมพันธ์ระหว่างตัวแปรกลุ่ม การทดสอบ chi-squared ของ Pearson ใช้ตรวจสมมติฐานหลักว่า ตัวแปร 2 ตัวเป็นอิสระต่อกัน โดยเทียบความถี่ที่พบ $O_{jk}$ กับความถี่คาดหมาย $E_{jk}$ ภายใต้สมมติฐานหลัก
#
# $$ \chi^2 = \sum_{j}\sum_{k}\frac{(O_{jk}-E_{jk})^2}{E_{jk}}, \qquad E_{jk} = \frac{N_{j\cdot}N_{\cdot k}}{N} $$
#
# การแจกแจง chi-squared ของค่าสถิตินี้เป็นการประมาณที่ใช้ได้เมื่อตัวอย่างมีขนาดใหญ่ และค่าสังเกตเป็นอิสระต่อกัน
#
# **คำสั่งที่ใช้**
#
# | Stata | Python |
# | --- | --- |
# | `table female totchr` | `pd.crosstab(df["female"], df["totchr"])` |
# | `table female totchr suppins` | `pd.crosstab([df["suppins"], df["female"]], df["totchr"])` |
# | `table female, contents(N totchr mean totchr sd totchr p50 totchr)` | `df.groupby("female")["totchr"].agg([...])` |
# | `tabulate female suppins, row col chi2` | `stats.chi2_contingency(counts, correction=False)` |
#
# คำสั่ง `chi2_contingency` ใช้ค่าปรับของ Yates กับตารางขนาด 2 คูณ 2 เป็นค่าเริ่มต้น จึงต้องกำหนด `correction=False` เพื่อให้ได้ค่าสถิติของ Pearson ตามที่ Stata รายงาน
#
# **การอ่านผล** ร้อยละตามแถว (row percentage) ใช้จำนวนคนของแต่ละเพศเป็นฐาน จึงบอกสัดส่วนผู้มีประกันเสริมภายในเพศเดียวกัน ส่วนร้อยละตามคอลัมน์ (column percentage) ใช้จำนวนคนของแต่ละสถานะประกันเป็นฐาน จึงบอกสัดส่วนของเพศภายในกลุ่มที่มีสถานะประกันเดียวกัน

# %%
print("Frequencies: female by number of chronic problems")
print(pd.crosstab(df["female"], df["totchr"]).to_string())

print("\nFrequencies by supplementary insurance, gender and chronic problems")
print(pd.crosstab([df["suppins"], df["female"]], df["totchr"]).to_string())

print("\nChronic problems by gender")
print(df.groupby("female")["totchr"].agg(["count", "mean", "std", "median"]).round(4).to_string())

print("\nChronic problems by gender and supplementary insurance")
print(df.groupby(["female", "suppins"])["totchr"].agg(["count", "mean"]).round(4).to_string())

# %%
counts = pd.crosstab(df["female"], df["suppins"])
print("Frequencies: female by suppins")
print(counts.to_string())
print("\nRow percentages")
print((100 * counts.div(counts.sum(axis=1), axis=0)).round(2).to_string())
print("\nColumn percentages")
print((100 * counts.div(counts.sum(axis=0), axis=1)).round(2).to_string())

chi2, pval, dof, _ = stats.chi2_contingency(counts, correction=False)
print(f"\nPearson chi2({dof}) = {chi2:.4f}   Pr = {pval:.4f}")

# %% [markdown]
# **การตีความผล** ผู้หญิงมีโรคเรื้อรังเฉลี่ย 1.82 โรค ส่วนผู้ชายมีเฉลี่ย 1.66 โรค เมื่อแยกตามสถานะประกัน ผู้ชายที่มีประกันเสริมมีโรคเรื้อรังเฉลี่ย 1.74 โรค สูงกว่าผู้ชายที่ไม่มีประกันเสริม ซึ่งมีเฉลี่ย 1.53 โรค ขณะที่ค่าเฉลี่ยของผู้หญิงทั้ง 2 กลุ่มใกล้เคียงกันที่ 1.84 และ 1.80 โรคตามลำดับ ผู้ชายมีประกันเสริมร้อยละ 62.11 และผู้หญิงมีประกันเสริมร้อยละ 55.24 ค่าสถิติ chi-squared เท่ากับ 14.50 และค่า p (p-value) เท่ากับ 0.0001 จึงปฏิเสธสมมติฐานที่ว่า เพศกับการมีประกันเสริมเป็นอิสระต่อกัน ที่ระดับนัยสำคัญ 0.01 ผลนี้ชี้ว่า ผู้มีและผู้ไม่มีประกันเสริมมีลักษณะพื้นฐานต่างกัน การเปรียบเทียบค่าใช้จ่ายของกลุ่มทั้ง 2 โดยตรงจึงรวมผลของลักษณะอื่นไว้ด้วย

# %% [markdown]
# ### 1.4 กราฟความหนาแน่นแบบ kernel
#
# กราฟความหนาแน่นแบบ kernel แสดงรูปร่างของการกระจาย โดยไม่ต้องกำหนดรูปแบบการแจกแจงล่วงหน้า ตัวประมาณค่ามีรูปดังนี้
#
# $$ \hat{f}(x_0) = \frac{1}{Nh}\sum_{i=1}^{N} K\!\left(\frac{x_i-x_0}{h}\right), \qquad h = \frac{0.9\,\min(s,\ \text{IQR}/1.349)}{N^{1/5}} $$
#
# โดย $K(\cdot)$ คือฟังก์ชัน kernel แบบ Epanechnikov ซึ่งให้น้ำหนักมากแก่ค่าสังเกตที่อยู่ใกล้ $x_0$ ส่วน $h$ คือ bandwidth ซึ่งกำหนดความเรียบของเส้นกราฟ ค่า $h$ ที่สูงทำให้เส้นเรียบขึ้น แต่อาจบดบังรายละเอียดของการแจกแจง สูตรของ $h$ ข้างต้นเป็นค่าเริ่มต้นของ `kdensity` ใน Stata เซลล์ถัดไปเขียนสูตรนี้โดยตรง
#
# | Stata | Python |
# | --- | --- |
# | `kdensity totexp if posexp==1, generate(kx1 kd1) n(500)` | `kdensity(pos["totexp"])` ที่นิยามในเซลล์ |
# | `graph twoway (line kd1 kx1) if kx1 < 40000, name(levels)` | `axes[0].plot(kx1[kx1 < 40000], kd1[kx1 < 40000])` |
#
# **ข้อควรระวัง** การประมาณความหนาแน่นต้องใช้ข้อมูลทุกค่าก่อน แล้วจึงจำกัดช่วงที่แสดงในกราฟ หากตัดข้อมูลที่เกิน 40,000 ดอลลาร์ออกก่อนประมาณ เส้นกราฟจะเป็นความหนาแน่นของข้อมูลที่ตัดปลาย มิใช่ของข้อมูลทั้งหมด

# %%
def kdensity(x, n_points=500):
    """Kernel density แบบ Epanechnikov พร้อม bandwidth ตามค่าเริ่มต้นของ kdensity ใน Stata"""
    x = np.asarray(x, dtype=float)
    q25, q75 = stata_percentile(x, [25, 75])
    h = 0.9 * min(x.std(ddof=1), (q75 - q25) / 1.349) * len(x) ** (-1 / 5)
    grid = np.linspace(x.min() - h, x.max() + h, n_points)
    z = (grid[:, None] - x[None, :]) / h
    weight = np.where(np.abs(z) < np.sqrt(5), 0.75 * (1 - z**2 / 5) / np.sqrt(5), 0.0)
    return grid, weight.mean(axis=1) / h, h


pos = df[df["totexp"] > 0].copy()
kx1, kd1, h1 = kdensity(pos["totexp"])
kx2, kd2, h2 = kdensity(pos["ltotexp"])
print(f"Bandwidth: levels = {h1:.4f}, logs = {h2:.4f}")
print(f"Share of positive expenditures below 40,000 dollars: {(pos['totexp'] < 40000).mean():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(kx1[kx1 < 40000], kd1[kx1 < 40000], color="tab:blue")
axes[0].set(title="Levels", xlabel="Total medical expenditure (dollars)", ylabel="Density")
axes[1].plot(kx2[kx2 < np.log(40000)], kd2[kx2 < np.log(40000)], color="tab:blue")
axes[1].set(title="Logs", xlabel="ln(total medical expenditure)", ylabel="Density")
plt.tight_layout()
plt.show()

# %% [markdown]
# **การตีความผล** ค่า bandwidth เท่ากับ 818.24 ดอลลาร์สำหรับ `totexp` และ 0.22 สำหรับ `ltotexp` กราฟด้านซ้ายแสดงว่า ค่าใช้จ่ายกระจุกตัวในช่วงต่ำ และมีปลายด้านขวายาว ส่วนกราฟด้านขวามีรูปร่างใกล้สมมาตร โดยมีจุดสูงสุดอยู่ที่ประมาณ 8.3 ซึ่งเทียบเท่าค่าใช้จ่ายประมาณ 3,900 ดอลลาร์ ผู้มีค่าใช้จ่ายต่ำกว่า 40,000 ดอลลาร์คิดเป็นร้อยละ 97.1 ของผู้มีค่าใช้จ่ายมากกว่าศูนย์ การจำกัดแกนนอนจึงตัดเพียงส่วนปลายของกราฟออก

# %% [markdown]
# ## 2. การถดถอยเชิงเส้นในรูป log
#
# ### 2.1 ตัวประมาณค่า OLS และ robust standard error
#
# การถดถอยเชิงเส้นอธิบายค่าเฉลี่ยมีเงื่อนไข (conditional mean) ของตัวแปรตาม เมื่อกำหนดค่าของตัวแปรอธิบาย แบบจำลองและตัวประมาณค่า OLS มีรูปดังนี้
#
# $$ y_i = \mathbf{x}_i'\boldsymbol{\beta} + u_i, \qquad \hat{\boldsymbol{\beta}} = \left(\sum_i \mathbf{x}_i\mathbf{x}_i'\right)^{-1}\sum_i \mathbf{x}_i y_i $$
#
# **ข้อสมมติ** ตัวประมาณค่า OLS อาศัยข้อสมมติ 3 ข้อ แต่ละข้อมีบทบาทต่างกัน จึงควรแยกพิจารณา
#
# 1. ความเป็นตัวแปรภายนอก (exogeneity) กำหนดให้ $E(u_i\mid\mathbf{x}_i)=0$ ข้อนี้ทำให้ $\hat{\boldsymbol{\beta}}$ ไม่เอนเอียง และเป็นข้อที่จำเป็นต่อการตีความเชิงสาเหตุ
# 2. ความแปรปรวนคงที่ (homoskedasticity) กำหนดให้ $\mathrm{Var}(u_i\mid\mathbf{x}_i)=\sigma^2$
# 3. ค่าคลาดเคลื่อนของค่าสังเกตต่างหน่วยไม่มีสหสัมพันธ์กัน
#
# นอกจากนี้ ตัวแปรอธิบายต้องไม่มีความสัมพันธ์เชิงเส้นต่อกันอย่างสมบูรณ์ (perfect multicollinearity) มิฉะนั้น เมทริกซ์ในสูตรของ $\hat{\boldsymbol{\beta}}$ จะไม่มีเมทริกซ์ผกผัน
#
# ข้อสมมติที่ 2 และที่ 3 กำหนดสูตรของ standard error แต่ไม่เกี่ยวกับความไม่เอนเอียงของ $\hat{\boldsymbol{\beta}}$ เมื่อข้อ 2 ไม่เป็นจริง สูตรปกติของ standard error จะใช้ไม่ได้ จึงใช้ตัวประมาณค่าความแปรปรวนของ $\hat{\boldsymbol{\beta}}$ ที่ยังใช้ได้ แม้ค่าคลาดเคลื่อนมีความแปรปรวนไม่คงที่ ดังนี้
#
# $$ \hat{V}_{\text{robust}} = \frac{N}{N-K}\,(\mathbf{X}'\mathbf{X})^{-1}\left(\sum_i \hat{u}_i^2\,\mathbf{x}_i\mathbf{x}_i'\right)(\mathbf{X}'\mathbf{X})^{-1} $$
#
# โดย $N$ คือจำนวนค่าสังเกต $K$ คือจำนวนพารามิเตอร์รวมค่าคงที่ ซึ่งเท่ากับ 8 ในแบบจำลองหลักของบท และ $\hat{u}_i=y_i-\mathbf{x}_i'\hat{\boldsymbol{\beta}}$ คือ residual หรือส่วนต่างระหว่างค่าที่สังเกตได้กับค่าพยากรณ์ สูตรนี้ตรงกับ `vce(robust)` ของ Stata และตัวเลือก `HC1` ของ statsmodels หากข้อ 3 ไม่เป็นจริงภายในกลุ่ม เช่น บุคคลในครัวเรือนหรือหมู่บ้านเดียวกัน ต้องใช้ cluster-robust standard error ซึ่งรวมผลคูณของค่าคลาดเคลื่อนภายในกลุ่มเข้าไปด้วย ดังนี้
#
# $$ \hat{V}_{\text{cluster}} = \frac{G}{G-1}\,\frac{N-1}{N-K}\,(\mathbf{X}'\mathbf{X})^{-1}\left(\sum_{g=1}^{G} \mathbf{X}_g'\hat{\mathbf{u}}_g\hat{\mathbf{u}}_g'\mathbf{X}_g\right)(\mathbf{X}'\mathbf{X})^{-1} $$
#
# โดย $G$ คือจำนวนกลุ่ม สูตรนี้ตรงกับ `vce(cluster id)` ของ Stata และ `cov_type="cluster"` ของ statsmodels ข้อมูลของบทนี้มีรหัสบุคคล `dupersid` ซึ่งเลข 5 หลักแรกซ้ำกันใน 700 กลุ่ม ส่วนใหญ่เป็นชายและหญิงที่รายงานขนาดครอบครัวเท่ากัน จึงน่าจะอยู่ในที่อยู่อาศัยเดียวกัน เมื่อใช้ cluster-robust standard error ตามรหัสดังกล่าว standard error ของ `suppins` ในแบบจำลองหลักเปลี่ยนจาก 0.0466 เป็น 0.0479 ข้อสรุปจึงไม่เปลี่ยน บทนี้รายงานแบบ robust ตามสไลด์บรรยาย (ไฟล์ PDF) หน้า 21 ทั้งนี้ เลขหน้าของสไลด์บรรยายใน notebook นี้หมายถึงไฟล์ `627 Chap 1-2.pdf` เว้นแต่ระบุไว้เป็นอย่างอื่น

# %% [markdown]
# ### 2.2 สหสัมพันธ์ระหว่างตัวแปร
#
# สหสัมพันธ์ (correlation) วัดความสัมพันธ์เชิงเส้นของตัวแปรทีละคู่ โดยไม่ได้ควบคุมตัวแปรอื่น คำสั่ง `correlate` ของ Stata ใช้เฉพาะค่าสังเกตที่มีข้อมูลครบทุกตัวแปรในรายการ ส่วน `.corr()` ของ pandas ใช้ข้อมูลเท่าที่มีในแต่ละคู่ จึงต้องตัดแถวที่มีค่าสูญหายออกก่อน เพื่อให้ทุกคู่คำนวณจากตัวอย่างเดียวกัน
#
# | Stata | Python |
# | --- | --- |
# | `correlate ltotexp suppins ... income` | `df[vars].dropna().corr()` |

# %%
xvars = ["suppins", "phylim", "actlim", "totchr", "age", "female", "income"]
complete = df[["ltotexp"] + xvars].dropna()
print("Observations used:", len(complete))
corr = complete.corr()
print(corr.where(np.tril(np.ones(corr.shape, dtype=bool))).to_string(na_rep="", float_format="%.4f"))

# %% [markdown]
# **การตีความผล** ตัวแปรที่มีสหสัมพันธ์กับ `ltotexp` สูงที่สุดคือ `totchr` ที่ 0.43 รองลงมาคือ `phylim` และ `actlim` ที่ 0.29 ทั้ง 2 ตัว ส่วน `income` มีสหสัมพันธ์เพียง 0.002 ทั้งนี้ `phylim` กับ `actlim` มีสหสัมพันธ์กัน 0.59 ซึ่งทำให้การแยกผลของตัวแปรทั้ง 2 มีความแม่นยำลดลง แต่ไม่ได้ทำให้ตัวประมาณค่าเอนเอียง

# %% [markdown]
# ### 2.3 แบบจำลองค่าใช้จ่ายในรูป log
#
# แบบจำลองหลักของบทมีรูปดังนี้
#
# $$ \ln(\text{totexp}_i) = \beta_0 + \beta_1\text{suppins}_i + \beta_2\text{phylim}_i + \beta_3\text{actlim}_i + \beta_4\text{totchr}_i + \beta_5\text{age}_i + \beta_6\text{female}_i + \beta_7\text{income}_i + u_i $$
#
# **คำสั่งที่ใช้**
#
# | Stata | Python |
# | --- | --- |
# | `regress y x1 x2, vce(robust)` | `sm.OLS(y, X).fit(cov_type="HC1", use_t=True)` |
# | `_cons` | `sm.add_constant(X)` ซึ่งเพิ่มคอลัมน์ `const` |
# | `ereturn list` | คุณสมบัติของผลลัพธ์ เช่น `reg1.rsquared`, `reg1.llf`, `reg1.nobs` |
#
# ค่า `use_t=True` กำหนดให้ค่า p และช่วงความเชื่อมั่นใช้การแจกแจง $t$ ที่มีองศาอิสระ (degrees of freedom) เท่ากับ $N-K$ ตามแนวปฏิบัติของ Stata หากไม่กำหนด statsmodels จะใช้การแจกแจงปกติเมื่อเลือก robust standard error
#
# **การอ่านผล** คอลัมน์ coef คือค่าประมาณของ $\beta$ คอลัมน์ std err คือ robust standard error คอลัมน์ t คืออัตราส่วนของค่า 2 ค่านี้ และคอลัมน์ P>|t| คือค่า p ของสมมติฐานหลักว่าสัมประสิทธิ์เท่ากับศูนย์ ค่า F-statistic ทดสอบสมมติฐานหลักว่า สัมประสิทธิ์ของตัวแปรอธิบายทั้ง 7 ตัวเท่ากับศูนย์พร้อมกัน ส่วนค่า Root MSE คือค่าประมาณของส่วนเบี่ยงเบนมาตรฐานของ $u$ ในหน่วย log
#
# ส่วนล่างของตารางแสดงค่าสถิติเพิ่มเติมของ statsmodels ค่า Omnibus และ Jarque-Bera ทดสอบการแจกแจงปกติของ residual ค่า Cond. No. สะท้อนความสัมพันธ์เชิงเส้นและความต่างของหน่วยวัดระหว่างตัวแปรอธิบาย ส่วนค่า Durbin-Watson ออกแบบมาสำหรับข้อมูลอนุกรมเวลา ค่า 0.451 ในตารางนี้ไม่ใช่หลักฐานของสหสัมพันธ์ระหว่างค่าคลาดเคลื่อน เนื่องจากค่าสังเกตที่ใช้ในการถดถอยเรียงแถวตามค่าใช้จ่ายจากน้อยไปมาก residual ของแถวที่อยู่ติดกันจึงใกล้เคียงกัน

# %%
y_log = pos["ltotexp"]
X = sm.add_constant(pos[xvars].astype(float))

reg1 = sm.OLS(y_log, X).fit(cov_type="HC1", use_t=True)
print(reg1.summary())
print(f"\nF({int(reg1.df_model)}, {int(reg1.df_resid)}) = {reg1.fvalue:.2f}   Root MSE = {np.sqrt(reg1.mse_resid):.4f}")

# cluster-robust standard error ตามเลข 5 หลักแรกของรหัสบุคคล
clusters = pd.factorize(pos["dupersid"].astype(str).str[:5])[0]
reg1_cluster = sm.OLS(y_log, X).fit(cov_type="cluster", cov_kwds={"groups": clusters}, use_t=True)
print(f"Standard error of suppins: robust = {reg1.bse['suppins']:.4f}, clustered = {reg1_cluster.bse['suppins']:.4f}")

# %% [markdown]
# ### 2.4 การแปลงสัมประสิทธิ์เป็นร้อยละ
#
# เมื่อตัวแปรตามอยู่ในรูป log ผลของการเพิ่ม $x_j$ ขึ้น 1 หน่วย คำนวณเป็นร้อยละได้ 2 แบบ คือค่าประมาณ (สูตรซ้าย) และค่าแม่นตรง (สูตรขวา)
#
# $$ 100\,\hat{\beta}_j, \qquad\qquad 100\,\{\exp(\hat{\beta}_j)-1\} $$
#
# ค่าประมาณใช้ได้ดีเมื่อ $\hat{\beta}_j$ ใกล้ศูนย์ เนื่องจาก $\exp(b)\approx 1+b$ เมื่อ $b$ มีขนาดเล็ก แต่จะคลาดเคลื่อนมากขึ้นเมื่อสัมประสิทธิ์มีขนาดใหญ่ เซลล์ถัดไปแสดงทั้ง 2 แบบ ช่วงความเชื่อมั่นของค่าแม่นตรงได้จากการแปลงขอบบนและขอบล่างของช่วงความเชื่อมั่นของ $\beta_j$ ด้วยสูตรเดียวกัน

# %%
ci = reg1.conf_int()
effect = pd.DataFrame({
    "coef": reg1.params,
    "approx %": 100 * reg1.params,
    "exact %": 100 * (np.exp(reg1.params) - 1),
    "exact % low": 100 * (np.exp(ci[0]) - 1),
    "exact % high": 100 * (np.exp(ci[1]) - 1),
}).drop(index="const")
print("Percentage change in expenditure for a one-unit change (95% confidence limits)")
print(effect.round(4).to_string())

# %% [markdown]
# **การตีความผล** เมื่อควบคุมสุขภาพ อายุ เพศ และรายได้แล้ว ผู้มีประกันเสริมมีค่าใช้จ่ายสูงกว่าผู้ไม่มีประกันเสริมร้อยละ 29.13 ช่วงความเชื่อมั่นร้อยละ 95 อยู่ระหว่างร้อยละ 17.85 ถึง 41.48 ส่วนค่าประมาณจากสัมประสิทธิ์โดยตรงเท่ากับร้อยละ 25.56 ซึ่งต่ำกว่าค่าแม่นตรงราว 3.6 จุดร้อยละ
#
# สุขภาพมีความสัมพันธ์กับค่าใช้จ่ายชัดเจนที่สุด โรคเรื้อรังที่เพิ่มขึ้น 1 โรคสัมพันธ์กับค่าใช้จ่ายที่สูงขึ้นร้อยละ 45.62 ข้อจำกัดด้านการทำงานของร่างกาย และข้อจำกัดในการทำกิจกรรม สัมพันธ์กับค่าใช้จ่ายที่สูงขึ้นร้อยละ 35.26 และ 42.76 ตามลำดับ รายได้ที่เพิ่มขึ้น 1,000 ดอลลาร์สัมพันธ์กับค่าใช้จ่ายที่สูงขึ้นร้อยละ 0.26 ซึ่งมีนัยสำคัญทางสถิติที่ระดับ 0.05 ส่วนอายุไม่มีนัยสำคัญทางสถิติเมื่อควบคุมสุขภาพแล้ว (ค่า p เท่ากับ 0.305) ผู้หญิงมีค่าใช้จ่ายต่ำกว่าผู้ชายร้อยละ 8.09 แต่ผลนี้มีนัยสำคัญเพียงที่ระดับ 0.10 (ค่า p เท่ากับ 0.065)
#
# แบบจำลองอธิบายความแปรผันของ `ltotexp` ได้ร้อยละ 22.9 ค่า $R^2$ ระดับนี้พบได้ทั่วไปในข้อมูลภาคตัดขวาง (cross-sectional data) ระดับบุคคล และไม่ได้บอกว่าสัมประสิทธิ์เอนเอียงหรือไม่
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ประการแรก ผลร้อยละ 29.13 เป็นผลเชิงสาเหตุได้เมื่อการมีประกันเสริมไม่สัมพันธ์กับปัจจัยที่สังเกตไม่ได้ ภายหลังควบคุมตัวแปรในแบบจำลองแล้ว ข้อสมมตินี้อาจไม่เป็นจริง เนื่องจากผู้ที่คาดว่าจะเจ็บป่วยอาจเลือกซื้อประกันมากกว่า (adverse selection) ซึ่งทำให้ค่าประมาณสูงเกินไป ในทางกลับกัน ผู้ที่ใส่ใจสุขภาพและมีความเสี่ยงต่ำอาจเลือกซื้อประกันมากกว่าเช่นกัน ซึ่งทำให้ค่าประมาณต่ำเกินไป ทิศทางของความเอนเอียงจึงระบุล่วงหน้าไม่ได้ บทที่ 4 ใช้ตัวแปรเครื่องมือ (instrumental variable) เพื่อจัดการปัญหานี้ ประการที่ 2 ค่าร้อยละข้างต้นเป็นผลต่อค่าเฉลี่ยเรขาคณิต (geometric mean) ของค่าใช้จ่าย ผลดังกล่าวจะเท่ากับผลต่อค่าเฉลี่ยเลขคณิต เมื่อการแจกแจงของค่าคลาดเคลื่อนไม่ขึ้นกับการมีประกันเสริม ประเด็นนี้อธิบายต่อในหัวข้อที่ 8 ประการที่ 3 robust standard error แก้เฉพาะการอนุมาน ไม่ได้แก้ความเอนเอียงจากตัวแปรที่ขาดหายไป

# %% [markdown]
# ## 3. การทดสอบสมมติฐานเชิงเส้น
#
# การทดสอบ Wald ใช้ตรวจข้อจำกัดเชิงเส้นของสัมประสิทธิ์ตั้งแต่ 1 ข้อขึ้นไปพร้อมกัน สมมติฐานหลักเขียนได้เป็น $H_0:\mathbf{R}\boldsymbol{\beta}=\mathbf{r}$ และค่าสถิติมีรูปดังนี้
#
# $$ F = \frac{1}{q}\,(\mathbf{R}\hat{\boldsymbol{\beta}}-\mathbf{r})'\,\bigl(\mathbf{R}\hat{V}\mathbf{R}'\bigr)^{-1}(\mathbf{R}\hat{\boldsymbol{\beta}}-\mathbf{r}) \;\sim\; F(q,\,N-K) $$
#
# โดย $q$ คือจำนวนข้อจำกัด และ $\hat{V}$ คือเมทริกซ์ความแปรปรวนร่วมแบบ robust ซึ่งคูณด้วย $N/(N-K)$ แล้วทั้งใน Stata และใน notebook นี้ เมื่อใช้ $\hat{V}$ แบบ robust ค่าสถิติ $F$ มีการแจกแจง $F(q,\,N-K)$ โดยประมาณเท่านั้น
#
# **ข้อสมมติ** การทดสอบอาศัยเงื่อนไข 2 ข้อ ได้แก่ $\hat{V}$ เป็นตัวประมาณค่าที่คงเส้นคงวา (consistent) ของความแปรปรวน และตัวอย่างมีขนาดใหญ่พอที่ $\hat{\boldsymbol{\beta}}$ จะมีการแจกแจงใกล้เคียงการแจกแจงปกติ จึงไม่จำเป็นต้องสมมติให้ $u$ มีการแจกแจงปกติ
#
# **คำสั่งที่ใช้**
#
# | Stata | Python |
# | --- | --- |
# | `test phylim = actlim` | `reg1.f_test("phylim = actlim")` |
# | `test phylim actlim totchr` | `reg1.f_test("phylim = 0, actlim = 0, totchr = 0")` |
#
# **การอ่านผล** ตัวเลขในวงเล็บหลัง F คือองศาอิสระของตัวเศษและตัวส่วน ค่า Prob > F คือความน่าจะเป็นที่จะพบค่าสถิติสูงเท่านี้หรือสูงกว่า เมื่อสมมติฐานหลักเป็นจริง

# %%
def print_f_test(result, hypothesis, title):
    test = result.f_test(hypothesis)
    fstat, pvalue = float(np.squeeze(test.fvalue)), float(np.squeeze(test.pvalue))
    print(f"{title}\n  F({int(test.df_num)}, {int(test.df_denom)}) = {fstat:.4f}   Prob > F = {pvalue:.4f}")


print_f_test(reg1, "phylim = actlim", "H0: phylim = actlim")
print_f_test(reg1, "phylim = 0, actlim = 0, totchr = 0", "H0: phylim = actlim = totchr = 0")

# %% [markdown]
# **การตีความผล** การทดสอบแรกได้ค่า F เท่ากับ 0.27 และค่า p เท่ากับ 0.6054 จึงไม่ปฏิเสธสมมติฐานว่า ข้อจำกัดทั้ง 2 ชนิดสัมพันธ์กับค่าใช้จ่ายในขนาดเท่ากัน ผลนี้หมายความว่าข้อมูลไม่มีหลักฐานเพียงพอที่จะแยกความแตกต่าง มิได้พิสูจน์ว่าสัมประสิทธิ์ทั้ง 2 เท่ากัน การทดสอบที่ 2 ได้ค่า F เท่ากับ 272.36 และค่า p น้อยกว่า 0.0001 จึงปฏิเสธสมมติฐานว่า ตัวแปรสุขภาพทั้ง 3 ตัวมีสัมประสิทธิ์เป็นศูนย์พร้อมกัน
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** การพิจารณาค่า t ทีละตัวไม่สามารถใช้แทนการทดสอบร่วมได้ เนื่องจากตัวแปรที่สัมพันธ์กันเองอาจไม่มีนัยสำคัญรายตัว แต่มีนัยสำคัญร่วมกัน นอกจากนี้ ในตัวอย่างขนาดใหญ่ การปฏิเสธสมมติฐานหลักไม่ได้บอกขนาดของผล จึงต้องพิจารณาขนาดสัมประสิทธิ์ควบคู่กันเสมอ

# %% [markdown]
# ## 4. การเปรียบเทียบแบบจำลองหลายแบบ
#
# การรายงานผลหลายแบบจำลองในตารางเดียวแสดงให้เห็นว่า สัมประสิทธิ์ที่สนใจเปลี่ยนไปเพียงใดเมื่อเปลี่ยนตัวแปรควบคุม แบบจำลอง REG1 ใช้รายได้ (`income`) ส่วน REG2 ใช้จำนวนปีการศึกษา (`educyr`) แทน ตัวแปรอื่นเหมือนกันทุกตัว
#
# แบบจำลองทั้ง 2 ไม่ซ้อนกัน (non-nested) เนื่องจากไม่มีแบบใดเป็นกรณีพิเศษของอีกแบบ จึงเปรียบเทียบด้วยการทดสอบ F ตามปกติไม่ได้ เกณฑ์สารสนเทศ (information criteria) ใช้เปรียบเทียบได้ โดยมีนิยามดังนี้
#
# $$ \text{AIC} = -2\ln L + 2K, \qquad \text{BIC} = -2\ln L + K\ln N $$
#
# ค่าที่ต่ำกว่าหมายถึงความเหมาะสมที่ดีกว่าเมื่อหักจำนวนพารามิเตอร์แล้ว การเปรียบเทียบนี้ต้องใช้ตัวแปรตามเดียวกัน และใช้ค่าสังเกตชุดเดียวกัน
#
# | Stata | Python |
# | --- | --- |
# | `estimates store REG1` | เก็บผลไว้ในตัวแปร `reg1` |
# | `estimates table REG1 REG2, b(%9.4f) se stats(N r2 F ll) keep(suppins income educyr)` | สร้าง `pd.DataFrame` จาก `params`, `bse`, `rsquared`, `fvalue`, `llf` |
# | `estadd scalar pvalue = Ftail(e(df_m),e(df_r),e(F))` | `reg1.f_pvalue` |
# | `estat ic` | `reg1.aic` และ `reg1.bic` |

# %%
X_educ = sm.add_constant(pos[xvars[:-1] + ["educyr"]].astype(float))
reg2 = sm.OLS(y_log, X_educ).fit(cov_type="HC1", use_t=True)

models = {"REG1": reg1, "REG2": reg2}
rows = {}
for name in ["suppins", "income", "educyr"]:
    rows[name] = {m: r.params.get(name, np.nan) for m, r in models.items()}
    rows[name + " (se)"] = {m: r.bse.get(name, np.nan) for m, r in models.items()}
rows["N"] = {m: r.nobs for m, r in models.items()}
rows["R-squared"] = {m: r.rsquared for m, r in models.items()}
rows["F"] = {m: r.fvalue for m, r in models.items()}
rows["Prob > F"] = {m: r.f_pvalue for m, r in models.items()}
rows["log likelihood"] = {m: r.llf for m, r in models.items()}
rows["AIC"] = {m: r.aic for m, r in models.items()}
rows["BIC"] = {m: r.bic for m, r in models.items()}
print(pd.DataFrame(rows).T.round(4).to_string(na_rep="", float_format="%.4f"))

print("\nCorrelations with years of education")
print(pos[["educyr", "suppins", "ltotexp"]].corr()["educyr"].round(4).to_string())

# %% [markdown]
# **การตีความผล** เมื่อใช้จำนวนปีการศึกษาแทนรายได้ สัมประสิทธิ์ของ `suppins` ลดจาก 0.2556 เหลือ 0.2063 ผลนี้สอดคล้องกับการที่จำนวนปีการศึกษามีสหสัมพันธ์เชิงบวก ทั้งกับการมีประกันเสริม (0.22) และกับ `ltotexp` (0.08) จำนวนปีการศึกษาที่เพิ่มขึ้น 1 ปีสัมพันธ์กับค่าใช้จ่ายที่สูงขึ้นประมาณร้อยละ 4.9 (สัมประสิทธิ์ 0.0480) ซึ่งมีนัยสำคัญทางสถิติที่ระดับ 0.01 แบบจำลอง REG2 มี $R^2$ สูงกว่า (0.2406 เทียบกับ 0.2289) และมี AIC กับ BIC ต่ำกว่าประมาณ 45 จุด เนื่องจากทั้ง 2 แบบมีพารามิเตอร์จำนวนเท่ากัน เกณฑ์ทุกข้อจึงให้ลำดับเดียวกันกับ log likelihood
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** แบบจำลองที่มี $R^2$ หรือ AIC ดีกว่า ไม่จำเป็นต้องให้ค่าประมาณเชิงสาเหตุที่ดีกว่า การเลือกตัวแปรควบคุมควรพิจารณาจากบทบาทของตัวแปรในกลไกทางเศรษฐศาสตร์ ทั้งนี้ ค่า log likelihood ข้างต้นคำนวณภายใต้ข้อสมมติว่า ค่าคลาดเคลื่อนมีการแจกแจงปกติและมีความแปรปรวนคงที่ และไม่เปลี่ยนตามชนิดของ standard error เนื่องจากการเลือกชนิดของ standard error ไม่เปลี่ยนค่าประมาณของสัมประสิทธิ์และ residual

# %% [markdown]
# ## 5. Interaction ผลส่วนเพิ่ม และความยืดหยุ่น
#
# ผลของตัวแปรหนึ่งอาจขึ้นกับค่าของตัวแปรอื่น พจน์ปฏิสัมพันธ์ (interaction) ใช้แสดงลักษณะดังกล่าว ตัวอย่างในหัวข้อนี้ให้ผลของรายได้ต่างกันตามขนาดครอบครัว $g$ ดังนี้
#
# $$ y_i = \mathbf{x}_i'\boldsymbol{\beta} + \gamma\,\text{income}_i + \sum_{g=2}^{5}\delta_g D_{gi} + \sum_{g=2}^{5}\theta_g\,(D_{gi}\times\text{income}_i) + u_i $$
#
# โดย $D_{gi}$ สำหรับ $g$ เท่ากับ 2, 3 และ 4 มีค่าเท่ากับ 1 เมื่อครอบครัวมีสมาชิก $g$ คน ส่วน $D_{5i}$ มีค่าเท่ากับ 1 เมื่อครอบครัวมีสมาชิกตั้งแต่ 5 คนขึ้นไป และครอบครัวที่มีสมาชิก 1 คนเป็นกลุ่มอ้างอิง ผลส่วนเพิ่ม (marginal effect) ของรายได้สำหรับกลุ่ม $g$ จึงเท่ากับ $\gamma+\theta_g$ และผลส่วนเพิ่มเฉลี่ย (average marginal effect) คือค่าเฉลี่ยของผลดังกล่าวตามสัดส่วนของแต่ละกลุ่มในตัวอย่าง
#
# $$ \widehat{\text{AME}} = \hat{\gamma} + \sum_{g=2}^{5}\bar{D}_g\,\hat{\theta}_g $$
#
# ความยืดหยุ่น (elasticity) ของค่าใช้จ่ายต่อตัวแปร $x_j$ ณ ค่าเฉลี่ยของตัวแปรทุกตัว ในแบบจำลองระดับ มีรูปดังนี้
#
# $$ \hat{\varepsilon}_j = \hat{\beta}_j\,\frac{\bar{x}_j}{\bar{\mathbf{x}}'\hat{\boldsymbol{\beta}}} $$
#
# ค่า standard error ของทั้ง 2 ค่าได้จาก delta method คือ $\sqrt{\mathbf{d}'\,\hat{V}\,\mathbf{d}}$ เมื่อ $\mathbf{d}$ คือเวกเตอร์อนุพันธ์ของ AME หรือของความยืดหยุ่นเทียบกับสัมประสิทธิ์แต่ละตัว วิธีนี้ถือว่าตัวแปรอธิบายมีค่าคงที่ตามตัวอย่าง
#
# **ข้อสมมติ** ผลส่วนเพิ่มและความยืดหยุ่นแปลความหมายได้ตามสูตรข้างต้น เมื่อแบบจำลองระบุค่าเฉลี่ยมีเงื่อนไขได้ตรง ส่วนการตีความเชิงสาเหตุต้องอาศัยข้อสมมติเพิ่มเติมว่า รายได้และจำนวนโรคเรื้อรังเป็นตัวแปรภายนอก ทั้งนี้ delta method เป็นการประมาณเชิงเส้น จึงใช้ได้ดีเมื่อตัวอย่างมีขนาดใหญ่
#
# **การรวมกลุ่มขนาดครอบครัว** ข้อมูลมีครอบครัวขนาด 8, 10 และ 13 คน จำนวน 1, 3 และ 1 ค่าสังเกตตามลำดับ กลุ่มที่มี 1 ค่าสังเกตประมาณทั้งจุดตัดและความชันพร้อมกันไม่ได้ และ robust standard error ของกลุ่มขนาดเล็กเช่นนี้ใช้อ้างอิงไม่ได้ หัวข้อนี้จึงรวมครอบครัวที่มีสมาชิก 5 คนขึ้นไปเป็นกลุ่มเดียวในตัวแปร `fam`
#
# | Stata | Python |
# | --- | --- |
# | `generate fam = min(famsze, 5)` | `df["famsze"].clip(upper=5)` |
# | `c.income i.fam c.income#i.fam` | `income * C(fam)` ในสูตรของ `smf.ols` |
# | `testparm i.fam c.income#i.fam` | `f_test` กับพจน์ทุกตัวที่มี `C(fam)` |
# | `margins, dydx(income)` | สูตร AME ข้างต้น และฟังก์ชัน `delta_method` |
# | `margins, eyex(totchr) atmeans` | สูตรความยืดหยุ่นข้างต้น และฟังก์ชัน `delta_method` |

# %%
print("Observations by family size")
print(df["famsze"].value_counts().sort_index().to_frame().T.to_string())

# รวมครอบครัวที่มีสมาชิก 5 คนขึ้นไปเป็นกลุ่มเดียว
df["fam"] = df["famsze"].clip(upper=5)
pos["fam"] = pos["famsze"].clip(upper=5)

rhs = "suppins + phylim + actlim + totchr + age + female + income * C(fam)"
inter_log = smf.ols("ltotexp ~ " + rhs, data=pos).fit(cov_type="HC1", use_t=True)
inter_terms = [t for t in inter_log.params.index if "C(fam)" in t]
table = pd.DataFrame({"coef": inter_log.params, "robust se": inter_log.bse, "t": inter_log.tvalues, "P>|t|": inter_log.pvalues})
print("\nDependent variable: ltotexp   N =", int(inter_log.nobs))
print(table.round(4).to_string())
print()
print_f_test(inter_log, ", ".join(f"{t} = 0" for t in inter_terms), "H0: all family-size terms = 0")

# %%
def delta_method(result, value, gradient, label):
    """ค่าประมาณของฟังก์ชันของสัมประสิทธิ์ พร้อม standard error จาก delta method"""
    se = float(np.sqrt(gradient @ np.asarray(result.cov_params()) @ gradient))
    t_value = value / se
    p_value = 2 * stats.t.sf(abs(t_value), result.df_resid)
    half = stats.t.ppf(0.975, result.df_resid) * se
    print(f"{label}: {value:.4f}   se = {se:.4f}   t = {t_value:.2f}   P>|t| = {p_value:.4f}"
          f"   95% CI = [{value - half:.4f}, {value + half:.4f}]")


# ผลส่วนเพิ่มเฉลี่ยของรายได้ในแบบจำลองระดับที่มี interaction
inter_lev = smf.ols("totexp ~ " + rhs, data=df).fit(cov_type="HC1", use_t=True)
names = list(inter_lev.params.index)
grad = np.zeros(len(names))
grad[names.index("income")] = 1.0
for size in [2, 3, 4, 5]:
    grad[names.index(f"income:C(fam)[T.{size}]")] = (df["fam"] == size).mean()
delta_method(inter_lev, float(grad @ inter_lev.params), grad, "Average marginal effect of income on totexp")

# ความยืดหยุ่นของค่าใช้จ่ายต่อจำนวนโรคเรื้อรัง ณ ค่าเฉลี่ยของตัวแปร
X_all = sm.add_constant(df[xvars].astype(float))
lev_all = sm.OLS(df["totexp"], X_all).fit(cov_type="HC1", use_t=True)
xbar = X_all.mean().to_numpy()
b = lev_all.params.to_numpy()
j = list(X_all.columns).index("totchr")
yhat_bar = xbar @ b
unit = np.zeros(len(b))
unit[j] = 1.0
grad = xbar[j] * (unit * yhat_bar - b[j] * xbar) / yhat_bar**2
delta_method(lev_all, b[j] * xbar[j] / yhat_bar, grad, "Elasticity of totexp with respect to totchr at the means")

# %% [markdown]
# **การอ่านผล** แถว `income` คือผลของรายได้ในครอบครัวที่มีสมาชิก 1 คน แถว `C(fam)[T.g]` คือผลต่างของจุดตัดระหว่างครอบครัวขนาด $g$ กับกลุ่มอ้างอิง ส่วนแถว `income:C(fam)[T.g]` คือผลต่างของความชันของรายได้ ผลของรายได้ในครอบครัวขนาด $g$ จึงได้จากการรวมค่าในแถว `income` กับค่าในแถว `income:C(fam)[T.g]`
#
# **การตีความผล** ในครอบครัวที่มีสมาชิก 1 คน สัมประสิทธิ์ของรายได้เท่ากับ 0.0029 (ค่า p เท่ากับ 0.066) ความชันของครอบครัวที่มีสมาชิก 4 คนสูงกว่ากลุ่มอ้างอิง 0.0161 (ค่า p เท่ากับ 0.054) ส่วนผลต่างของความชันสำหรับครอบครัวขนาดอื่นไม่มีนัยสำคัญทางสถิติที่ระดับ 0.10
#
# การทดสอบร่วมของพจน์ขนาดครอบครัวทั้ง 8 พจน์ได้ค่า F เท่ากับ 1.87 และค่า p เท่ากับ 0.0604 จึงไม่ปฏิเสธสมมติฐานหลักที่ระดับ 0.05 แต่ปฏิเสธได้ที่ระดับ 0.10 หลักฐานว่าขนาดครอบครัวมีบทบาทในแบบจำลองจึงค่อนข้างอ่อน
#
# ในแบบจำลองระดับ รายได้ที่เพิ่มขึ้น 1,000 ดอลลาร์สัมพันธ์กับค่าใช้จ่ายที่สูงขึ้นเฉลี่ย 4.95 ดอลลาร์ แต่ standard error เท่ากับ 8.36 ผลนี้จึงไม่มีนัยสำคัญทางสถิติ ส่วนความยืดหยุ่นของค่าใช้จ่ายต่อจำนวนโรคเรื้อรังเท่ากับ 0.48 หมายความว่า ณ ค่าเฉลี่ยของตัวแปร จำนวนโรคเรื้อรังที่สูงขึ้นร้อยละ 1 สัมพันธ์กับค่าใช้จ่ายที่สูงขึ้นประมาณร้อยละ 0.48
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** สัมประสิทธิ์ของ `income` ในแบบจำลองที่มี interaction คือผลของรายได้สำหรับกลุ่มอ้างอิงเท่านั้น จึงไม่ควรอ่านเป็นผลเฉลี่ยของทั้งตัวอย่าง อีกทั้งความยืดหยุ่นในแบบจำลองเชิงเส้นเปลี่ยนไปตามจุดที่คำนวณ ค่าที่ค่าเฉลี่ยจึงต่างจากค่าเฉลี่ยของความยืดหยุ่นรายบุคคล ทั้งนี้ การคำนวณ AME และความยืดหยุ่นใช้ข้อมูลทั้ง 3,064 คน ซึ่งรวมผู้ที่ไม่มีค่าใช้จ่าย

# %% [markdown]
# ## 6. การวิเคราะห์การระบุแบบจำลอง
#
# การวิเคราะห์การระบุแบบจำลอง (specification analysis) ตรวจว่า รูปแบบของค่าเฉลี่ยมีเงื่อนไข และข้อสมมติเกี่ยวกับค่าคลาดเคลื่อน สอดคล้องกับข้อมูลหรือไม่ หัวข้อนี้เริ่มจากการตรวจ residual และค่าสังเกตที่มีอิทธิพลสูง จากนั้นทดสอบรูปแบบการแปลงตัวแปรตาม รูปแบบของค่าเฉลี่ย และความแปรปรวนของค่าคลาดเคลื่อนตามลำดับ

# %% [markdown]
# ### 6.1 Residual และค่าสังเกตที่มีอิทธิพลสูง
#
# ค่าสังเกตบางค่าอาจกำหนดผลการประมาณมากกว่าค่าอื่น อิทธิพลของค่าสังเกตขึ้นกับ 2 ปัจจัย ได้แก่ ขนาดของ residual และ leverage $h_i=\mathbf{x}_i'(\mathbf{X}'\mathbf{X})^{-1}\mathbf{x}_i$ ซึ่งวัดระยะห่างของตัวแปรอธิบายจากค่าเฉลี่ย ค่าสถิติ DFITS รวมปัจจัยทั้ง 2 เข้าด้วยกัน โดยเทียบค่าพยากรณ์ของค่าสังเกตที่ $i$ เมื่อใช้ข้อมูลครบ กับเมื่อไม่ใช้ค่าสังเกตนั้น
#
# $$ \text{DFITS}_i = \frac{\hat{y}_i-\hat{y}_{i(i)}}{s_{(i)}\sqrt{h_i}} = \frac{\hat{u}_i\sqrt{h_i}}{s_{(i)}(1-h_i)} $$
#
# โดย $s_{(i)}$ คือ Root MSE เมื่อไม่ใช้ค่าสังเกตที่ $i$ เกณฑ์ที่ใช้ทั่วไปคือ ค่าสัมบูรณ์ของ DFITS เกิน $2\sqrt{K/N}$ เกณฑ์นี้เป็นแนวทางคัดค่าสังเกตมาพิจารณา มิใช่การทดสอบทางสถิติ ทั้งนี้ สูตรข้างต้นใช้ $s_{(i)}$ ซึ่งอาศัยความแปรปรวนคงที่ เซลล์ถัดไปจึงคำนวณ DFITS จากแบบจำลองที่ไม่ใช้ robust standard error
#
# | Stata | Python |
# | --- | --- |
# | `rvfplot` | `ax.scatter(yhat, uhat)` |
# | `predict uhat, residual` | `ols_log.resid` |
# | `predict yhat, xb` | `ols_log.fittedvalues` |
# | `predict dfits, dfits` | สูตร DFITS จาก `leverage` และ `s2_without_i` |
#
# **การอ่านผล** กราฟ residual กับค่าพยากรณ์ใช้สังเกต 2 ลักษณะ คือความกว้างของการกระจายที่เปลี่ยนไปตามค่าพยากรณ์ ซึ่งบ่งชี้ความแปรปรวนไม่คงที่ และแนวโค้งของค่าเฉลี่ย ซึ่งบ่งชี้รูปแบบค่าเฉลี่ยที่ไม่เหมาะสม

# %%
ols_log = sm.OLS(y_log, X).fit()
yhat, uhat = ols_log.fittedvalues, ols_log.resid

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(yhat, uhat, s=9, alpha=0.4)
ax.axhline(0, color="tab:red", linestyle="--", linewidth=1)
ax.set(xlabel="Fitted values", ylabel="Residuals", title="Residuals versus fitted values (dependent variable: ltotexp)")
plt.tight_layout()
plt.show()

# DFITS คำนวณจาก leverage และ residual โดยไม่ต้องประมาณแบบจำลองซ้ำทีละค่าสังเกต
q, _ = np.linalg.qr(X.to_numpy())
leverage = np.sum(q**2, axis=1)
s2_without_i = (ols_log.ssr - uhat**2 / (1 - leverage)) / (ols_log.df_resid - 1)
dfits = uhat * np.sqrt(leverage) / (np.sqrt(s2_without_i) * (1 - leverage))

diag = pos[["totexp", "ltotexp"]].assign(yhat=yhat, uhat=uhat, dfits=dfits)
print("Observations with residual below -5")
print(diag.loc[diag["uhat"] < -5, ["totexp", "ltotexp", "yhat", "uhat"]].round(4).to_string(index=False))

threshold = 2 * np.sqrt((ols_log.df_model + 1) / ols_log.nobs)
print(f"\nDFITS threshold = {threshold:.3f}")
quant = stata_percentile(diag["dfits"], [0, 1, 5, 95, 99, 100])
print(pd.DataFrame([quant], columns=["min", "p1", "p5", "p95", "p99", "max"], index=["dfits"]).round(3).to_string())
print(f"Observations with |DFITS| above the threshold: {(diag['dfits'].abs() > threshold).sum()}")

influential = diag["dfits"].abs() > 2 * threshold
print("\nObservations with |DFITS| above twice the threshold")
print(diag.loc[influential, ["dfits", "totexp", "ltotexp", "yhat", "uhat"]].round(4).to_string(index=False))

# %%
trimmed = sm.OLS(y_log[~influential], X[~influential]).fit(cov_type="HC1", use_t=True)
compare = pd.DataFrame({
    "all: coef": reg1.params, "all: se": reg1.bse,
    "without 11 obs: coef": trimmed.params, "without 11 obs: se": trimmed.bse,
})
print("Observations:", int(reg1.nobs), "and", int(trimmed.nobs))
print(compare.round(4).to_string())

# %% [markdown]
# **การตีความผล** กราฟแสดงว่า residual กระจายแคบลงเมื่อค่าพยากรณ์สูงขึ้น และค่าติดลบขนาดใหญ่พบบ่อยกว่าค่าบวกขนาดใหญ่ ตารางแสดงว่า residual ที่ต่ำกว่า -5 มี 3 ค่า ซึ่งเป็นผู้ที่มีค่าใช้จ่ายเพียง 3, 6 และ 9 ดอลลาร์ต่อปี log ของค่าที่ใกล้ศูนย์มีค่าต่ำมาก ในข้อมูลชุดนี้ ผู้มีค่าใช้จ่ายต่ำมากจึงมีอิทธิพลต่อผลของแบบจำลอง log สูงกว่าผู้มีค่าใช้จ่ายสูงมาก
#
# เกณฑ์ DFITS เท่ากับ 0.104 มีค่าสังเกตเกินเกณฑ์ 157 ค่า และเกิน 2 เท่าของเกณฑ์ 11 ค่า ในจำนวนนี้ 10 ค่าเป็นผู้มีค่าใช้จ่ายไม่เกิน 415 ดอลลาร์ และอีก 1 ค่าเป็นผู้มีค่าใช้จ่าย 62,346 ดอลลาร์ เมื่อประมาณโดยไม่ใช้ค่าสังเกต 11 ค่านี้ สัมประสิทธิ์ของ `suppins` เปลี่ยนจาก 0.2556 เป็น 0.2519 ข้อสรุปหลักจึงไม่ได้เกิดจากค่าสังเกตกลุ่มนี้ ส่วนสัมประสิทธิ์ของ `income` เปลี่ยนจาก 0.0025 เป็น 0.0038 ซึ่งแสดงว่าผลของรายได้ไวต่อค่าสังเกตจำนวนน้อย
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** การมีอิทธิพลสูงไม่ใช่เหตุผลเพียงพอสำหรับการตัดค่าสังเกตออก หากข้อมูลไม่ได้บันทึกผิด ผลหลักควรมาจากข้อมูลครบชุด และใช้ผลที่ไม่รวมค่าสังเกตดังกล่าวเป็นการวิเคราะห์ความไวเท่านั้น

# %% [markdown]
# ### 6.2 การแปลงตัวแปรตามแบบ Box–Cox
#
# แบบจำลอง Box–Cox ใช้เลือกระหว่างรูประดับและรูป log โดยให้ข้อมูลกำหนดพารามิเตอร์ของการแปลง $\theta$ ดังนี้
#
# $$ g(y_i,\theta) = \begin{cases} (y_i^{\theta}-1)/\theta, & \theta\neq 0 \\ \ln y_i, & \theta = 0 \end{cases} \qquad g(y_i,\theta) = \mathbf{x}_i'\boldsymbol{\beta} + u_i, \quad u_i\sim N(0,\sigma^2) $$
#
# ค่า $\theta=1$ ให้แบบจำลองเชิงเส้นในรูประดับ และค่า $\theta=0$ ให้แบบจำลอง log เมื่อแทน $\boldsymbol{\beta}$ และ $\sigma^2$ ด้วยค่าประมาณ ณ แต่ละค่าของ $\theta$ จะได้ profile log likelihood ซึ่งเป็นฟังก์ชันของ $\theta$ เพียงตัวเดียว
#
# $$ \ell(\theta) = -\frac{N}{2}\left\{\ln(2\pi)+\ln\hat{\sigma}^2(\theta)+1\right\} + (\theta-1)\sum_{i=1}^{N}\ln y_i $$
#
# พจน์สุดท้ายคือลอการิทึมของ Jacobian ของการแปลง ซึ่งทำให้เปรียบเทียบค่า likelihood ข้ามค่า $\theta$ ได้ สมมติฐาน $H_0:\theta=\theta_0$ ทดสอบด้วยค่าสถิติ $\text{LR}=2\{\ell(\hat{\theta})-\ell(\theta_0)\}$ ซึ่งมีการแจกแจง $\chi^2(1)$ เมื่อตัวอย่างมีขนาดใหญ่
#
# **ข้อสมมติ** วิธีนี้ใช้ได้เมื่อ $y$ มากกว่าศูนย์ และอาศัยข้อสมมติว่า หลังการแปลงแล้ว ค่าคลาดเคลื่อนมีการแจกแจงปกติ และมีความแปรปรวนคงที่ ค่าประมาณของ $\theta$ จึงอาจไม่คงเส้นคงวา (inconsistent) เมื่อข้อสมมติดังกล่าวไม่เป็นจริง
#
# | Stata | Python |
# | --- | --- |
# | `boxcox totexp suppins ... if totexp>0, nolog` | `minimize_scalar` กับฟังก์ชัน `profile_loglik` |
# | ผล `Test H0: theta = -1, 0, 1` | ค่า LR ที่คำนวณจาก `profile_loglik` |
#
# **การอ่านผล** ค่า LR chi2(7) ทดสอบว่าสัมประสิทธิ์ของตัวแปรอธิบายทั้ง 7 ตัวเป็นศูนย์พร้อมกัน เซลล์ที่ 2 แสดงกราฟของ profile log likelihood ช่วงของ $\theta$ ที่เส้นกราฟอยู่เหนือเส้นประแนวนอน คือช่วงความเชื่อมั่นร้อยละ 95

# %%
y_pos = pos["totexp"].to_numpy(dtype=float)
sum_log_y = np.log(y_pos).sum()
n = len(y_pos)


def boxcox_transform(y, theta):
    return np.log(y) if abs(theta) < 1e-12 else (y**theta - 1) / theta


def profile_loglik(theta, regressors):
    """log likelihood ของแบบจำลอง Box-Cox ที่ค่า theta โดยแทน beta และ sigma ด้วยค่าประมาณ ML"""
    g = boxcox_transform(y_pos, theta)
    beta, *_ = np.linalg.lstsq(regressors, g, rcond=None)
    sigma2 = np.mean((g - regressors @ beta) ** 2)
    return -n / 2 * (np.log(2 * np.pi) + np.log(sigma2) + 1) + (theta - 1) * sum_log_y


def fit_boxcox(regressors):
    opt = minimize_scalar(lambda t: -profile_loglik(t, regressors), bounds=(-1, 1), method="bounded",
                          options={"xatol": 1e-9})
    return float(opt.x), float(-opt.fun)


Xm = X.to_numpy()
theta_hat, ll_hat = fit_boxcox(Xm)
_, ll_const = fit_boxcox(np.ones((n, 1)))

# standard error จากอนุพันธ์อันดับ 2 ของ profile log likelihood
step = 1e-4
curvature = (profile_loglik(theta_hat + step, Xm) - 2 * ll_hat + profile_loglik(theta_hat - step, Xm)) / step**2
se_theta = np.sqrt(-1 / curvature)
z975 = stats.norm.ppf(0.975)
lr_all = 2 * (ll_hat - ll_const)
print(f"Number of obs = {n}   Log likelihood = {ll_hat:.3f}")
print(f"LR chi2({len(xvars)}) = {lr_all:.2f}   Prob > chi2 = {stats.chi2.sf(lr_all, len(xvars)):.4f}")
print(f"theta = {theta_hat:.7f}   se = {se_theta:.7f}   z = {theta_hat / se_theta:.2f}"
      f"   95% CI = [{theta_hat - z975 * se_theta:.4f}, {theta_hat + z975 * se_theta:.4f}]")

print("\nLikelihood-ratio tests of theta")
for value in [-1, 0, 1]:
    ll0 = profile_loglik(value, Xm)
    lr = 2 * (ll_hat - ll0)
    print(f"  theta = {value:2d}   restricted log likelihood = {ll0:.3f}   LR = {lr:.2f}   Prob > chi2 = {stats.chi2.sf(lr, 1):.4f}")

boxcox_fit = sm.OLS(boxcox_transform(y_pos, theta_hat), X).fit()
print("\nCoefficients at the estimated theta")
print(boxcox_fit.params.round(6).to_string())
print(f"sigma = {np.sqrt(np.mean(boxcox_fit.resid**2)):.6f}")

# %%
grid = np.linspace(-0.05, 0.20, 101)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(grid, [profile_loglik(t, Xm) for t in grid], color="tab:blue")
ax.axhline(ll_hat - stats.chi2.ppf(0.95, 1) / 2, color="gray", linestyle=":", label="95% confidence cutoff")
ax.axvline(theta_hat, color="tab:red", linestyle="--", label="Estimated theta")
ax.axvline(0, color="black", linewidth=1, label="theta = 0 (log model)")
ax.set(xlabel="theta", ylabel="Profile log likelihood", title="Box-Cox model: profile log likelihood")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# **การตีความผล** ค่าประมาณของ $\theta$ เท่ากับ 0.0759 และช่วงความเชื่อมั่นร้อยละ 95 อยู่ระหว่าง 0.0570 ถึง 0.0948 ช่วงนี้คำนวณจาก standard error ส่วนช่วงที่อ่านจากกราฟมาจากการทดสอบ likelihood ratio ซึ่งให้ผลใกล้เคียงกันเมื่อตัวอย่างมีขนาดใหญ่ ค่า LR chi2(7) เท่ากับ 773.02 จึงปฏิเสธสมมติฐานว่า สัมประสิทธิ์ของตัวแปรอธิบายทั้ง 7 ตัวเป็นศูนย์พร้อมกัน สำหรับค่า $\theta$ การทดสอบปฏิเสธทั้งแบบจำลองที่ใช้ส่วนกลับของค่าใช้จ่าย ($\theta=-1$) แบบจำลอง log ($\theta=0$) และแบบจำลองระดับ ($\theta=1$) ที่ระดับนัยสำคัญ 0.01 อย่างไรก็ตาม ค่า LR ของแบบจำลอง log เท่ากับ 64.17 ซึ่งต่ำกว่าค่า LR ของแบบจำลองระดับที่ 6,489.08 มาก ข้อมูลจึงสนับสนุนแบบจำลอง log มากกว่าแบบจำลองระดับ แม้แบบจำลอง log จะไม่ใช่รูปแบบที่สอดคล้องกับข้อมูลทั้งหมด
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** สัมประสิทธิ์ ณ ค่า $\hat{\theta}$ อยู่ในหน่วยของตัวแปรที่แปลงแล้ว เช่น สัมประสิทธิ์ของ `suppins` ที่ 0.4460 จึงเทียบกับ 0.2556 ในแบบจำลอง log โดยตรงไม่ได้ งานประยุกต์ส่วนใหญ่เลือกใช้ $\theta$ ที่ตีความได้ง่ายและอยู่ใกล้ค่าประมาณ ซึ่งในกรณีนี้คือแบบจำลอง log

# %% [markdown]
# ### 6.3 การทดสอบรูปแบบของค่าเฉลี่ยมีเงื่อนไข
#
# การทดสอบ RESET ของ Ramsey และ link test ตรวจว่า แบบจำลองขาดพจน์ไม่เชิงเส้นของตัวแปรอธิบายหรือไม่ แนวคิดร่วมคือ หากค่าเฉลี่ยมีเงื่อนไขระบุได้ตรงแล้ว กำลังของค่าพยากรณ์ $\hat{y}$ ไม่ควรช่วยอธิบาย $y$ เพิ่มเติม
#
# $$ \text{RESET: } y_i = \mathbf{x}_i'\boldsymbol{\beta} + \delta_1\hat{y}_i^2 + \delta_2\hat{y}_i^3 + \delta_3\hat{y}_i^4 + v_i, \qquad H_0:\delta_1=\delta_2=\delta_3=0 $$
#
# $$ \text{Link test: } y_i = \alpha_0 + \alpha_1\hat{y}_i + \alpha_2\hat{y}_i^2 + v_i, \qquad H_0:\alpha_2=0 $$
#
# **ข้อสมมติ** ผลที่ Stata รายงานสำหรับการทดสอบทั้ง 2 ใช้ standard error แบบปกติ แม้จะเรียกหลังคำสั่งที่กำหนด `vce(robust)` notebook ใช้แนวปฏิบัติเดียวกันเพื่อให้เทียบค่าได้ ค่า p จึงอาศัยข้อสมมติความแปรปรวนคงที่
#
# | Stata | Python |
# | --- | --- |
# | `estat ovtest` | `linear_reset(ols_log, power=4, use_f=True)` |
# | `linktest` | `sm.OLS(y, [const, _hat, _hatsq]).fit()` |
#
# **การอ่านผล** ใน link test หากแบบจำลองระบุค่าเฉลี่ยได้ตรง สัมประสิทธิ์ของ `_hat` ควรใกล้ 1 และสัมประสิทธิ์ของ `_hatsq` ควรใกล้ 0 การตัดสินพิจารณาแถว `_hatsq` ส่วนค่าของ `_hat` และ `const` ตีความแยกจากพจน์กำลังสองไม่ได้ หากสัมประสิทธิ์ของ `_hatsq` ต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติ แสดงว่ามีหลักฐานว่ารูปแบบค่าเฉลี่ยไม่เหมาะสม

# %%
reset = linear_reset(ols_log, power=4, use_f=True)
print("Ramsey RESET test (powers 2, 3, 4 of the fitted values)")
print(f"  F({int(reset.df_num)}, {int(reset.df_denom)}) = {float(np.squeeze(reset.fvalue)):.4f}"
      f"   Prob > F = {float(np.squeeze(reset.pvalue)):.6f}")
reset_hc1 = linear_reset(ols_log, power=4, use_f=True, cov_type="HC1")
print(f"  With robust variance: F = {float(np.squeeze(reset_hc1.fvalue)):.4f}"
      f"   Prob > F = {float(np.squeeze(reset_hc1.pvalue)):.6f}")

link_X = pd.DataFrame({"const": 1.0, "_hat": yhat, "_hatsq": yhat**2})
link = sm.OLS(y_log, link_X).fit()
print("\nLink test")
print(pd.DataFrame({"coef": link.params, "se": link.bse, "t": link.tvalues, "P>|t|": link.pvalues}).round(4).to_string())
print(f"R-squared = {link.rsquared:.4f}")
link_hc1 = sm.OLS(y_log, link_X).fit(cov_type="HC1", use_t=True)
print(f"t of _hatsq with robust variance = {link_hc1.tvalues['_hatsq']:.4f}")

# %% [markdown]
# **การตีความผล** การทดสอบ RESET ได้ค่า F เท่ากับ 9.04 และค่า p น้อยกว่า 0.0001 ส่วน link test ได้สัมประสิทธิ์ของ `_hatsq` เท่ากับ -0.2084 และค่า t เท่ากับ -5.06 การทดสอบทั้ง 2 จึงปฏิเสธรูปแบบเชิงเส้นที่ระดับนัยสำคัญ 0.01 เมื่อใช้ความแปรปรวนแบบ robust ค่า F ของ RESET เท่ากับ 11.32 และค่า t ของ `_hatsq` เท่ากับ -5.23 ข้อสรุปจึงไม่ขึ้นกับข้อสมมติความแปรปรวนคงที่ เครื่องหมายลบชี้ว่า ค่าเฉลี่ยของ `ltotexp` สูงขึ้นในอัตราที่ลดลงเมื่อค่าพยากรณ์สูงขึ้น อย่างไรก็ตาม $R^2$ เพิ่มจาก 0.2289 เป็น 0.2356 เท่านั้น ความคลาดเคลื่อนของรูปแบบจึงตรวจพบได้ในทางสถิติ แต่ช่วยอธิบายข้อมูลเพิ่มได้ไม่มาก
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** แม้ Stata เขียนสมมติฐานหลักของ `estat ovtest` ว่า "model has no omitted variables" การทดสอบนี้ตรวจได้เฉพาะพจน์ไม่เชิงเส้นของตัวแปรที่อยู่ในแบบจำลองแล้ว จึงอาจตรวจไม่พบตัวแปรที่ขาดหายไปจากแบบจำลอง หากตัวแปรนั้นมีความสัมพันธ์เชิงเส้นกับ $\mathbf{x}$ เช่น ความใส่ใจสุขภาพ การไม่ปฏิเสธสมมติฐานหลักจึงไม่ได้รับรองความเป็นตัวแปรภายนอก นอกจากนี้ ผลการทดสอบไม่ได้บอกว่าควรเพิ่มพจน์ใด

# %% [markdown]
# ### 6.4 การทดสอบความแปรปรวนไม่คงที่และ information matrix test
#
# การทดสอบ Breusch–Pagan ตรวจว่า ความแปรปรวนของค่าคลาดเคลื่อนขึ้นกับตัวแปร $\mathbf{z}_i$ หรือไม่ โดยถดถอย $\hat{u}_i^2$ บน $\mathbf{z}_i$
#
# $$ H_0:\ \mathrm{Var}(u_i\mid\mathbf{x}_i)=\sigma^2, \qquad H_1:\ \mathrm{Var}(u_i\mid\mathbf{x}_i)=\sigma^2 h(\mathbf{z}_i'\boldsymbol{\alpha}), \qquad \text{LM} = N R^2_{\hat{u}^2} \sim \chi^2(\dim \mathbf{z}) $$
#
# ค่าเริ่มต้นของ Stata กำหนดให้ $\mathbf{z}_i$ คือค่าพยากรณ์ ซึ่งมีองศาอิสระเท่ากับ 1 หากระบุรายชื่อตัวแปร จะใช้ตัวแปรเหล่านั้นแทน รูป $NR^2$ ข้างต้นตรงกับตัวเลือก `iid` ซึ่งไม่ต้องสมมติให้ค่าคลาดเคลื่อนมีการแจกแจงปกติ ส่วนรูปดั้งเดิมที่ไม่มีตัวเลือกนี้อาศัยข้อสมมติดังกล่าว
#
# Information matrix test เป็นการทดสอบข้อสมมติหลายข้อพร้อมกัน (omnibus test) โดย Cameron and Trivedi (2009) แยกค่าสถิติเป็น 3 ส่วน ได้แก่ ความแปรปรวนไม่คงที่ ซึ่งเท่ากับการทดสอบของ White ความเบ้ ซึ่งตรวจ $E(u^3\mid\mathbf{x})=0$ และความโด่ง ซึ่งตรวจ $E(u^4)=3\sigma^4$ ผลรวมของทั้ง 3 ส่วนมีการแจกแจง $\chi^2$ โดยประมาณในตัวอย่างขนาดใหญ่ เมื่อสมมติฐานหลักเป็นจริง
#
# **การอ่านผล** ค่า Prob > chi2 หรือค่า p ที่ต่ำกว่าระดับนัยสำคัญ หมายถึงการปฏิเสธสมมติฐานหลักของส่วนนั้น คอลัมน์ df คือองศาอิสระ ส่วนความแปรปรวนไม่คงที่ใช้ตัวแปรอธิบาย กำลังสอง และผลคูณไขว้ที่ไม่ซ้ำกัน 31 พจน์ โดยไม่นับกำลังสองของตัวแปรหุ่น เนื่องจากซ้ำกับตัวแปรเดิม ส่วนความโด่งมีองศาอิสระเท่ากับ 1 สำหรับส่วนความเบ้ notebook ใช้องศาอิสระ 7 ตามที่ Stata รายงาน ซึ่งเท่ากับจำนวนตัวแปรอธิบาย ทั้งนี้ การถดถอยเสริมของส่วนนี้รวมค่าคงที่ไว้ด้วย หากนับองศาอิสระเป็น 8 ค่า p จะสูงขึ้นเล็กน้อย แต่ข้อสรุปไม่เปลี่ยน
#
# | Stata | Python |
# | --- | --- |
# | `estat hettest, iid` | `het_breuschpagan(uhat, sm.add_constant(yhat))` |
# | `estat hettest suppins ... income, iid` | `het_breuschpagan(uhat, X)` |
# | `estat imtest` | ฟังก์ชัน `im_test` ที่นิยามในเซลล์ |

# %%
def print_chi2(label, stat, dof, pvalue):
    print(f"  {label:<34s} chi2({dof}) = {stat:8.2f}   Prob > chi2 = {pvalue:.4f}")


print("Breusch-Pagan test, N times R-squared version")
lm, p, *_ = het_breuschpagan(uhat, sm.add_constant(yhat.rename("yhat")))
print_chi2("Variables: fitted values", lm, 1, p)
lm, p, *_ = het_breuschpagan(uhat, X)
print_chi2("Variables: all regressors", lm, len(xvars), p)

# %%
def uncentered_nr2(z, regressors):
    """N คูณ R-squared แบบไม่ปรับค่าเฉลี่ย จากการถดถอย z บน regressors"""
    z, regressors = np.asarray(z, dtype=float), np.asarray(regressors, dtype=float)
    beta, *_ = np.linalg.lstsq(regressors, z, rcond=None)
    e = z - regressors @ beta
    return len(z) * (1 - (e @ e) / (z @ z))


def im_test(resid, exog):
    """การแยกองค์ประกอบของ information matrix test ตาม Cameron และ Trivedi"""
    k = exog.shape[1]
    Z = np.asarray(exog, dtype=float)
    products = np.column_stack([Z[:, a] * Z[:, c] for a in range(k) for c in range(a, k)])
    products = products / np.linalg.norm(products, axis=0)
    # กำลังสองของตัวแปรหุ่นซ้ำกับตัวแปรเดิม องศาอิสระจึงนับจาก rank ของเมทริกซ์
    df_white = np.linalg.matrix_rank(products) - 1
    s2 = np.mean(resid**2)
    rows = {
        "Heteroskedasticity": (uncentered_nr2(resid**2 - s2, products), df_white),
        "Skewness": (uncentered_nr2(resid**3 - 3 * s2 * resid, Z), k - 1),
        "Kurtosis": (uncentered_nr2(resid**4 - 6 * s2 * resid**2 + 3 * s2**2, np.ones((len(resid), 1))), 1),
    }
    out = pd.DataFrame(rows, index=["chi2", "df"]).T
    out.loc["Total"] = out.sum()
    out["p"] = stats.chi2.sf(out["chi2"], out["df"])
    out["df"] = out["df"].astype(int)
    return out


print("Information matrix test")
print(im_test(uhat, X).round(4).to_string())

# %% [markdown]
# **การตีความผล** การทดสอบ Breusch–Pagan ได้ค่า chi-squared เท่ากับ 32.87 เมื่อใช้ค่าพยากรณ์ และ 93.13 เมื่อใช้ตัวแปรอธิบายทั้ง 7 ตัว ทั้ง 2 แบบปฏิเสธความแปรปรวนคงที่ที่ระดับนัยสำคัญ 0.01 ผลนี้สนับสนุนการใช้ robust standard error ในหัวข้อที่ 2 ส่วน information matrix test ปฏิเสธสมมติฐานหลักทั้ง 3 องค์ประกอบ โดยส่วนความแปรปรวนไม่คงที่ได้ 139.90 (องศาอิสระ 31) ส่วนความเบ้ได้ 35.11 (องศาอิสระ 7) และส่วนความโด่งได้ 11.96 (องศาอิสระ 1) ค่าสถิติทั้ง 3 ค่ามีองศาอิสระต่างกัน จึงเปรียบเทียบความรุนแรงจากขนาดของค่าสถิติโดยตรงไม่ได้
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ประการแรก ความแปรปรวนไม่คงที่ไม่ได้ทำให้ $\hat{\boldsymbol{\beta}}$ เอนเอียง แต่ทำให้สูตร standard error แบบปกติใช้ไม่ได้ และทำให้ OLS ไม่ใช่ตัวประมาณค่าเชิงเส้นไม่เอนเอียงที่มีความแปรปรวนต่ำสุด ประการที่ 2 ความแปรปรวนไม่คงที่ในแบบจำลอง log มีผลต่อการแปลงค่าพยากรณ์กลับเป็นดอลลาร์โดยตรง ดังที่อธิบายในหัวข้อที่ 7 และ 8 ประการที่ 3 การปฏิเสธสมมติฐานหลักอาจเกิดจากรูปแบบค่าเฉลี่ยที่ไม่เหมาะสม ซึ่งหัวข้อถัดไปแสดงด้วยข้อมูลจำลอง

# %% [markdown]
# ### 6.5 การจำลองข้อมูลเพื่อศึกษาอำนาจของการทดสอบต่อการระบุแบบจำลองผิดหลายลักษณะ
#
# การทดสอบแต่ละชนิดออกแบบมาเพื่อตรวจข้อสมมติข้อหนึ่ง แต่อาจปฏิเสธสมมติฐานหลักเพราะข้อสมมติข้ออื่นไม่เป็นจริง ข้อมูลจำลองแสดงประเด็นนี้ได้ เพราะกระบวนการสร้างข้อมูลเป็นที่ทราบแน่ชัด
#
# $$ y_i = \exp(1+0.25x_i+4x_i^2)+u_i, \qquad x_i\sim U(0,1), \qquad u_i\sim N(0,1) $$
#
# ค่าคลาดเคลื่อน $u_i$ มีความแปรปรวนคงที่เท่ากับ 1 แต่แบบจำลองที่ประมาณคือ $y$ บน $x$ และ $x^2$ ซึ่งระบุรูปแบบค่าเฉลี่ยผิด
#
# เซลล์แรกใช้ตัวอย่าง 1 ชุด ขนาด 50 ค่าสังเกตตามสไลด์บรรยาย (ไฟล์ PDF) หน้า 38 เซลล์ที่ 2 ทำซ้ำ 1,000 ชุดเพื่อหาสัดส่วนการปฏิเสธสมมติฐานหลักที่ระดับ 0.05 และเทียบกับกรณีที่ใช้ $\exp(1+0.25x+4x^2)$ เป็นตัวแปรอธิบาย ซึ่งระบุค่าเฉลี่ยตรงกับกระบวนการสร้างข้อมูล ในกรณีหลัง การทดสอบค่าเฉลี่ยใช้ค่า F ของการเพิ่ม $x$ และ $x^2$ เข้าไปในแบบจำลอง
#
# | Stata | Python |
# | --- | --- |
# | `set seed 10101` | `np.random.default_rng(10101)` |
# | `estat hettest` | `het_breuschpagan(..., robust=False)` |
# | `estat ovtest` | `linear_reset(fit, power=4, use_f=True)` |

# %%
SEED = 10101
N_SIM = 50
N_REP = 1000


def simulate(rng, size=N_SIM):
    x = rng.uniform(size=size)
    u = rng.normal(size=size)
    mean = np.exp(1 + 0.25 * x + 4 * x**2)
    return x, mean, mean + u


def two_tests(y, exog):
    """คืนผลการถดถอย พร้อมค่าสถิติและ p-value ของ Breusch-Pagan (ค่าพยากรณ์) และ RESET"""
    fit = sm.OLS(y, exog).fit()
    bp = het_breuschpagan(fit.resid, sm.add_constant(fit.fittedvalues), robust=False)
    rs = linear_reset(fit, power=4, use_f=True)
    return fit, bp[0], bp[1], float(np.squeeze(rs.fvalue)), float(np.squeeze(rs.pvalue))


rng = np.random.default_rng(SEED)
x, mean, y = simulate(rng)
fit, bp_stat, bp_p, rs_stat, rs_p = two_tests(y, np.column_stack([np.ones(N_SIM), x, x**2]))
print("One sample: y on x and x squared")
print(pd.DataFrame({"coef": fit.params, "se": fit.bse}, index=["const", "x", "xsq"]).round(4).to_string())
print(f"  Breusch-Pagan chi2(1) = {bp_stat:.2f}   Prob > chi2 = {bp_p:.4f}")
print(f"  RESET F(3, {N_SIM - 6}) = {rs_stat:.2f}   Prob > F = {rs_p:.4f}")

# %%
rng = np.random.default_rng(SEED)
reject = np.zeros((2, 2))
for _ in range(N_REP):
    x, mean, y = simulate(rng)
    _, _, bp_p, _, rs_p = two_tests(y, np.column_stack([np.ones(N_SIM), x, x**2]))
    reject[0] += [bp_p < 0.05, rs_p < 0.05]
    # แบบจำลองที่ระบุค่าเฉลี่ยมีเงื่อนไขตรงกับกระบวนการสร้างข้อมูล
    fit = sm.OLS(y, np.column_stack([np.ones(N_SIM), mean])).fit()
    bp = het_breuschpagan(fit.resid, sm.add_constant(fit.fittedvalues), robust=False)
    aug = np.column_stack([np.ones(N_SIM), mean, x, x**2])
    f_aug = sm.OLS(y, aug).fit().compare_f_test(fit)
    reject[1] += [bp[1] < 0.05, f_aug[1] < 0.05]

print(f"Rejection frequency at the 5% level, {N_REP} samples of {N_SIM} observations")
print(pd.DataFrame(reject / N_REP, index=["Quadratic mean (misspecified)", "Exponential mean (correct)"],
                   columns=["Variance test", "Mean test"]).round(3).to_string())

# %% [markdown]
# **การตีความผล** ในตัวอย่าง 1 ชุด ค่า chi-squared ของการทดสอบ Breusch–Pagan อยู่ที่ประมาณ 23 และค่า F ของ RESET สูงกว่า 1,000 การทดสอบทั้ง 2 จึงปฏิเสธสมมติฐานหลักที่ระดับ 0.01 สัมประสิทธิ์ของ $x$ มีเครื่องหมายลบ แม้ค่าเฉลี่ยที่ใช้สร้างข้อมูลเพิ่มขึ้นตาม $x$ ตลอดช่วง เนื่องจากฟังก์ชันกำลังสองแทนรูป exponential ได้ไม่ดี ผลจาก Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 39 ให้ข้อสรุปเดียวกัน โดย `estat hettest` ได้ค่า chi-squared เท่ากับ 22.70 และ `estat ovtest` ได้ค่า F เท่ากับ 2702.16 ตัวเลขของโปรแกรมทั้ง 2 ต่างกัน เนื่องจากใช้ตัวเลขสุ่มคนละชุด
#
# เมื่อทำซ้ำหลายชุด แบบจำลองที่ระบุค่าเฉลี่ยผิดทำให้การทดสอบความแปรปรวนปฏิเสธความแปรปรวนคงที่เกือบทุกครั้ง แม้ $u_i$ จะมีความแปรปรวนคงที่ เหตุผลคือ residual รวมส่วนของค่าเฉลี่ยที่แบบจำลองอธิบายไม่ได้ และขนาดของส่วนนี้เปลี่ยนไปตามค่าพยากรณ์ ส่วนแบบจำลองที่ระบุค่าเฉลี่ยตรง มีสัดส่วนการปฏิเสธใกล้เคียงหรือต่ำกว่าระดับ 0.05 เล็กน้อย ตัวเลขในตารางเปลี่ยนไปเล็กน้อยเมื่อเปลี่ยน seed
#
# **ข้อควรระวัง** เมื่อการทดสอบความแปรปรวนปฏิเสธสมมติฐานหลัก ผู้วิเคราะห์ควรตรวจรูปแบบของค่าเฉลี่ยก่อน การเปลี่ยนไปใช้ robust standard error ไม่ได้แก้ค่าเฉลี่ยที่ระบุผิด

# %% [markdown]
# ## 7. การพยากรณ์
#
# ### 7.1 แบบจำลองระดับและความคลาดเคลื่อนของการพยากรณ์
#
# การพยากรณ์ในหน่วยดอลลาร์ทำได้โดยตรงจากแบบจำลองระดับ (levels model) ซึ่งมี `totexp` เป็นตัวแปรตาม หัวข้อนี้ใช้เฉพาะผู้มีค่าใช้จ่ายมากกว่าศูนย์ 2,955 คน เพื่อให้เทียบกับแบบจำลอง log ได้ ความคลาดเคลื่อนของการพยากรณ์มี 2 ชนิด
#
# $$ \text{stdp}_i = s\sqrt{h_i}, \qquad \text{stdf}_i = s\sqrt{1+h_i} $$
#
# ค่า stdp คือ standard error ของค่าเฉลี่ยมีเงื่อนไข $\mathbf{x}_i'\hat{\boldsymbol{\beta}}$ ส่วน stdf คือ standard error ของการพยากรณ์ค่าของบุคคล 1 คน ซึ่งรวมความแปรปรวนของ $u_i$ ไว้ด้วย
#
# **ข้อสมมติ** สูตรทั้ง 2 อาศัยความแปรปรวนคงที่ ช่วงพยากรณ์รายบุคคลที่สร้างจาก stdf ยังอาศัยการแจกแจงปกติของ $u_i$ ด้วย เนื่องจากขนาดตัวอย่างที่ใหญ่ไม่ได้ทำให้ค่าคลาดเคลื่อนของบุคคล 1 คนมีการแจกแจงปกติ
#
# | Stata | Python |
# | --- | --- |
# | `predict yhatlevels` | `levels.fittedvalues` |
# | `predict yhatstdp, stdp` | `get_prediction(X).se_mean` |
# | `predict yhatstdf, stdf` | `get_prediction(X).se_obs` |

# %%
def summarize(frame):
    out = frame.agg(["count", "mean", "std", "min", "max"]).T
    out.columns = ["Obs", "Mean", "Std. Dev.", "Min", "Max"]
    out["Obs"] = out["Obs"].astype(int)
    return out


def coef_table(result):
    ci = result.conf_int()
    return pd.DataFrame({"coef": result.params, "robust se": result.bse, "t": result.tvalues,
                         "P>|t|": result.pvalues, "[95% low": ci[0], "high]": ci[1]})


levels = sm.OLS(pos["totexp"], X).fit(cov_type="HC1", use_t=True)
print(f"Dependent variable: totexp (positive values)   N = {int(levels.nobs)}   F(7, {int(levels.df_resid)}) = {levels.fvalue:.2f}"
      f"   R-squared = {levels.rsquared:.4f}   Root MSE = {np.sqrt(levels.mse_resid):.0f}")
print(coef_table(levels).round(4).to_string())

pos["yhatlevels"] = levels.fittedvalues
print()
print(summarize(pos[["totexp", "yhatlevels"]]).round(4).to_string())
print("\nMedians")
print(pos[["totexp", "yhatlevels"]].median().round(4).to_string())
print("Negative predictions:", int((pos["yhatlevels"] < 0).sum()))

# %%
pred = sm.OLS(pos["totexp"], X).fit().get_prediction(X)
errors = pd.DataFrame({"yhatstdp": np.asarray(pred.se_mean), "yhatstdf": np.asarray(pred.se_obs)})
print(summarize(errors).round(4).to_string())

# %% [markdown]
# **การตีความผล** ผู้มีประกันเสริมมีค่าใช้จ่ายสูงกว่าผู้ไม่มีประกันเสริม 724.86 ดอลลาร์ต่อปี เมื่อควบคุมตัวแปรอื่น แต่ค่า p เท่ากับ 0.090 ผลจึงไม่มีนัยสำคัญที่ระดับ 0.05 ต่างจากแบบจำลอง log ที่ให้ค่า t เท่ากับ 5.49 เหตุผลหนึ่งคือ แบบจำลองระดับวัดผลต่อค่าเฉลี่ยเลขคณิต ซึ่งได้รับอิทธิพลจากผู้มีค่าใช้จ่ายสูงมาก ความแปรปรวนของค่าประมาณจึงสูงตามไปด้วย
#
# โรคเรื้อรังที่เพิ่มขึ้น 1 โรคสัมพันธ์กับค่าใช้จ่ายที่สูงขึ้น 1,844.38 ดอลลาร์ต่อปี ผู้หญิงมีค่าใช้จ่ายต่ำกว่าผู้ชาย 1,383.29 ดอลลาร์ และอายุที่เพิ่มขึ้น 1 ปีสัมพันธ์กับค่าใช้จ่ายที่ต่ำลง 85.36 ดอลลาร์ ผลของเพศและอายุมีนัยสำคัญทางสถิติที่ระดับ 0.01 และ 0.05 ตามลำดับ ขณะที่ในแบบจำลอง log ผลของตัวแปรทั้ง 2 ไม่มีนัยสำคัญที่ระดับ 0.05 ความแตกต่างนี้สอดคล้องกับการที่แบบจำลองทั้ง 2 วัดผลต่อค่าเฉลี่ยคนละชนิด
#
# ค่าเฉลี่ยของค่าพยากรณ์เท่ากับค่าเฉลี่ยของค่าใช้จ่ายที่สังเกตได้ที่ 7,290.24 ดอลลาร์ ซึ่งเป็นคุณสมบัติของ OLS ที่มีค่าคงที่ มิใช่หลักฐานว่าแบบจำลองพยากรณ์ได้ดี มัธยฐานของค่าพยากรณ์เท่ากับ 6,464.69 ดอลลาร์ สูงกว่ามัธยฐานของค่าใช้จ่ายที่สังเกตได้ที่ 3,334 ดอลลาร์มาก เนื่องจากแบบจำลองพยากรณ์ค่าเฉลี่ยมีเงื่อนไข และการกระจายเบ้ขวา นอกจากนี้ มีค่าพยากรณ์ติดลบ 4 ค่า ซึ่งเป็นไปไม่ได้ในความเป็นจริง
#
# ค่า stdp เฉลี่ย 572.70 ดอลลาร์ ส่วน stdf เฉลี่ย 11,300.52 ดอลลาร์ ซึ่งใกล้เคียง Root MSE ที่ 11,285 ดอลลาร์ แบบจำลองจึงประมาณค่าเฉลี่ยของกลุ่มบุคคลที่มีลักษณะเดียวกันได้แม่นยำกว่าการพยากรณ์ค่าใช้จ่ายของบุคคล 1 คนมาก
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ข้อมูลชุดนี้มีความแปรปรวนไม่คงที่และการกระจายเบ้มาก ช่วงพยากรณ์รายบุคคลที่ใช้ stdf จึงคลาดเคลื่อน เช่น ขอบล่างอาจติดลบ

# %% [markdown]
# ### 7.2 การแปลงค่าพยากรณ์จาก log กลับเป็นดอลลาร์
#
# แบบจำลอง log ให้ค่าพยากรณ์ของ $\ln y$ แต่ผู้ใช้ผลมักต้องการค่าพยากรณ์ของ $y$ ปัญหาการแปลงกลับ (retransformation problem) เกิดจากค่าเฉลี่ยของฟังก์ชัน exponential ไม่เท่ากับ exponential ของค่าเฉลี่ย จาก $\ln y = \mathbf{x}'\boldsymbol{\beta}+u$ จะได้
#
# $$ E(y\mid\mathbf{x}) = \exp(\mathbf{x}'\boldsymbol{\beta})\;E\{\exp(u)\mid\mathbf{x}\} $$
#
# อสมการของ Jensen ให้ $E\{\exp(u)\mid\mathbf{x}\}>1$ เมื่อ $E(u\mid\mathbf{x})=0$ และ $\mathrm{Var}(u\mid\mathbf{x})>0$ ค่า $\exp(\mathbf{x}'\boldsymbol{\beta})$ จึงต่ำกว่า $E(y\mid\mathbf{x})$ และการใช้ $\exp(\mathbf{x}'\hat{\boldsymbol{\beta}})$ เพียงลำพังมีแนวโน้มให้ค่าต่ำเกินไป ตัวคูณปรับแก้มี 2 แบบ คือแบบ normal (สูตรซ้าย) และแบบ Duan (สูตรขวา)
#
# $$ \exp(s^2/2), \qquad\qquad \frac{1}{N}\sum_{i=1}^{N}\exp(\hat{u}_i) $$
#
# **ข้อสมมติ** ตัวคูณแบบแรกอาศัยข้อสมมติว่า $u$ มีการแจกแจงปกติ และมีความแปรปรวนคงที่ ตัวคูณแบบที่ 2 คือ smearing estimator ของ Duan (1983) ซึ่งไม่อาศัยการแจกแจงปกติ แต่ยังอาศัยข้อสมมติว่าการแจกแจงของ $u$ ไม่ขึ้นกับ $\mathbf{x}$ ทั้ง 2 แบบจึงใช้ค่าคงที่ค่าเดียวคูณค่าพยากรณ์ของทุกคน
#
# | Stata | Python |
# | --- | --- |
# | `generate yhatwrong = exp(lyhat)` | `np.exp(yhat)` |
# | `generate yhatnormal = exp(lyhat)*exp(0.5*e(rmse)^2)` | `np.exp(yhat) * np.exp(0.5 * ols_log.mse_resid)` |
# | `generate yhatduan = r(mean)*exp(lyhat)` | `np.exp(yhat) * np.exp(uhat).mean()` |

# %%
sigma2 = ols_log.mse_resid
factor_normal = np.exp(0.5 * sigma2)
factor_duan = np.exp(uhat).mean()
print(f"Normal factor exp(s^2/2) = {factor_normal:.4f}   Duan smearing factor = {factor_duan:.4f}")

pos["yhatwrong"] = np.exp(yhat)
pos["yhatnormal"] = np.exp(yhat) * factor_normal
pos["yhatduan"] = np.exp(yhat) * factor_duan
print()
print(summarize(pos[["totexp", "yhatwrong", "yhatnormal", "yhatduan", "yhatlevels"]]).round(3).to_string())

print(f"\nSample covariance between exp(fitted value) and exp(residual): {np.cov(np.exp(yhat), np.exp(uhat), ddof=0)[0, 1]:.3f}")
print("\nSquared correlation with totexp")
for name in ["yhatduan", "yhatlevels"]:
    print(f"  {name:<11s} {np.corrcoef(pos['totexp'], pos[name])[0, 1] ** 2:.4f}")

# %% [markdown]
# **การตีความผล** ค่าเฉลี่ยของค่าใช้จ่ายที่สังเกตได้เท่ากับ 7,290.24 ดอลลาร์ ค่าพยากรณ์ที่ไม่ปรับแก้มีค่าเฉลี่ยเพียง 4,004.45 ดอลลาร์ หรือร้อยละ 54.9 ของค่าที่สังเกตได้ ตัวคูณทั้ง 2 แบบมีค่า 2.0602 และ 1.9992 เมื่อปรับแก้แล้ว ค่าเฉลี่ยเพิ่มเป็น 8,249.93 ดอลลาร์สำหรับแบบ normal และ 8,005.52 ดอลลาร์สำหรับแบบ Duan ซึ่งสูงกว่าค่าที่สังเกตได้ร้อยละ 13.2 และ 9.8 ตามลำดับ ทั้งนี้ ตัวเลขหลักท้ายของบางค่าในบทนี้อาจต่างจากผลของ Stata เล็กน้อย เนื่องจาก Stata เก็บตัวแปรที่สร้างใหม่ด้วยความละเอียดแบบ float และเกณฑ์หยุดของการหาค่าเหมาะที่สุดในโปรแกรมทั้ง 2 ต่างกัน
#
# ความคลาดเคลื่อนที่เหลืออธิบายได้ในเชิงเลขคณิตจากตัวอย่างนี้ กล่าวคือ ค่าเฉลี่ยที่สังเกตได้ของ $y$ เท่ากับผลคูณของค่าเฉลี่ย $\exp(\hat{y})$ กับค่าเฉลี่ย $\exp(\hat{u})$ บวกด้วยความแปรปรวนร่วมของพจน์ทั้ง 2 ข้อมูลชุดนี้มีความแปรปรวนร่วมเท่ากับ -715.29 ซึ่งเท่ากับส่วนต่างระหว่างค่าเฉลี่ยที่สังเกตได้ กับค่าเฉลี่ยของค่าพยากรณ์แบบ Duan ผลนี้สอดคล้องกับข้อสงสัยว่า การแจกแจงของ $u$ อาจขึ้นกับ $\mathbf{x}$ แต่ไม่ได้พิสูจน์ว่าเป็นเช่นนั้น อีกทั้งความแปรปรวนร่วมที่ติดลบยังสอดคล้องกับผลในหัวข้อที่ 6 ที่ residual กระจายแคบลงเมื่อค่าพยากรณ์สูงขึ้น
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** วิธีของ Duan ผ่อนคลายเฉพาะข้อสมมติการแจกแจงปกติ จึงไม่ได้แก้ปัญหาความแปรปรวนไม่คงที่ เมื่อพิจารณากำลังสองของสหสัมพันธ์ระหว่างค่าพยากรณ์กับค่าที่สังเกตได้ แบบจำลองระดับได้ 0.1163 สูงกว่าแบบจำลอง log ที่ 0.0884 การที่แบบจำลอง log เหมาะสมกว่าในหน่วย log จึงไม่ได้หมายความว่าพยากรณ์ในหน่วยดอลลาร์ได้ดีกว่าเสมอไป ทั้งนี้ ค่า $R^2$ ของแบบจำลอง log ที่ 0.2289 กับของแบบจำลองระดับที่ 0.1163 เทียบกันโดยตรงไม่ได้ เนื่องจากตัวแปรตามต่างกัน

# %% [markdown]
# ## 8. ผลต่างของค่าใช้จ่ายที่สัมพันธ์กับประกันเสริม
#
# หัวข้อนี้ตอบคำถามหลักของบทในหน่วยดอลลาร์ และแสดงว่าคำตอบขึ้นกับวิธีคำนวณอย่างไร วิธีคำนวณแบ่งเป็น 3 วิธี
#
# 1. ผลต่างของค่าเฉลี่ยที่สังเกตได้ระหว่างกลุ่มทั้ง 2 คือ $\bar{y}_1-\bar{y}_0$
# 2. ผลต่างของค่าเฉลี่ยของค่าพยากรณ์ระหว่างกลุ่มทั้ง 2 โดยแต่ละกลุ่มใช้ลักษณะของตนเอง
# 3. ผลต่างของค่าพยากรณ์สำหรับบุคคลเดียวกัน เมื่อกำหนดให้ `suppins` เท่ากับ 1 และ 0 แล้วเฉลี่ยในกลุ่มผู้มีค่าใช้จ่ายมากกว่าศูนย์
#
# $$ \widehat{\text{ATE}} = \frac{1}{N}\sum_{i=1}^{N}\left\{\hat{E}(y_i\mid \text{suppins}=1,\mathbf{w}_i)-\hat{E}(y_i\mid \text{suppins}=0,\mathbf{w}_i)\right\} $$
#
# โดย $\mathbf{w}_i$ คือตัวแปรควบคุม วิธีที่ 3 ในแบบจำลองระดับให้ค่าเท่ากับสัมประสิทธิ์ของ `suppins` ส่วนในแบบจำลอง log ผลต่างขึ้นกับ $\mathbf{w}_i$ และตัวคูณปรับแก้
#
# **ข้อสมมติ** ค่าข้างต้นคือผลต่างเฉลี่ยของค่าพยากรณ์ในกลุ่มผู้มีค่าใช้จ่ายมากกว่าศูนย์ และเป็นผลเฉลี่ยเชิงสาเหตุ (average treatment effect: ATE) ของกลุ่มนี้ เมื่อ `suppins` เป็นตัวแปรภายนอก กล่าวคือ การมีประกันเสริมเป็นอิสระจากปัจจัยที่สังเกตไม่ได้ ภายใต้เงื่อนไขของ $\mathbf{w}_i$ และเมื่อแบบจำลองระบุค่าเฉลี่ยมีเงื่อนไขของ $y$ ได้ตรง การตีความเป็นผลเฉลี่ยเชิงสาเหตุยังต้องอาศัยข้อสมมติเพิ่มเติมเกี่ยวกับการเลือกเข้าสู่กลุ่มผู้มีค่าใช้จ่ายมากกว่าศูนย์ ซึ่งอภิปรายไว้ท้ายหัวข้อนี้ หากข้อแรกไม่เป็นจริง ผลต่างที่คำนวณได้เป็นความสัมพันธ์ที่ควบคุมตัวแปรสังเกตได้แล้วเท่านั้น
#
# | Stata | Python |
# | --- | --- |
# | `bysort suppins: summarize totexp yhatlevels yhatduan` | วนรอบ `pos.groupby("suppins")` |
# | `replace suppins = 1` แล้ว `predict lyhat1` | `ols_log.predict(X.assign(suppins=1.0))` |
# | `generate treateffect = yhatnormal1 - yhatnormal0` | `contrast["yhatnormal1"] - contrast["yhatnormal0"]` |
#
# ผลในหัวข้อนี้คำนวณจากผู้มีค่าใช้จ่ายมากกว่าศูนย์ 2,955 คน จึงไม่รวมผลของประกันเสริมต่อโอกาสที่จะมีค่าใช้จ่าย ในข้อมูลชุดนี้ ผู้มีประกันเสริมมีค่าใช้จ่ายมากกว่าศูนย์ร้อยละ 98.1 ส่วนผู้ไม่มีประกันเสริมมีร้อยละ 94.1 การตีความเชิงสาเหตุจึงต้องพิจารณาการเลือกเข้าสู่กลุ่มผู้มีค่าใช้จ่ายด้วย
#
# **การอ่านผล** ตารางสุดท้ายรวมผลต่างจากทุกวิธี แถว 3d ใช้ตัวคูณ smearing แยกตามกลุ่ม เพื่อผ่อนคลายข้อสมมติว่าการแจกแจงของ $u$ เหมือนกันในกลุ่มทั้ง 2

# %%
for value, group in pos.groupby("suppins"):
    print(f"suppins = {value}")
    print(summarize(group[["totexp", "yhatlevels", "yhatduan"]]).round(3).to_string())
    print()

# %%
# ค่าพยากรณ์เมื่อกำหนดให้ทุกคนมีประกัน และเมื่อกำหนดให้ทุกคนไม่มีประกัน
lyhat1 = ols_log.predict(X.assign(suppins=1.0))
lyhat0 = ols_log.predict(X.assign(suppins=0.0))
contrast = pd.DataFrame({"yhatnormal1": np.exp(lyhat1) * factor_normal, "yhatnormal0": np.exp(lyhat0) * factor_normal})
contrast["treateffect"] = contrast["yhatnormal1"] - contrast["yhatnormal0"]
print(summarize(contrast).round(3).to_string())

# ตัวคูณ smearing แยกตามกลุ่ม
smear = np.exp(uhat).groupby(pos["suppins"]).mean()
resid_var = uhat.groupby(pos["suppins"]).var()
print("\nShare with positive expenditure (percent), by insurance status")
print((100 * df.groupby("suppins")["posexp"].mean()).round(2).to_string())
print("\nBy insurance status")
print(pd.DataFrame({"residual variance": resid_var, "smearing factor": smear}).round(4).to_string())

group_mean = pos.groupby("suppins")[["totexp", "yhatlevels", "yhatduan"]].mean()
effects = pd.Series({
    "1  difference in sample means": group_mean["totexp"].diff().iloc[-1],
    "2a difference in mean predictions, levels": group_mean["yhatlevels"].diff().iloc[-1],
    "2b difference in mean predictions, log (Duan)": group_mean["yhatduan"].diff().iloc[-1],
    "3a coefficient in the levels model": levels.params["suppins"],
    "3b log model, normal factor": contrast["treateffect"].mean(),
    "3c log model, one smearing factor": ((np.exp(lyhat1) - np.exp(lyhat0)) * factor_duan).mean(),
    "3d log model, smearing factor by group": (np.exp(lyhat1) * smear.loc[1] - np.exp(lyhat0) * smear.loc[0]).mean(),
})
ratio = 100 * (np.exp(ols_log.params["suppins"]) * smear.loc[1] / smear.loc[0] - 1)
print(f"\nPercentage difference in mean expenditure: one factor = {effect.loc['suppins', 'exact %']:.2f}, factor by group = {ratio:.2f}")
print("\nPredicted difference in annual expenditure associated with supplementary insurance (dollars)")
print(effects.round(2).to_string())

# %% [markdown]
# **การตีความผล** ผลต่างของค่าเฉลี่ยที่สังเกตได้เท่ากับ 787.66 ดอลลาร์ วิธีที่ 2 ในแบบจำลองระดับให้ค่าเดียวกันทุกหลัก เนื่องจาก OLS ที่มีตัวแปรหุ่นและค่าคงที่ทำให้ residual ของแต่ละกลุ่มมีผลรวมเป็นศูนย์ วิธีที่ 2 จึงไม่ได้ควบคุมความแตกต่างของลักษณะบุคคลระหว่างกลุ่ม แม้จะคำนวณจากแบบจำลองที่มีตัวแปรควบคุม ส่วนวิธีที่ 3 ในแบบจำลองระดับเท่ากับ 724.86 ดอลลาร์ ซึ่งเป็นผลที่ควบคุมตัวแปรอื่นแล้ว สำหรับแบบจำลอง log วิธีที่ 2 (แถว 2b) ให้ผลต่าง 2,129.30 ดอลลาร์ ซึ่งสูงกว่าวิธีที่ 3 ที่ใช้ตัวคูณเดียวกัน (แถว 3c) 142.34 ดอลลาร์ เนื่องจากวิธีที่ 2 รวมความแตกต่างของลักษณะบุคคลระหว่างกลุ่มไว้ด้วย
#
# แบบจำลอง log ให้ผลต่างที่สูงกว่ามาก คือ 2,047.62 ดอลลาร์เมื่อใช้ตัวคูณแบบ normal และ 1,986.96 ดอลลาร์เมื่อใช้ตัวคูณแบบ Duan ค่าเหล่านี้อาศัยข้อสมมติว่าการแจกแจงของ $u$ เหมือนกันในกลุ่มทั้ง 2 แต่ความแปรปรวนของ residual เท่ากับ 1.62 ในกลุ่มที่ไม่มีประกัน และ 1.32 ในกลุ่มที่มีประกัน ส่วนตัวคูณ smearing ที่คำนวณแยกตามกลุ่มเท่ากับ 2.157 และ 1.890 ตามลำดับ ทั้งนี้ ความแปรปรวนของ residual ที่ต่างกันเพียงอย่างเดียวไม่ได้ทำให้สรุปได้ว่า ค่าเฉลี่ยของ $\exp(u)$ ในกลุ่มทั้ง 2 ต่างกัน เมื่อใช้ตัวคูณแยกตามกลุ่ม ผลต่างลดเหลือ 968.82 ดอลลาร์ และผลต่อค่าเฉลี่ยเลขคณิตลดจากร้อยละ 29.13 เหลือร้อยละ 13.16
#
# ผลข้างต้นมีนัย 2 ประการ ประการแรก ผู้มีประกันเสริมมีค่าใช้จ่ายสูงกว่าในทุกวิธี แต่ขนาดของผลต่างในหน่วยดอลลาร์ขึ้นกับแบบจำลองมาก การรายงานค่าเดียวโดยไม่ระบุข้อสมมติจึงอาจทำให้เข้าใจผิด ประการที่ 2 ผลร้อยละ 29.13 จากสัมประสิทธิ์ของแบบจำลอง log เป็นผลต่อค่าเฉลี่ยเรขาคณิต ซึ่งไม่จำเป็นต้องเท่ากับผลต่อค่าใช้จ่ายเฉลี่ยที่ใช้ในการวางแผนงบประมาณ
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ตารางนี้แสดงเฉพาะค่าประมาณจุด หากนำผลจากแบบจำลอง log ไปใช้ ควรคำนวณช่วงความเชื่อมั่นด้วย bootstrap ซึ่งอยู่ในแบบฝึกหัดท้ายบท นอกจากนี้ ข้อสมมติเรื่องปัจจัยที่สังเกตไม่ได้ยังจำเป็นสำหรับทุกวิธี การเปลี่ยนรูปแบบของแบบจำลองไม่ได้แก้ปัญหาการเลือกซื้อประกันด้วยตนเอง

# %% [markdown]
# ## 9. น้ำหนักการสุ่มตัวอย่าง
#
# การสำรวจมักสุ่มประชากรบางกลุ่มในสัดส่วนที่สูงหรือต่ำกว่าสัดส่วนจริง น้ำหนักการสุ่มตัวอย่าง (sampling weight) ใช้ปรับให้ตัวอย่างเป็นตัวแทนของประชากร น้ำหนักของบุคคลที่ $i$ คือส่วนกลับของความน่าจะเป็นที่บุคคลนั้นได้รับเลือก
#
# $$ w_i = \frac{1}{\pi_i} $$
#
# หาก $\pi_i$ เท่ากับ 1 ใน 1,000 น้ำหนักจะเท่ากับ 1,000 กล่าวคือ ค่าสังเกตนี้เป็นตัวแทนของคน 1,000 คนในประชากร ค่าเฉลี่ยถ่วงน้ำหนักและตัวประมาณค่าถดถอยถ่วงน้ำหนักมีรูปดังนี้
#
# $$ \bar{y}_w = \frac{\sum_i w_i y_i}{\sum_i w_i}, \qquad \hat{\boldsymbol{\beta}}_w = \left(\sum_i w_i\mathbf{x}_i\mathbf{x}_i'\right)^{-1}\sum_i w_i\mathbf{x}_i y_i $$
#
# **การเทียบกับ `pweight` ของ Stata** ตัวเลือก `[pweight=w]` ให้ค่าประมาณเท่ากับ weighted least squares ที่ใช้ $w_i$ เป็นน้ำหนักโดยตรง และใช้ robust standard error เสมอ ใน statsmodels จึงกำหนด `weights=w` ร่วมกับ `cov_type="HC1"` ทั้งนี้ ไม่ควรสับสนกับ weighted least squares ที่ใช้แก้ความแปรปรวนไม่คงที่ ซึ่งน้ำหนักคือส่วนกลับของความแปรปรวนของค่าคลาดเคลื่อน
#
# **ข้อสมมติ** น้ำหนักต้องสะท้อนความน่าจะเป็นของการสุ่มจริง ตัวอย่างนี้ใช้น้ำหนักสมมติ $\text{swght}_i=\text{totchr}_i^2+0.5$ เพื่อแสดงวิธีคำนวณ น้ำหนักนี้มีค่าต่ำสุด 0.5 จึงเป็นเพียงค่าที่แปรผันตามส่วนกลับของความน่าจะเป็นในการสุ่ม มิใช่ส่วนกลับโดยตรง ทั้งนี้ การคูณน้ำหนักทุกค่าด้วยค่าคงที่ไม่เปลี่ยนค่าประมาณและ standard error น้ำหนักนี้สอดคล้องกับการสำรวจที่สุ่มผู้มีโรคเรื้อรังน้อย ในสัดส่วนที่สูงกว่าสัดส่วนในประชากร ผู้มีโรคเรื้อรังมากจึงมีน้ำหนักสูง การวิเคราะห์ส่วนนี้ใช้ข้อมูลครบทั้ง 3,064 คน
#
# | Stata | Python |
# | --- | --- |
# | `mean totexp [pweight=swght]` | ฟังก์ชัน `survey_mean(df["totexp"], df["swght"])` |
# | `regress y x [pweight=swght]` | `sm.WLS(y, X, weights=w).fit(cov_type="HC1", use_t=True)` |
# | `regress y x` | `sm.OLS(y, X).fit()` |
# | `predict yhatwols` | `wls.fittedvalues` |
# | `mean yhatwols [pweight=swght], noheader` | `survey_mean(yhatwols, df["swght"])` |
#
# **การอ่านผล** ตารางค่าเฉลี่ยแสดงค่าประมาณ standard error และช่วงความเชื่อมั่นร้อยละ 95 โดย standard error ของค่าเฉลี่ยถ่วงน้ำหนักคำนวณด้วยวิธี Taylor linearization ตามคำสั่ง `mean` ของ Stata ดังนี้
#
# $$ \widehat{\text{se}}(\bar{y}_w) = \frac{1}{\sum_i w_i}\sqrt{\frac{N}{N-1}\sum_i w_i^2\,(y_i-\bar{y}_w)^2} $$
#
# เมื่อน้ำหนักของทุกคนเท่ากัน สูตรนี้ให้ค่าเท่ากับ $s/\sqrt{N}$

# %%
df["swght"] = df["totchr"] ** 2 + 0.5
print(summarize(df[["totexp", "swght"]]).round(4).to_string())


def survey_mean(x, w=None):
    """ค่าเฉลี่ยถ่วงน้ำหนักและ standard error แบบ linearization ตามคำสั่ง mean ของ Stata"""
    x = np.asarray(x, dtype=float)
    w = np.ones(len(x)) if w is None else np.asarray(w, dtype=float)
    m = np.sum(w * x) / np.sum(w)
    se = np.sqrt(len(x) / (len(x) - 1) * np.sum((w * (x - m)) ** 2)) / np.sum(w)
    half = stats.t.ppf(0.975, len(x) - 1) * se
    return {"Mean": m, "Std. Err.": se, "95% low": m - half, "95% high": m + half}


print()
print(pd.DataFrame({"totexp, weighted": survey_mean(df["totexp"], df["swght"]),
                    "totexp, unweighted": survey_mean(df["totexp"])}).T.round(4).to_string())

# %%
wls = sm.WLS(df["totexp"], X_all, weights=df["swght"]).fit(cov_type="HC1", use_t=True)
scale = len(df) / df["swght"].sum()
root_mse = np.sqrt(np.sum(scale * df["swght"] * (df["totexp"] - wls.fittedvalues) ** 2) / wls.df_resid)
print(f"Weighted regression   N = {int(wls.nobs)}   F(7, {int(wls.df_resid)}) = {wls.fvalue:.2f}"
      f"   R-squared = {wls.rsquared:.4f}   Root MSE = {root_mse:.0f}")
print(coef_table(wls).round(4).to_string())

# คำสั่ง regress ที่ไม่ระบุ vce ใช้ standard error แบบปกติ
unweighted = sm.OLS(df["totexp"], X_all).fit()
print(f"\nUnweighted regression   N = {int(unweighted.nobs)}   R-squared = {unweighted.rsquared:.4f}")
print(coef_table(unweighted).rename(columns={"robust se": "std err"}).round(4).to_string())

# %%
yhatwols = wls.fittedvalues
print(pd.DataFrame({"yhatwols, weighted": survey_mean(yhatwols, df["swght"]),
                    "yhatwols, unweighted": survey_mean(yhatwols)}).T.round(4).to_string())

# %% [markdown]
# **การตีความผล** ค่าเฉลี่ยถ่วงน้ำหนักของค่าใช้จ่ายเท่ากับ 10,670.83 ดอลลาร์ สูงกว่าค่าเฉลี่ยที่ไม่ถ่วงน้ำหนักที่ 7,030.89 ดอลลาร์ เนื่องจากผู้มีโรคเรื้อรังมากมีค่าใช้จ่ายสูงและได้รับน้ำหนักมากกว่า
#
# สำหรับการถดถอย สัมประสิทธิ์ของ `suppins` เท่ากับ 278.16 ดอลลาร์เมื่อถ่วงน้ำหนัก และเท่ากับ 829.30 ดอลลาร์เมื่อไม่ถ่วงน้ำหนัก ค่าหลังต่างจาก 724.86 ดอลลาร์ในหัวข้อที่ 7 เนื่องจากหัวข้อนี้รวมผู้ที่ไม่มีค่าใช้จ่าย 109 คนไว้ด้วย ค่า standard error เท่ากับ 825.70 เมื่อถ่วงน้ำหนัก (แบบ robust) และ 418.56 เมื่อไม่ถ่วงน้ำหนัก (แบบปกติ ตามคำสั่ง `regress` ที่ไม่ระบุ `vce`) ต่างกันประมาณ 2 เท่า น้ำหนักที่ต่างกันมากตั้งแต่ 0.5 ถึง 49.5 ทำให้ผลขึ้นกับค่าสังเกตจำนวนน้อยลง ผลถ่วงน้ำหนักจึงไม่มีนัยสำคัญทางสถิติ (ค่า p เท่ากับ 0.736) ส่วนสัมประสิทธิ์ของ `totchr` ใกล้เคียงกันทั้ง 2 แบบ ที่ 1,819.93 และ 1,939.73 ดอลลาร์
#
# ค่าเฉลี่ยถ่วงน้ำหนักของค่าพยากรณ์เท่ากับ 10,670.83 ดอลลาร์ ซึ่งเท่ากับค่าเฉลี่ยถ่วงน้ำหนักของค่าใช้จ่ายที่สังเกตได้ คุณสมบัตินี้เกิดขึ้นเมื่อแบบจำลองมีค่าคงที่ และใช้น้ำหนักเดียวกันทั้งในการถดถอย และในการหาค่าเฉลี่ย เมื่อเฉลี่ยค่าพยากรณ์ชุดเดียวกันโดยไม่ถ่วงน้ำหนัก จะได้ 7,135.21 ดอลลาร์
#
# **ข้อจำกัดและข้อผิดพลาดที่พบบ่อย** ประการแรก การใช้ $1/w_i$ เป็นน้ำหนักใน `sm.WLS` เป็นข้อผิดพลาด เพราะให้น้ำหนักมากแก่ผู้ที่เป็นตัวแทนของประชากรจำนวนน้อย ประการที่ 2 ค่าสถิติพรรณนาที่ต้องการเป็นตัวแทนของประชากรควรถ่วงน้ำหนัก แต่การถดถอยไม่จำเป็นต้องถ่วงน้ำหนักเสมอไป หากแบบจำลองระบุค่าเฉลี่ยมีเงื่อนไขได้ตรง และการสุ่มขึ้นกับตัวแปรอธิบายเท่านั้น OLS ที่ไม่ถ่วงน้ำหนักยังคงเส้นคงวา (consistent) ส่วนผลที่ต่างกันมากระหว่างการประมาณทั้ง 2 แบบอาจบ่งชี้ว่าแบบจำลองระบุผิด หรืออาจเกิดจากความคลาดเคลื่อนจากการสุ่ม ประการที่ 3 `pweight` ปรับเฉพาะความน่าจะเป็นที่ไม่เท่ากัน หากการสำรวจมีชั้นภูมิและ cluster ต้องใช้วิธีสำหรับข้อมูลสำรวจ ซึ่งอยู่ในบทที่ 3

# %% [markdown]
# ## สรุปท้ายบท
#
# บทนี้ใช้ข้อมูลค่าใช้จ่ายทางการแพทย์ของผู้สูงอายุ เพื่อแสดงขั้นตอนของการวิเคราะห์ถดถอยเชิงเส้น ค่าใช้จ่ายมีการกระจายเบ้ขวามาก การใช้ log ทำให้การกระจายใกล้สมมาตรขึ้น และทำให้ตีความผลเป็นร้อยละได้ เมื่อควบคุมสุขภาพ อายุ เพศ และรายได้แล้ว ผู้มีประกันเสริมมีค่าใช้จ่ายสูงกว่าผู้ไม่มีประกันเสริมร้อยละ 29.13 ในความหมายของค่าเฉลี่ยเรขาคณิต ตัวแปรที่สัมพันธ์กับค่าใช้จ่ายชัดเจนที่สุดคือจำนวนโรคเรื้อรัง
#
# การวินิจฉัยพบว่า แบบจำลอง log เหมาะสมกว่าแบบจำลองระดับตามเกณฑ์ Box–Cox แต่การทดสอบยังปฏิเสธทั้งรูปแบบค่าเฉลี่ยเชิงเส้น และความแปรปรวนคงที่ ข้อสมมติเกี่ยวกับการแจกแจงของค่าคลาดเคลื่อนมีผลต่อการแปลงค่าพยากรณ์กลับเป็นดอลลาร์มาก กล่าวคือ ในแบบจำลอง log ผลต่างของค่าใช้จ่ายที่สัมพันธ์กับประกันเสริมลดจาก 1,986.96 ดอลลาร์ เหลือ 968.82 ดอลลาร์ เมื่อใช้ตัวคูณ smearing แยกตามกลุ่ม ส่วนแบบจำลองระดับให้ผลต่าง 724.86 ดอลลาร์ ขนาดของผลจึงขึ้นกับทั้งรูปแบบของแบบจำลอง และตัวคูณปรับแก้
#
# ผลทั้งหมดเป็นความสัมพันธ์ที่ควบคุมตัวแปรสังเกตได้ การตีความเชิงสาเหตุต้องอาศัยข้อสมมติว่า การมีประกันเสริมไม่สัมพันธ์กับปัจจัยที่สังเกตไม่ได้ และต้องพิจารณาว่า แบบจำลอง log ใช้เฉพาะผู้มีค่าใช้จ่ายมากกว่าศูนย์ บทถัดไปใช้การจำลองแบบ Monte Carlo เพื่อศึกษาคุณสมบัติของตัวประมาณค่าและการทดสอบที่ใช้ในบทนี้

# %% [markdown]
# ## แบบฝึกหัดท้ายบท
#
# 1. เพิ่มตัวแปร $\text{totchr}^2$ และ `educyr` ในแบบจำลอง log แล้วทดสอบ RESET และ link test ใหม่ อธิบายว่าหลักฐานเรื่องรูปแบบค่าเฉลี่ยเปลี่ยนไปอย่างไร และคำนวณผลของโรคเรื้อรังที่เพิ่มขึ้น 1 โรค เมื่อเริ่มจาก 0 โรคและจาก 3 โรค
# 2. เพิ่ม interaction ระหว่าง `suppins` กับ `female` ในแบบจำลอง log คำนวณผลร้อยละแบบแม่นตรงของประกันเสริมแยกตามเพศ และทดสอบว่าผลของกลุ่มทั้ง 2 ต่างกันหรือไม่
# 3. ใช้ bootstrap แบบสุ่มค่าสังเกตพร้อมแทนที่ 500 ครั้ง หาช่วงความเชื่อมั่นร้อยละ 95 ของผลต่างในแถว 3b และ 3d ของหัวข้อที่ 8 โดยแต่ละครั้งสุ่มแถวด้วย `pos.sample(frac=1, replace=True, random_state=b)` เมื่อ `b` คือลำดับของรอบ ประมาณแบบจำลองและตัวคูณปรับแก้ใหม่ แล้วเก็บผลต่างไว้ ขอบล่างและขอบบนของช่วงคือเปอร์เซ็นไทล์ที่ 2.5 และ 97.5 ของผลต่างทั้ง 500 ค่า แล้วอภิปรายว่าช่วงของวิธีทั้ง 2 ซ้อนทับกันเพียงใด
# 4. กำหนดน้ำหนักใหม่เป็นส่วนกลับของ $\text{totchr}^2+0.5$ อธิบายว่าน้ำหนักนี้หมายถึงการสุ่มแบบใด คำนวณค่าเฉลี่ยและการถดถอยถ่วงน้ำหนัก แล้วเทียบกับผลในหัวข้อที่ 9
# 5. ประมาณแบบจำลองความน่าจะเป็นเชิงเส้น (linear probability model) ที่มี `posexp` เป็นตัวแปรตาม และใช้ตัวแปรอธิบายชุดเดิม อธิบายว่าเหตุใดจึงต้องใช้ robust standard error และผลนี้เกี่ยวข้องกับการที่แบบจำลอง log ใช้เฉพาะผู้มีค่าใช้จ่ายมากกว่าศูนย์อย่างไร

# %% [markdown]
# ## เอกสารอ้างอิง
#
# Angrist, J. D., & Pischke, J.-S. (2009). *Mostly harmless econometrics: An empiricist's companion*. Princeton University Press.
#
# Cameron, A. C., & Trivedi, P. K. (2009). *Microeconometrics using Stata*. Stata Press.
#
# Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *Journal of the American Statistical Association, 78*(383), 605–610.
